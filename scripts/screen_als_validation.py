"""Screen ALS on the fixed E4 validation snapshot and save each completed trial."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import pandas as pd
import pyspark
from pyspark import StorageLevel

from src.common.spark_utils import get_spark, read_parquet
from src.evaluation.als_diagnostics import read_parquet_dir
from src.evaluation.per_user_metrics import per_user_ranking_metrics
from src.evaluation.protocol import build_ground_truth, recommendation_integrity
from src.models.als import ALSConfig, train_als
from src.models.candidates import generate_als_candidates, merge_with_fallback_pandas
from src.models.fallback import popularity_fallback
from src.models.popularity import fit_popularity_spark


TRIALS = {
    "explicit": (False, "raw", 1.0),
    "raw-1": (True, "raw", 1.0),
    "raw-10": (True, "raw", 10.0),
    "positive-binary-1": (True, "positive_binary", 1.0),
    "positive-binary-10": (True, "positive_binary", 10.0),
    "signed-1": (True, "signed", 1.0),
    "signed-10": (True, "signed", 10.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/e4"))
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trials", nargs="+", choices=TRIALS)
    mode.add_argument("--configurations", type=Path)
    mode.add_argument("--locked-test", type=Path)
    args = parser.parse_args()
    phase = "test" if args.locked_test else "validation"
    if args.locked_test:
        lock = json.loads(args.locked_test.read_text(encoding="utf-8"))
        if lock["phase"] != "validation":
            raise ValueError("Final Test requires a selection locked on Validation")
        configurations = {"final-raw": lock["config"]}
    elif args.configurations:
        configurations = json.loads(args.configurations.read_text(encoding="utf-8"))
    else:
        configurations = {
            label: dict(rank=8, max_iter=5, reg_param=0.05, seed=42,
                        implicit_prefs=TRIALS[label][0], rating_encoding=TRIALS[label][1],
                        alpha=TRIALS[label][2])
            for label in args.trials
        }
    if not configurations or any(not k or not all(c.isascii() and (c.isalnum() or c == "-") for c in k) for k in configurations):
        raise ValueError("Supply configurations with ASCII letters, digits and hyphens as labels")
    data_dir = args.data_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spark = get_spark(f"E5-local-{phase}", shuffle_partitions=24)
    spark.sparkContext.setLogLevel("ERROR")
    try:
        history_path = data_dir / "train.parquet"
        held_out_path = data_dir / f"{phase}.parquet"
        original = read_parquet_dir(history_path)
        history = read_parquet(spark, str(history_path))
        if phase == "test":
            validation_path = data_dir / "validation.parquet"
            original = pd.concat([original, read_parquet_dir(validation_path)], ignore_index=True)
            history = history.unionByName(read_parquet(spark, str(validation_path)))
        validation = read_parquet_dir(held_out_path)
        ground_truth = build_ground_truth(validation, original, 4)
        user_ids = validation.user_id.unique()
        history = history.persist(StorageLevel.DISK_ONLY)
        users = read_parquet(spark, str(held_out_path)).select("user_id").distinct()
        user_map = read_parquet(spark, str(data_dir / "audit" / phase / "user_id_map.parquet"))
        item_map = read_parquet(spark, str(data_dir / "audit" / phase / "item_id_map.parquet"))
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        for label, parameters in configurations.items():
            target = args.out / f"{label}.json"
            if target.exists():
                raise FileExistsError(target)
            cfg = ALSConfig.from_dict(parameters)
            print(f"Starting {label}", flush=True)
            start = perf_counter()
            model = train_als(spark, history, user_map, item_map, cfg)
            trained = perf_counter()
            rows = generate_als_candidates(model, users, history, user_map, item_map, phase=phase)
            columns = ["user_id", "product_id", "rank"]
            if phase == "validation":
                recommendations = {label: rows.select(*columns).toPandas()}
            else:
                als = rows.toPandas()
                pop = popularity_fallback(users, history, fit_popularity_spark(history),
                                          phase=phase, candidate_pool=100).toPandas()
                hybrid = merge_with_fallback_pandas(user_ids, als, pop, phase=phase)
                recommendations = {label: als, "popularity": pop, "hybrid": hybrid}
                for method, recs in recommendations.items():
                    recs.to_parquet(args.out / f"{method}-recommendations.parquet", index=False)
            for method, recs in recommendations.items():
                write_result(args.out, method, phase, cfg, recs, original, validation,
                             ground_truth, user_ids, trained - start, start, revision, spark)
    finally:
        spark.stop()


def write_result(out, method, phase, cfg, recs, original, held_out, ground_truth,
                 user_ids, train_seconds, start, revision, spark):
    violations = recommendation_integrity(recs, original, held_out, user_ids, 10)
    if any(violations.values()):
        raise ValueError(violations)
    scores = per_user_ranking_metrics(recs, ground_truth, user_ids)
    if len(scores) != {"validation": 55265, "test": 55347}[phase]:
        raise ValueError(f"Unexpected {phase} denominator")
    metrics = {
        "model": method, "phase": phase, "config": vars(cfg) if method != "popularity" else None,
        "recall_at_10": float(scores.recall.mean()),
        "ndcg_at_10": float(scores.ndcg.mean()),
        "users_hit": int(scores.hit.sum()), "scored_users": len(scores),
        "target_users": len(user_ids),
        "user_coverage": float(recs.user_id.nunique() / len(user_ids)),
        "full_k_coverage": float((recs.groupby("user_id").size() == 10).sum() / len(user_ids)),
        "train_seconds": train_seconds if method != "popularity" else None,
        "total_seconds": perf_counter() - start,
        "integrity": violations, "git_revision": revision,
        "python": platform.python_version(), "pyspark": pyspark.__version__,
        "spark_master": spark.sparkContext.master,
    }
    scores.to_parquet(out / f"{method}-per-user.parquet", index=False)
    target = out / f"{method}.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pending.replace(target)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
