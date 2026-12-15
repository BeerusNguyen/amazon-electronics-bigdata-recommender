"""Screen ALS on the fixed E4 validation snapshot and save each completed trial."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import pyspark
from pyspark import StorageLevel

from src.common.spark_utils import get_spark, read_parquet
from src.evaluation.als_diagnostics import read_parquet_dir
from src.evaluation.per_user_metrics import per_user_ranking_metrics
from src.evaluation.protocol import build_ground_truth, recommendation_integrity
from src.models.als import ALSConfig, train_als
from src.models.candidates import generate_als_candidates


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
    parser.add_argument("--trials", nargs="+", choices=TRIALS, required=True)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spark = get_spark("E5-local-validation", shuffle_partitions=24)
    spark.sparkContext.setLogLevel("ERROR")
    try:
        history_path = data_dir / "train.parquet"
        valid_path = data_dir / "validation.parquet"
        original = read_parquet_dir(history_path)
        validation = read_parquet_dir(valid_path)
        ground_truth = build_ground_truth(validation, original, 4)
        user_ids = validation.user_id.unique()
        history = read_parquet(spark, str(history_path)).persist(StorageLevel.DISK_ONLY)
        users = read_parquet(spark, str(valid_path)).select("user_id").distinct()
        user_map = read_parquet(spark, str(data_dir / "audit/validation/user_id_map.parquet"))
        item_map = read_parquet(spark, str(data_dir / "audit/validation/item_id_map.parquet"))
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        for label in args.trials:
            target = args.out / f"{label}.json"
            if target.exists():
                raise FileExistsError(target)
            implicit, encoding, alpha = TRIALS[label]
            cfg = ALSConfig(rank=8, max_iter=5, reg_param=0.05, seed=42,
                            implicit_prefs=implicit, alpha=alpha, rating_encoding=encoding)
            print(f"Starting {label}", flush=True)
            start = perf_counter()
            model = train_als(spark, history, user_map, item_map, cfg)
            trained = perf_counter()
            rows = generate_als_candidates(model, users, history, user_map, item_map)
            recs = rows.select("user_id", "product_id", "rank").toPandas()
            violations = recommendation_integrity(recs, original, validation, user_ids, 10)
            if any(violations.values()):
                raise ValueError(violations)
            scores = per_user_ranking_metrics(recs, ground_truth, user_ids)
            if len(scores) != 55265:
                raise ValueError("Unexpected Validation denominator")
            metrics = {
                "model": label, "phase": "validation", "config": vars(cfg),
                "recall_at_10": float(scores.recall.mean()),
                "ndcg_at_10": float(scores.ndcg.mean()),
                "users_hit": int(scores.hit.sum()), "scored_users": len(scores),
                "target_users": len(user_ids),
                "user_coverage": float(recs.user_id.nunique() / len(user_ids)),
                "full_k_coverage": float((recs.groupby("user_id").size() == 10).sum() / len(user_ids)),
                "train_seconds": trained - start, "total_seconds": perf_counter() - start,
                "integrity": violations, "git_revision": revision,
                "python": platform.python_version(), "pyspark": pyspark.__version__,
                "spark_master": spark.sparkContext.master,
            }
            scores.to_parquet(args.out / f"{label}-per-user.parquet", index=False)
            pending = target.with_suffix(".tmp")
            pending.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            pending.replace(target)
            print(json.dumps(metrics), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

