"""Replay the saved E5/E6 ALS v2 Final Test without training or writing raw data."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from src.evaluation.per_user_metrics import per_user_ranking_metrics
from src.evaluation.protocol import (
    build_ground_truth,
    load_snapshot,
    recommendation_integrity,
    temporal_integrity,
)

MODELS = ("final-raw", "hybrid", "popularity")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm)


def require(condition, context):
    if not condition:
        raise ValueError(f"Audit failed: {context}")


def check_validation(data_dir, final_dir, screening_dir):
    lock = read_json(final_dir / "locked-validation.json")
    trials = [dict(read_json(path), reused=False)
              for path in sorted((final_dir / "grid").glob("*.json"))]
    reused = read_json(final_dir / "reused-baseline.json")
    require(reused == read_json(screening_dir / "raw-1.json"), "reused RAW baseline")
    trials.append(dict(reused, model="rank8-iter5-reg5", reused=True))
    plan = read_json(final_dir / "grid-plan.json")
    require(len(trials) == len(plan) == 12 and
            {row["model"]: row["config"] for row in trials} == plan and all(
        row["phase"] == "validation" and row["config"]["seed"] == 42
        and not any(row["integrity"].values()) for row in trials
    ), "12 seed-42 Validation trials with clean integrity")
    ranked = sorted(trials, key=lambda row: (-row["ndcg_at_10"], -row["recall_at_10"], row["model"]))
    require(ranked == read_json(final_dir / "ranked-validation.json"), "published Validation ranking")
    winner = ranked[0]
    require(winner["model"] == lock["chosen_trial"] and winner["config"] == lock["config"]
            and winner["git_revision"] == lock["code_revision"], "locked Validation winner")
    seeds = read_json(final_dir / "seed-summary.json")
    require([row["config"]["seed"] for row in seeds] == lock["diagnostic_seeds"]
            and all(row["phase"] == "validation" and row["config"] ==
                    {**lock["config"], "seed": row["config"]["seed"]} for row in seeds),
            "Validation-only seed diagnostics")
    for row in seeds[1:]:
        path = final_dir / "seeds" / f"{row['model']}.json"
        require(row == read_json(path), f"{row['model']} summary")
    require(seeds[0] == winner, "seed-42 summary")

    train, validation = load_snapshot(data_dir, "validation")
    targets = pd.Index(validation["user_id"].unique())
    coverage = {}
    for label, fit_rows in (("raw-1", train), ("positive-binary-1", train[train["rating"] >= 4])):
        runs = read_json(screening_dir / f"{label}.json")
        fit_users = int(targets.isin(fit_rows["user_id"].unique()).sum())
        require(runs["phase"] == "validation" and runs["target_users"] == len(targets)
                and np.isclose(runs["user_coverage"], fit_users / len(targets), atol=1e-12, rtol=0),
                f"{label} fit-history and recommendation coverage")
        coverage[label] = {"target_users_with_fit_history": fit_users,
                           "recommendation_coverage": runs["user_coverage"]}
    scored_users = build_ground_truth(validation, train)["user_id"].nunique()
    require(all(row["scored_users"] == scored_users and row["target_users"] == len(targets)
                for row in [*trials, *seeds]), "Validation target and scored denominators")
    return lock, {
        "trials": len(trials), "reused_baseline_revision": reused["git_revision"],
        "target_users": len(targets), "scored_users": scored_users, "encoding_coverage": coverage,
        "targets_losing_all_fit_history": coverage["raw-1"]["target_users_with_fit_history"]
        - coverage["positive-binary-1"]["target_users_with_fit_history"],
    }


def verify_comparison(final_dir, scores, summaries):
    test_dir = final_dir / "test"
    with np.load(test_dir / "random-per-user.npz") as raw:
        random = pd.DataFrame({key: raw[key] for key in raw.files}).set_index("user_id")
    require(random.index.is_unique and random.index.sort_values().equals(scores["popularity"].index),
            "shared Random and scored user set")
    seeds = pd.read_csv(test_dir / "random_test.csv")
    require(seeds["seed"].tolist() == list(range(50)), "all 50 Random seed results")
    comparison = pd.read_csv(final_dir / "final-comparison.csv").set_index("model")
    for metric in ("recall", "ndcg"):
        require(np.isclose(random[metric].mean(), seeds[f"{metric}_at_10"].mean(),
                           atol=1e-12, rtol=0), f"Random {metric} 50-seed mean")
    expected = {
        "random-50": {"recall_at_10": random["recall"].mean(), "ndcg_at_10": random["ndcg"].mean(),
                      "users_hit": seeds["users_hit"].mean(), "user_coverage": 1},
    }
    for model, frame in scores.items():
        row = summaries[model]
        expected[model] = {name: row[name] for name in expected["random-50"]}
        for label, reference in (("random", random), ("popularity", scores["popularity"])):
            if label == model:
                continue
            for metric in ("recall", "ndcg"):
                difference = (frame[metric].reindex(reference.index) - reference[metric]).to_numpy()
                values, counts = np.unique(difference, return_counts=True)
                rng = np.random.default_rng(2026)
                draws = rng.multinomial(len(difference), counts / len(difference), size=10_000)
                low, high = np.quantile(draws @ values / len(difference), [0.025, 0.975])
                prefix = f"{metric}_vs_{label}"
                expected[model].update({f"{prefix}_delta": difference.mean(),
                                        f"{prefix}_low": low, f"{prefix}_high": high})
    pd.testing.assert_frame_equal(comparison, pd.DataFrame.from_dict(expected, orient="index"),
                                  check_like=True, check_names=False, atol=1e-12, rtol=0)


def replay_test(data_dir, final_dir, lock):
    history, held_out = load_snapshot(data_dir, "test")
    temporal = temporal_integrity(history, held_out)
    require(temporal["ordered"] and temporal["shared_pairs"] == 0, "Test chronological split")
    targets = pd.Index(held_out["user_id"].unique())
    activity = history.groupby("user_id").size().reindex(targets, fill_value=0)
    truth = build_ground_truth(held_out, history)
    scores, summaries, lists = {}, {}, {}
    test_dir = final_dir / "test"
    for model in MODELS:
        recorded = read_json(test_dir / f"{model}.json")
        require(recorded["phase"] == "test" and recorded["git_revision"] == lock["code_revision"]
                and recorded["model"] == model
                and recorded["config"] == (None if model == "popularity" else lock["config"]),
                f"{model} provenance")
        recs = pd.read_parquet(test_dir / f"{model}-recommendations.parquet")
        integrity = recommendation_integrity(recs, history, held_out, targets)
        require(integrity == recorded["integrity"] and not any(integrity.values()),
                f"{model} recommendation integrity")
        recalculated = per_user_ranking_metrics(recs, truth, targets).set_index("user_id")
        saved = pd.read_parquet(test_dir / f"{model}-per-user.parquet").set_index("user_id").sort_index()
        cols = ["relevant_count", "list_length", "hits", "recall", "ndcg"]
        pd.testing.assert_frame_equal(recalculated[cols], saved[cols], check_dtype=False,
                                      atol=1e-12, rtol=0)
        scores[model] = saved
        lengths = recs.groupby("user_id").size()
        summaries[model] = {
            "recall_at_10": recalculated["recall"].mean(), "ndcg_at_10": recalculated["ndcg"].mean(),
            "users_hit": int(recalculated["hits"].gt(0).sum()), "target_users": len(targets),
            "scored_users": len(recalculated), "user_coverage": len(lengths) / len(targets),
            "full_k_coverage": int(lengths.eq(10).sum()) / len(targets), "integrity": integrity,
        }
        require(all(np.isclose(value, recorded[key], atol=1e-12, rtol=0)
                    for key, value in summaries[model].items() if key != "integrity"),
                f"{model} aggregate results")
        lists[model] = recs
    verify_comparison(final_dir, scores, summaries)
    hybrid = lists["hybrid"]
    cold = hybrid["user_id"].map(activity).eq(0)
    require(hybrid.loc[cold, "recommendation_source"].eq("popularity").all()
            and hybrid.loc[~cold, "recommendation_source"].eq("als").all(), "Hybrid source by activity")
    cold_pop = lists["popularity"].loc[lambda df: df["user_id"].map(activity).eq(0)]
    keys = ["user_id", "rank", "product_id"]
    pd.testing.assert_frame_equal(
        hybrid.loc[cold, keys].sort_values(keys).reset_index(drop=True),
        cold_pop[keys].sort_values(keys).reset_index(drop=True), check_dtype=False,
    )
    groups = pd.cut(activity, [-1, 0, 2, 5, np.inf], labels=["0", "1–2", "3–5", "6+"])
    cohorts = []
    for label in groups.cat.categories:
        row = {"history_interactions": label, "target_users": int(groups.eq(label).sum())}
        for model in ("hybrid", "popularity"):
            frame = scores[model].loc[lambda df: groups.reindex(df.index).eq(label)]
            row.update({"scored_users": len(frame), f"{model}_recall_at_10": frame["recall"].mean(),
                        f"{model}_ndcg_at_10": frame["ndcg"].mean(),
                        f"{model}_users_hit": int(frame["hits"].gt(0).sum())})
        cohorts.append(row)
    return {"temporal_integrity": temporal, "models": summaries,
            "cold_hybrid_lists_match_popularity": True}, pd.DataFrame(cohorts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "final-dir", "validation-dir", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    data, final, validation = (args.data_dir, args.final_dir, args.validation_dir)
    require(not any(args.out.resolve().is_relative_to(root.resolve())
                    for root in (data, final, validation)), "output must be outside the three input directories")
    manifest = read_json(validation / "input-checksums.json")
    inputs = {}
    for check in manifest["checks"]:
        relative_path = check["object"].split("/local-v1/", 1)[1]
        path = data / relative_path
        md5 = base64.b64encode(file_digest(path, "md5").digest()).decode("ascii")
        require(md5 == check["local_md5"] == check["remote_md5"]
                and path.stat().st_size == check["local_bytes"] == check["remote_bytes"],
                f"E4 snapshot {relative_path}")
        inputs[relative_path] = file_digest(path).hexdigest()
    require(len(inputs) == manifest["files"] == 11, "E4 snapshot file inventory")

    lock, validation_audit = check_validation(data, final, validation)
    test_audit, cohorts = replay_test(data, final, lock)
    source = read_json(final / "test/final-raw.json")
    paths = [*final.glob("*.json"), *final.glob("grid/*.json"), *final.glob("seeds/*.json"),
             final / "finish.log", final / "final-test.log", final / "grid.log", final / "seeds.log",
             final / "final-comparison.csv", *final.glob("test/*.json"),
             *final.glob("test/*.parquet"), final / "test/random_test.csv",
             final / "test/random-per-user.npz"]
    hashes = {f"final/{path.relative_to(final).as_posix()}": file_digest(path).hexdigest()
              for path in sorted(paths)}
    for name in ("comparison.csv", "input-checksums.json", "raw-1.json", "positive-binary-1.json",
                 "requirements-local.txt", "Ket_qua_ALS_Validation.md"):
        hashes[f"validation/{name}"] = file_digest(validation / name).hexdigest()

    args.out.mkdir(parents=True, exist_ok=True)
    audit = {
        "status": "PASS", "producer": {key: source[key] for key in
                                      ("git_revision", "python", "pyspark", "spark_master")},
        "e4_snapshot_sha256": inputs, "record_sha256": hashes,
        "validation": validation_audit, "test": test_audit,
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    cohorts.to_csv(args.out / "hybrid-by-activity.csv", index=False)
    copyfile(final / "final-comparison.csv", args.out / "final-comparison.csv")
    copyfile(final / "locked-validation.json", args.out / "locked-validation.json")
    copyfile(final / "seed-summary.json", args.out / "seed-summary.json")
    copyfile(validation / "comparison.csv", args.out / "validation-screening.csv")
    copyfile(validation / "Ket_qua_ALS_Validation.md", args.out / "validation-screening.md")
    print(f"PASS: verified {len(inputs)} E4 files and saved Final Test results in {args.out}")


if __name__ == "__main__":
    main()
