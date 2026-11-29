"""Build reproducible T33 benchmark splits from E3 ``ratings_enriched``.

The builder deliberately does not reuse E4's local/Pandas workflow.  Every
operation over ratings is a distributed Spark DataFrame operation and every data
artifact is written through Spark, so ``--out gs://...`` is a durable GCS
destination when the job runs on Dataproc.

Sampling follows E4's method: a deterministic hash of ``user_id`` (with a seed)
selects whole **users** and keeps each selected user's full history.  Sampling
individual pairs instead would leave most users with a single rating and make
the share of warm (train-seen) users change with sample size, so the benchmark
would compare different data shapes rather than different data volumes.

The target size is the number of unique user--item pairs after deduplication,
across train, validation and test.  Because whole users are selected, sizes are
approximate (typically within 0.5% of the target); the actual count is in each
manifest.  Samples are nested: every user in a smaller sample is also in every
larger sample of the same run, because they share the hash and use a higher
threshold.

Output uses E4's layout (``train.parquet``, ``validation.parquet``,
``test.parquet``, ``audit/<phase>/{user,item}_id_map.parquet``), so E5
(``src.models.run_e5 --data-dir <sample>``) reads a T33 sample unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from src.common.spark_utils import get_spark, read_parquet


LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = ("user_id", "product_id", "rating", "timestamp")
TRAIN_CUTOFF = 1485907200  # 2017-02-01T00:00:00Z, exclusive
VALIDATION_CUTOFF = 1506816000  # 2017-10-01T00:00:00Z, exclusive
HASH_BUCKETS = 1_000_000  # threshold resolution: parts per million of users
SPLIT_NAMES = ("train", "validation", "test")


def join_path(base: str, *parts: str) -> str:
    """Join local, HDFS, and gs:// paths without converting a URI to Path."""
    return base.rstrip("/") + "/" + "/".join(part.strip("/") for part in parts)


def spark_path(path: str) -> str:
    """Return a Spark/Hadoop-safe URI for a local path, preserving gs://."""
    return path if "://" in path else Path(path).resolve().as_uri()


def split_path(destination: str, name: str) -> str:
    """E4/E5 file name of a split (a Spark Parquet directory named like E4's file)."""
    return join_path(destination, f"{name}.parquet")


def map_path(destination: str, phase: str, entity: str) -> str:
    """E4/E5 location of an ID map; ``entity`` is ``user`` or ``item``."""
    return join_path(destination, "audit", phase, f"{entity}_id_map.parquet")


def path_exists(spark: SparkSession, path: str) -> bool:
    """Ask Hadoop's filesystem, which works for local paths and gs:// URIs."""
    if "://" not in path:
        return Path(path).exists()
    jvm = spark.sparkContext._jvm
    hadoop_path = jvm.org.apache.hadoop.fs.Path(path)
    return bool(hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()).exists(hadoop_path))


def git_commit() -> str:
    """Return the build commit when available without making it a requirement."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def require_source_schema(source: DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in source.columns]
    if missing:
        raise ValueError(
            "ratings_enriched is missing required column(s): " + ", ".join(missing)
        )


def normalize_and_validate_source(source: DataFrame) -> tuple[DataFrame, dict[str, int]]:
    """Select T33 fields and reject invalid source rows before sampling.

    E3's enriched dataset is expected to already be cleaned.  Counting invalid
    rows here makes an accidental schema or upstream-policy change visible in
    the T33 manifest instead of silently changing a benchmark dataset.
    """
    require_source_schema(source)
    base = source.select(
        F.trim(F.col("user_id").cast("string")).alias("user_id"),
        F.trim(F.col("product_id").cast("string")).alias("product_id"),
        F.col("rating").cast("double").alias("rating"),
        F.col("timestamp").cast("long").alias("timestamp"),
    )
    invalid = (
        F.col("user_id").isNull()
        | (F.length("user_id") == 0)
        | F.col("product_id").isNull()
        | (F.length("product_id") == 0)
        | F.col("rating").isNull()
        | ~F.col("rating").isin(1.0, 2.0, 3.0, 4.0, 5.0)
        | F.col("timestamp").isNull()
        | (F.col("timestamp") <= 0)
    )
    counts = base.agg(
        F.count("*").alias("source_rows"),
        F.sum(F.when(invalid, 1).otherwise(0)).cast("long").alias("invalid_rows"),
    ).first().asDict()
    if counts["invalid_rows"]:
        raise ValueError(
            f"ratings_enriched has {counts['invalid_rows']:,} invalid row(s); fix E3 input before T33."
        )
    return base, {key: int(value or 0) for key, value in counts.items()}


def deduplicate_pairs(source: DataFrame, policy: str) -> tuple[DataFrame, dict[str, int]]:
    """Use one explicit rating rule for all T33 samples.

    ``latest`` is the default because it matches E3's ``ratings_enriched``.
    It intentionally does not claim compatibility with E4's earliest-event
    split.  Exact duplicate rows are removed before the deterministic pair
    selection window (partitioned by pair, so it stays distributed).
    """
    if policy not in {"latest", "earliest"}:
        raise ValueError("deduplication policy must be 'latest' or 'earliest'")
    without_exact_duplicates = source.dropDuplicates(list(REQUIRED_COLUMNS))
    ordering = [F.col("timestamp").desc(), F.col("rating").desc()]
    if policy == "earliest":
        ordering = [F.col("timestamp").asc(), F.col("rating").asc()]
    window = Window.partitionBy("user_id", "product_id").orderBy(*ordering)
    deduplicated = (
        without_exact_duplicates.withColumn("_pair_rank", F.row_number().over(window))
        .where(F.col("_pair_rank") == 1)
        .drop("_pair_rank")
    )
    counts = source.agg(F.count("*").alias("source_rows")).crossJoin(
        without_exact_duplicates.agg(F.count("*").alias("after_exact_duplicates"))
    ).crossJoin(deduplicated.agg(F.count("*").alias("unique_pairs"))).first().asDict()
    return deduplicated, {key: int(value or 0) for key, value in counts.items()}


def sample_bucket(seed: int, unit: str = "user"):
    """Deterministic bucket in [0, HASH_BUCKETS) per user (default) or per pair."""
    columns = ["user_id"] if unit == "user" else ["user_id", "product_id"]
    return F.pmod(F.xxhash64(*columns, F.lit(seed)), F.lit(HASH_BUCKETS))


def threshold_for(target: int, available_pairs: int) -> int:
    """Smallest bucket threshold whose expected pair count reaches ``target``."""
    if target <= 0:
        raise ValueError("targets must be positive")
    return min(HASH_BUCKETS, math.ceil(target / available_pairs * HASH_BUCKETS))


def select_sample(pairs: DataFrame, threshold: int) -> DataFrame:
    """Keep rows whose precomputed ``_bucket`` is below ``threshold`` (distributed filter)."""
    return pairs.where(F.col("_bucket") < threshold).drop("_bucket")


def split_by_time(pairs: DataFrame) -> dict[str, DataFrame]:
    return {
        "train": pairs.where(F.col("timestamp") < TRAIN_CUTOFF),
        "validation": pairs.where(
            (F.col("timestamp") >= TRAIN_CUTOFF) & (F.col("timestamp") < VALIDATION_CUTOFF)
        ),
        "test": pairs.where(F.col("timestamp") >= VALIDATION_CUTOFF),
    }


def id_mapping(history: DataFrame, id_column: str, index_column: str) -> DataFrame:
    """Sorted, zero-based, contiguous int32 IDs, computed without a single partition.

    A global sort range-partitions the distinct IDs across executors; zipWithIndex
    then numbers them using per-partition counts, so no step gathers all IDs into
    one task.  The order matches E4 (ascending string ID).
    """
    spark = history.sparkSession
    ordered = history.select(id_column).distinct().orderBy(F.col(id_column).asc())
    indexed = ordered.rdd.zipWithIndex().map(lambda pair: (pair[0][0], int(pair[1])))
    schema = StructType([
        StructField(id_column, StringType(), False),
        StructField(index_column, IntegerType(), False),
    ])
    return spark.createDataFrame(indexed, schema)


def _write_manifest(spark: SparkSession, destination: str, manifest: dict, filename: str = "manifest.json") -> None:
    """Write a small JSON object via Hadoop FS, including to GCS.

    The manifest is intentionally tiny.  No rating records are moved to the
    driver and the only driver-side payload is this already-aggregated dict.
    """
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    jvm = spark.sparkContext._jvm
    hadoop_path = jvm.org.apache.hadoop.fs.Path(spark_path(join_path(destination, filename)))
    filesystem = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    stream = filesystem.create(hadoop_path, True)
    try:
        stream.write(bytearray(payload.encode("utf-8")))
    finally:
        stream.close()


def _write_splits_and_maps(sample: DataFrame, destination: str) -> tuple[dict[str, int], dict[str, float]]:
    splits = split_by_time(sample)
    counts: dict[str, int] = {}
    seconds: dict[str, float] = {}
    started = time.perf_counter()
    for name, frame in splits.items():
        count = frame.count()
        if not count:
            raise ValueError(f"{name} is empty. Increase --targets or choose a source spanning all time periods.")
        frame.write.mode("errorifexists").parquet(spark_path(split_path(destination, name)))
        counts[name] = count
    seconds["splits"] = round(time.perf_counter() - started, 2)

    started = time.perf_counter()
    histories = {
        "validation": splits["train"],
        "test": splits["train"].unionByName(splits["validation"]),
    }
    for snapshot, history in histories.items():
        id_mapping(history, "user_id", "user_idx").write.mode("errorifexists").parquet(
            spark_path(map_path(destination, snapshot, "user"))
        )
        id_mapping(history, "product_id", "item_idx").write.mode("errorifexists").parquet(
            spark_path(map_path(destination, snapshot, "item"))
        )
    seconds["id_maps"] = round(time.perf_counter() - started, 2)
    return counts, seconds


def build_samples(
    spark: SparkSession,
    source_path: str,
    output_root: str,
    targets: Iterable[int],
    seed: int = 42,
    deduplication_policy: str = "latest",
    source_version: str = "unspecified",
    source_has_full_history: bool = False,
    include_full: bool = False,
    sampling_unit: str = "user",
    code_commit: str | None = None,
) -> list[dict]:
    """Create nested T33 datasets and write all durable artifacts with Spark."""
    if deduplication_policy == "earliest" and not source_has_full_history:
        raise ValueError(
            "earliest requires --source-has-full-history. ratings_enriched normally already keeps latest pairs."
        )
    if sampling_unit not in {"user", "pair"}:
        raise ValueError("sampling unit must be 'user' or 'pair'")
    run_started = time.perf_counter()
    normalized, source_counts = normalize_and_validate_source(read_parquet(spark, source_path))
    deduplicated, dedup_counts = deduplicate_pairs(normalized, deduplication_policy)
    bucketed = deduplicated.withColumn("_bucket", sample_bucket(seed, sampling_unit)).persist(StorageLevel.DISK_ONLY)
    available = dedup_counts["unique_pairs"]
    plan = [(f"t33_{t // 1_000_000}m" if t % 1_000_000 == 0 else f"t33_{t}", int(t), threshold_for(int(t), available))
            for t in sorted(set(int(t) for t in targets))]
    if not plan and not include_full:
        raise ValueError("--targets must contain one or more positive integers (or use --include-full)")
    if plan and plan[-1][1] > available:
        raise ValueError(f"largest target ({plan[-1][1]:,}) exceeds available unique pairs ({available:,})")
    if include_full:
        plan.append(("t33_full", available, HASH_BUCKETS))
    for label, _, _ in plan:
        if path_exists(spark, join_path(output_root, label)):
            raise FileExistsError(f"output already exists: {join_path(output_root, label)}. Choose a new --out path.")
    prepare_seconds = round(time.perf_counter() - run_started, 2)

    manifests: list[dict] = []
    try:
        for label, target, threshold in plan:
            destination = join_path(output_root, label)
            started = time.perf_counter()
            sample = select_sample(bucketed, threshold).persist(StorageLevel.DISK_ONLY)
            try:
                counts, stage_seconds = _write_splits_and_maps(sample, destination)
                dimensions = sample.agg(
                    F.countDistinct("user_id").alias("user_count"),
                    F.countDistinct("product_id").alias("item_count"),
                ).first().asDict()
            finally:
                sample.unpersist()
            actual = sum(counts.values())
            manifest = {
                "dataset_name": label,
                "source": "ratings_enriched",
                "source_path": source_path,
                "source_version": source_version,
                "rating_deduplication_rule": deduplication_policy,
                "e4_compatibility": (
                    "not equivalent to E4 main split: T33 uses latest pair selection"
                    if deduplication_policy == "latest"
                    else "uses earliest pair selection; source must retain full rating history to be E4-comparable"
                ),
                "sampling_unit": sampling_unit,
                "sampling_method": (
                    f"pmod(xxhash64({'user_id' if sampling_unit == 'user' else 'user_id, product_id'}, seed), "
                    f"{HASH_BUCKETS}) < threshold; "
                    + ("whole users with full history (E4 method); " if sampling_unit == "user" else "independent pairs; ")
                    + "nested across sizes"
                ),
                "sampling_seed": seed,
                "sampling_threshold": threshold,
                "sampling_threshold_buckets": HASH_BUCKETS,
                "target_unique_pairs": target,
                "target_is_approximate": sampling_unit == "user" and threshold < HASH_BUCKETS,
                "actual_unique_pairs": actual,
                "actual_vs_target_pct": round((actual - target) / target * 100, 3),
                "user_count": int(dimensions["user_count"] or 0),
                "item_count": int(dimensions["item_count"] or 0),
                "source_rows": source_counts["source_rows"],
                "source_invalid_rows": source_counts["invalid_rows"],
                "after_exact_duplicates": dedup_counts["after_exact_duplicates"],
                "available_unique_pairs": available,
                "train_count": counts["train"],
                "validation_count": counts["validation"],
                "test_count": counts["test"],
                "train_cutoff": "timestamp < 2017-02-01T00:00:00Z",
                "validation_cutoff": "2017-02-01T00:00:00Z <= timestamp < 2017-10-01T00:00:00Z",
                "test_cutoff": "timestamp >= 2017-10-01T00:00:00Z",
                "layout": "E4-compatible: train/validation/test.parquet, audit/<phase>/{user,item}_id_map.parquet",
                "large_shuffle_operations": ["pair deduplication window (partitioned by pair)",
                                             "distinct + range-partitioned sort for ID maps"],
                "build_seconds": {
                    "shared_read_validate_deduplicate": prepare_seconds,
                    **stage_seconds,
                    "this_sample_total": round(time.perf_counter() - started, 2),
                },
                "code_commit": code_commit or git_commit(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _write_manifest(spark, destination, manifest)
            manifests.append(manifest)
            LOGGER.info("Created %s with %s pairs at %s", label, f"{actual:,}", destination)
    finally:
        bucketed.unpersist()
    return manifests


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="ratings_enriched Parquet directory, including gs:// URI")
    parser.add_argument("--out", required=True, help="new parent directory for t33_*/ outputs, including gs:// URI")
    parser.add_argument("--targets", type=int, nargs="*", default=[2_000_000, 5_000_000, 10_000_000],
                        help="approximate unique pairs per sample (whole users are kept)")
    parser.add_argument("--include-full", action="store_true", help="also write the complete dataset as t33_full")
    parser.add_argument("--sampling-unit", choices=("user", "pair"), default="user",
                        help="user (default, E4 method) or pair (for comparison only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deduplication-policy", choices=("latest", "earliest"), default="latest")
    parser.add_argument("--source-has-full-history", action="store_true",
                        help="required acknowledgement before using --deduplication-policy earliest")
    parser.add_argument("--source-version", default="unspecified", help="E3 data version, commit, or immutable object version")
    parser.add_argument("--code-commit", default=None, help="git commit to record (Dataproc batches have no .git)")
    parser.add_argument("--shuffle-partitions", type=int, default=200)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spark = get_spark("T33-sample-builder", args.shuffle_partitions)
    try:
        manifests = build_samples(
            spark, args.source, args.out, args.targets, args.seed, args.deduplication_policy,
            args.source_version, args.source_has_full_history, args.include_full,
            args.sampling_unit, args.code_commit,
        )
        print("T33_MANIFESTS " + json.dumps(manifests, ensure_ascii=False))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
