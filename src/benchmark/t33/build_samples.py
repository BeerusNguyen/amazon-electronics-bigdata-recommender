"""Build reproducible T33 benchmark splits from E3 ``ratings_enriched``.

The builder deliberately does not reuse E4's local/Pandas workflow.  Every
operation over ratings is a Spark DataFrame operation and every data artifact
is written through Spark, so ``--out gs://...`` is a durable GCS destination
when the job runs on Dataproc.

The target size is the number of *unique user--item pairs after
deduplication*, across train, validation and test.  Samples are nested: a
smaller target is a deterministic subset of every larger target in the same
run.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.common.spark_utils import get_spark, read_parquet


LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = ("user_id", "product_id", "rating", "timestamp")
TRAIN_CUTOFF = 1485907200  # 2017-02-01T00:00:00Z, exclusive
VALIDATION_CUTOFF = 1506816000  # 2017-10-01T00:00:00Z, exclusive


def join_path(base: str, *parts: str) -> str:
    """Join local, HDFS, and gs:// paths without converting a URI to Path."""
    return base.rstrip("/") + "/" + "/".join(part.strip("/") for part in parts)


def spark_path(path: str) -> str:
    """Return a Spark/Hadoop-safe URI for a local path, preserving gs://."""
    return path if "://" in path else Path(path).resolve().as_uri()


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
    selection window.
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


def rank_nested_sample(pairs: DataFrame, seed: int) -> DataFrame:
    """Create one globally ordered, deterministic sequence of pairs.

    The ranking requires one documented global shuffle.  Persisting it lets
    2M, 5M, and 10M samples reuse the same ordering and guarantees nesting.
    """
    sample_hash = F.xxhash64("user_id", "product_id", F.lit(seed))
    order = Window.orderBy(sample_hash.asc(), F.col("user_id").asc(), F.col("product_id").asc())
    return pairs.withColumn("_sample_rank", F.row_number().over(order))


def split_by_time(pairs: DataFrame) -> dict[str, DataFrame]:
    return {
        "train": pairs.where(F.col("timestamp") < TRAIN_CUTOFF),
        "validation": pairs.where(
            (F.col("timestamp") >= TRAIN_CUTOFF) & (F.col("timestamp") < VALIDATION_CUTOFF)
        ),
        "test": pairs.where(F.col("timestamp") >= VALIDATION_CUTOFF),
    }


def id_mapping(history: DataFrame, id_column: str, index_column: str) -> DataFrame:
    """Create an ordered, zero-based mapping entirely with Spark."""
    order = Window.orderBy(F.col(id_column).asc())
    return (
        history.select(id_column).distinct()
        .withColumn(index_column, (F.row_number().over(order) - 1).cast("int"))
        .select(id_column, index_column)
    )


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


def _write_splits_and_maps(sample: DataFrame, destination: str) -> dict[str, int]:
    splits = split_by_time(sample)
    counts: dict[str, int] = {}
    for name, frame in splits.items():
        count = frame.count()
        if not count:
            raise ValueError(f"{name} is empty. Increase --targets or choose a source spanning all time periods.")
        frame.write.mode("errorifexists").parquet(spark_path(join_path(destination, name)))
        counts[name] = count

    histories = {
        "validation": splits["train"],
        "test": splits["train"].unionByName(splits["validation"]),
    }
    for snapshot, history in histories.items():
        id_mapping(history, "user_id", "user_idx").write.mode("errorifexists").parquet(
            spark_path(join_path(destination, "mappings", snapshot, "users"))
        )
        id_mapping(history, "product_id", "item_idx").write.mode("errorifexists").parquet(
            spark_path(join_path(destination, "mappings", snapshot, "items"))
        )
    return counts


def build_samples(
    spark: SparkSession,
    source_path: str,
    output_root: str,
    targets: Iterable[int],
    seed: int = 42,
    deduplication_policy: str = "latest",
    source_version: str = "unspecified",
    source_has_full_history: bool = False,
) -> list[dict]:
    """Create nested T33 datasets and write all durable artifacts with Spark."""
    if deduplication_policy == "earliest" and not source_has_full_history:
        raise ValueError(
            "earliest requires --source-has-full-history. ratings_enriched normally already keeps latest pairs."
        )
    normalized, source_counts = normalize_and_validate_source(read_parquet(spark, source_path))
    deduplicated, dedup_counts = deduplicate_pairs(normalized, deduplication_policy)
    ranked = rank_nested_sample(deduplicated, seed).persist(StorageLevel.DISK_ONLY)
    targets = sorted(set(int(target) for target in targets))
    if not targets or targets[0] <= 0:
        raise ValueError("--targets must contain one or more positive integers")
    if targets[-1] > dedup_counts["unique_pairs"]:
        raise ValueError(
            f"largest target ({targets[-1]:,}) exceeds available unique pairs "
            f"({dedup_counts['unique_pairs']:,})"
        )
    manifests: list[dict] = []
    try:
        for target in targets:
            label = f"t33_{target // 1_000_000}m" if target % 1_000_000 == 0 else f"t33_{target}"
            destination = join_path(output_root, label)
            if path_exists(spark, destination):
                raise FileExistsError(f"output already exists: {destination}. Choose a new --out path.")
            sample = ranked.where(F.col("_sample_rank") <= target).drop("_sample_rank")
            counts = _write_splits_and_maps(sample, destination)
            dimensions = sample.agg(
                F.countDistinct("user_id").alias("user_count"),
                F.countDistinct("product_id").alias("item_count"),
            ).first().asDict()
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
                "sampling_method": "global deterministic xxhash64(user_id, product_id, seed) order; nested exact pair prefixes",
                "sampling_seed": seed,
                "target_unique_pairs": target,
                "actual_unique_pairs": sum(counts.values()),
                "user_count": int(dimensions["user_count"] or 0),
                "item_count": int(dimensions["item_count"] or 0),
                "source_rows": source_counts["source_rows"],
                "source_invalid_rows": source_counts["invalid_rows"],
                "after_exact_duplicates": dedup_counts["after_exact_duplicates"],
                "available_unique_pairs": dedup_counts["unique_pairs"],
                "train_count": counts["train"],
                "validation_count": counts["validation"],
                "test_count": counts["test"],
                "train_cutoff": "timestamp < 2017-02-01T00:00:00Z",
                "validation_cutoff": "2017-02-01T00:00:00Z <= timestamp < 2017-10-01T00:00:00Z",
                "test_cutoff": "timestamp >= 2017-10-01T00:00:00Z",
                "large_shuffle_operations": ["pair deduplication window", "global deterministic sample ordering", "ID mapping ordering"],
                "code_commit": git_commit(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _write_manifest(spark, destination, manifest)
            manifests.append(manifest)
            LOGGER.info("Created %s with %,d pairs at %s", label, sum(counts.values()), destination)
    finally:
        ranked.unpersist()
    return manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="ratings_enriched Parquet directory, including gs:// URI")
    parser.add_argument("--out", required=True, help="new parent directory for t33_*/ outputs, including gs:// URI")
    parser.add_argument("--targets", type=int, nargs="+", default=[2_000_000, 5_000_000, 10_000_000])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deduplication-policy", choices=("latest", "earliest"), default="latest")
    parser.add_argument("--source-has-full-history", action="store_true",
                        help="required acknowledgement before using --deduplication-policy earliest")
    parser.add_argument("--source-version", default="unspecified", help="E3 data version, commit, or immutable object version")
    parser.add_argument("--shuffle-partitions", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spark = get_spark("T33-sample-builder", args.shuffle_partitions)
    try:
        build_samples(
            spark, args.source, args.out, args.targets, args.seed, args.deduplication_policy,
            args.source_version, args.source_has_full_history,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
