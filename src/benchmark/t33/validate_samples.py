"""Validate a T33 dataset with Spark without collecting ratings to the driver."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.benchmark.t33.build_samples import (
    REQUIRED_COLUMNS,
    SPLIT_NAMES,
    TRAIN_CUTOFF,
    VALIDATION_CUTOFF,
    _write_manifest,
    join_path,
    map_path,
    spark_path,
    split_path,
)
from src.common.spark_utils import get_spark, read_parquet


LOGGER = logging.getLogger(__name__)


def _scalar(frame: DataFrame, expression, name: str) -> int:
    return int(frame.agg(expression.alias(name)).first()[name] or 0)


def _assert_required_columns(frame: DataFrame, name: str) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} missing required column(s): {', '.join(missing)}")


def _validate_split(frame: DataFrame, name: str) -> dict[str, int]:
    _assert_required_columns(frame, name)
    expected_types = {"user_id": "string", "product_id": "string", "rating": "double", "timestamp": "bigint"}
    actual_types = dict(frame.dtypes)
    incorrect_types = {column: actual_types.get(column) for column, expected in expected_types.items()
                       if actual_types.get(column) != expected}
    if incorrect_types:
        raise ValueError(f"{name} has incompatible data types: {incorrect_types}; expected {expected_types}")
    invalid = (
        F.col("user_id").isNull() | (F.length(F.trim("user_id")) == 0)
        | F.col("product_id").isNull() | (F.length(F.trim("product_id")) == 0)
        | F.col("rating").isNull() | ~F.col("rating").isin(1.0, 2.0, 3.0, 4.0, 5.0)
        | F.col("timestamp").isNull() | (F.col("timestamp") <= 0)
    )
    rows = _scalar(frame, F.count("*"), "rows")
    if not rows:
        raise ValueError(f"{name} is empty")
    invalid_rows = _scalar(frame, F.sum(F.when(invalid, 1).otherwise(0)), "invalid_rows")
    duplicates = _scalar(
        frame.groupBy("user_id", "product_id").count().where(F.col("count") > 1),
        F.count("*"), "duplicate_pairs",
    )
    if invalid_rows or duplicates:
        raise ValueError(f"{name}: invalid_rows={invalid_rows}, duplicate_pairs={duplicates}")
    range_row = frame.agg(F.min("timestamp").alias("min_timestamp"), F.max("timestamp").alias("max_timestamp")).first()
    return {
        "rows": rows,
        "users": _scalar(frame, F.countDistinct("user_id"), "users"),
        "items": _scalar(frame, F.countDistinct("product_id"), "items"),
        "relevant_rows": _scalar(frame, F.sum(F.when(F.col("rating") >= 4, 1).otherwise(0)), "relevant_rows"),
        "min_timestamp": int(range_row["min_timestamp"]),
        "max_timestamp": int(range_row["max_timestamp"]),
    }


def _assert_no_overlap(left: DataFrame, right: DataFrame, left_name: str, right_name: str) -> None:
    overlap = left.select("user_id", "product_id").join(
        right.select("user_id", "product_id"), ["user_id", "product_id"], "inner"
    ).limit(1).count()
    if overlap:
        raise ValueError(f"split overlap found between {left_name} and {right_name}")


def _validate_mapping(mapping: DataFrame, history: DataFrame, id_column: str, index_column: str, label: str) -> None:
    if mapping.columns != [id_column, index_column]:
        raise ValueError(f"{label} has columns {mapping.columns}, expected {[id_column, index_column]}")
    expected = _scalar(history, F.countDistinct(id_column), "expected")
    actual = _scalar(mapping, F.count("*"), "actual")
    duplicate_ids = _scalar(mapping.groupBy(id_column).count().where(F.col("count") > 1), F.count("*"), "duplicates")
    stats = mapping.agg(F.min(index_column).alias("min"), F.max(index_column).alias("max"), F.countDistinct(index_column).alias("distinct")).first()
    contiguous = actual == expected and actual == int(stats["distinct"] or 0) and (actual == 0 or (stats["min"] == 0 and stats["max"] == actual - 1))
    missing = history.select(id_column).distinct().join(mapping.select(id_column), id_column, "left_anti").limit(1).count()
    if duplicate_ids or missing or not contiguous:
        raise ValueError(f"invalid {label}: expected={expected}, actual={actual}, duplicate_ids={duplicate_ids}, missing={missing}")


def validate_dataset(spark: SparkSession, dataset_path: str) -> dict:
    """Raise on an invalid artifact and write an auditable Spark-only summary."""
    splits = {name: read_parquet(spark, split_path(dataset_path, name)) for name in SPLIT_NAMES}
    report = {name: _validate_split(frame, name) for name, frame in splits.items()}
    if report["train"]["max_timestamp"] >= TRAIN_CUTOFF:
        raise ValueError("train violates its exclusive cutoff")
    if not (TRAIN_CUTOFF <= report["validation"]["min_timestamp"] <= report["validation"]["max_timestamp"] < VALIDATION_CUTOFF):
        raise ValueError("validation violates its inclusive/exclusive cutoffs")
    if report["test"]["min_timestamp"] < VALIDATION_CUTOFF:
        raise ValueError("test violates its inclusive cutoff")
    _assert_no_overlap(splits["train"], splits["validation"], "train", "validation")
    _assert_no_overlap(splits["train"], splits["test"], "train", "test")
    _assert_no_overlap(splits["validation"], splits["test"], "validation", "test")

    histories = {
        "validation": splits["train"],
        "test": splits["train"].unionByName(splits["validation"]),
    }
    for snapshot, history in histories.items():
        _validate_mapping(read_parquet(spark, map_path(dataset_path, snapshot, "user")), history, "user_id", "user_idx", f"{snapshot} user mapping")
        _validate_mapping(read_parquet(spark, map_path(dataset_path, snapshot, "item")), history, "product_id", "item_idx", f"{snapshot} item mapping")

    distribution = None
    for name, frame in splits.items():
        part = frame.groupBy("rating").count().withColumn("split", F.lit(name)).select("split", "rating", "count")
        distribution = part if distribution is None else distribution.unionByName(part)
    distribution.write.mode("overwrite").parquet(spark_path(join_path(dataset_path, "audit", "rating_distribution")))
    report["total_pairs"] = sum(report[name]["rows"] for name in splits)
    report["validated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(spark, dataset_path, report, filename="validation.json")
    LOGGER.info("T33 validation passed: %s pairs at %s", f"{report['total_pairs']:,}", dataset_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="a t33_* directory, local or gs://")
    parser.add_argument("--shuffle-partitions", type=int, default=200)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spark = get_spark("T33-sample-validation", args.shuffle_partitions)
    try:
        print(json.dumps(validate_dataset(spark, args.dataset), ensure_ascii=False, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
