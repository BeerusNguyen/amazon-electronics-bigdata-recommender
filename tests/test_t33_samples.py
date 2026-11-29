import os
from pathlib import Path

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.benchmark.t33.build_samples import build_samples, deduplicate_pairs
from src.benchmark.t33.validate_samples import validate_dataset


@pytest.mark.skipif(
    os.name == "nt" and not os.environ.get("HADOOP_HOME"),
    reason="Spark Parquet writes on Windows require winutils.exe/HADOOP_HOME; run this integration test on Dataproc/Linux.",
)
def test_t33_builder_is_spark_only_nested_and_valid(tmp_path):
    spark = (SparkSession.builder.master("local[2]")
             .appName("t33-sample-test")
             .config("spark.sql.shuffle.partitions", "2")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        # One pair changes from train to test.  T33 defaults to the E3/latest
        # rule, so its retained row must be the later one.
        rows = [
            ("u1", "p1", 3.0, 1483228800), ("u1", "p1", 5.0, 1514764800),
            ("u1", "p2", 4.0, 1491004800), ("u1", "p3", 5.0, 1514764800),
            ("u2", "p1", 4.0, 1483228800), ("u2", "p2", 3.0, 1491004800),
            ("u2", "p3", 5.0, 1514764800), ("u3", "p1", 5.0, 1483228800),
            ("u3", "p2", 4.0, 1491004800), ("u3", "p3", 2.0, 1514764800),
        ]
        source = tmp_path / "ratings_enriched"
        spark.createDataFrame(rows, ["user_id", "product_id", "rating", "timestamp"]).write.parquet(source.as_uri())
        manifests = build_samples(spark, str(source), str(tmp_path / "out"), [9], seed=7)
        dataset = tmp_path / "out" / "t33_9"
        assert manifests[0]["actual_unique_pairs"] == 9
        assert manifests[0]["rating_deduplication_rule"] == "latest"
        assert (dataset / "manifest.json").is_file()
        assert spark.read.parquet((dataset / "test").as_uri()).where(
            (F.col("user_id") == "u1") & (F.col("product_id") == "p1")
        ).first()["rating"] == 5.0
        report = validate_dataset(spark, str(dataset))
        assert report["total_pairs"] == 9
        assert (dataset / "validation.json").is_file()
    finally:
        spark.stop()


def test_t33_latest_policy_is_deterministic():
    spark = (SparkSession.builder.master("local[2]")
             .appName("t33-dedup-test")
             .config("spark.sql.shuffle.partitions", "2")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        source = spark.createDataFrame([
            ("u", "p", 2.0, 100), ("u", "p", 5.0, 200), ("v", "q", 4.0, 150),
        ], ["user_id", "product_id", "rating", "timestamp"])
        latest, counts = deduplicate_pairs(source, "latest")
        assert counts["unique_pairs"] == 2
        assert latest.where("user_id = 'u' AND product_id = 'p'").first()["rating"] == 5.0
    finally:
        spark.stop()
