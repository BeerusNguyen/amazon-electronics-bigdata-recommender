import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment" / "gcp"))

from src.benchmark.t33.build_samples import (  # noqa: E402
    HASH_BUCKETS, build_samples, deduplicate_pairs, id_mapping, map_path, sample_bucket,
    select_sample, split_path, threshold_for,
)
from src.benchmark.t33.validate_samples import validate_dataset  # noqa: E402
from src.models.mappings import validate_spark_id_maps  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    session = (SparkSession.builder.master("local[2]")
               .appName("t33-tests")
               .config("spark.sql.shuffle.partitions", "4")
               .getOrCreate())
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def _ratings(spark, users=300, items_per_user=4):
    rows = [(f"u{u:04d}", f"p{(u * 7 + i) % 500:04d}", float(1 + (u + i) % 5), 1480000000 + 3_000_000 * i)
            for u in range(users) for i in range(items_per_user)]
    return spark.createDataFrame(rows, ["user_id", "product_id", "rating", "timestamp"])


@pytest.mark.skipif(
    os.name == "nt" and not os.environ.get("HADOOP_HOME"),
    reason="Spark Parquet writes on Windows require winutils.exe/HADOOP_HOME; run this integration test on Dataproc/Linux.",
)
def test_t33_builder_is_spark_only_nested_and_valid(spark, tmp_path):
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
    assert manifests[0]["sampling_unit"] == "user"
    assert (dataset / "manifest.json").is_file()
    assert spark.read.parquet((dataset / "test.parquet").as_uri()).where(
        (F.col("user_id") == "u1") & (F.col("product_id") == "p1")
    ).first()["rating"] == 5.0
    report = validate_dataset(spark, str(dataset))
    assert report["total_pairs"] == 9
    assert (dataset / "validation.json").is_file()


def test_t33_latest_policy_is_deterministic(spark):
    source = spark.createDataFrame([
        ("u", "p", 2.0, 100), ("u", "p", 5.0, 200), ("v", "q", 4.0, 150),
    ], ["user_id", "product_id", "rating", "timestamp"])
    latest, counts = deduplicate_pairs(source, "latest")
    assert counts["unique_pairs"] == 2
    assert latest.where("user_id = 'u' AND product_id = 'p'").first()["rating"] == 5.0


def test_user_sampling_keeps_whole_histories_and_nests(spark):
    ratings = _ratings(spark).withColumn("_bucket", sample_bucket(42, "user"))
    small = select_sample(ratings, threshold_for(300, 1200))
    large = select_sample(ratings, threshold_for(800, 1200))
    small_users = {r.user_id for r in small.select("user_id").distinct().collect()}
    large_users = {r.user_id for r in large.select("user_id").distinct().collect()}
    assert small_users and small_users < large_users            # nested, strictly larger
    per_user = {r.user_id: r["count"] for r in large.groupBy("user_id").count().collect()}
    assert set(per_user.values()) == {4}                         # every selected user keeps all 4 ratings
    assert 0.5 < small.count() / 300 < 1.5                       # approximately the target


def test_pair_sampling_is_available_for_comparison(spark):
    ratings = _ratings(spark).withColumn("_bucket", sample_bucket(42, "pair"))
    per_user = select_sample(ratings, threshold_for(300, 1200)).groupBy("user_id").count()
    assert per_user.agg(F.max("count")).first()[0] < 4 or per_user.count() > 75


def test_threshold_math():
    assert threshold_for(2_000_000, 20_553_480) == 97_308  # ceil(97,307.6)
    assert threshold_for(30, 20) == HASH_BUCKETS
    with pytest.raises(ValueError):
        threshold_for(0, 10)


def test_id_maps_are_sorted_contiguous_and_pass_e5_validation(spark):
    history = _ratings(spark, users=50)
    users = id_mapping(history, "user_id", "user_idx")
    items = id_mapping(history, "product_id", "item_idx")
    rows = users.orderBy("user_idx").collect()
    assert [r.user_idx for r in rows] == list(range(50))
    assert [r.user_id for r in rows] == sorted(r.user_id for r in rows)
    validate_spark_id_maps(history, users, items)  # E5's own check: string IDs, int32, contiguous, full coverage


def test_layout_matches_what_e5_reads():
    assert split_path("gs://b/t33_2m", "train") == "gs://b/t33_2m/train.parquet"
    assert map_path("gs://b/t33_2m", "validation", "user") == "gs://b/t33_2m/audit/validation/user_id_map.parquet"
    assert map_path("gs://b/t33_2m", "test", "item") == "gs://b/t33_2m/audit/test/item_id_map.parquet"


def test_entry_module_runs_a_module_like_python_m():
    result = subprocess.run([sys.executable, str(ROOT / "deployment" / "gcp" / "entry_module.py"), "json.tool", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0 and "json.tool" in result.stdout


def test_submit_describes_t33_manifests():
    import submit
    manifest = {"dataset_name": "t33_2m", "actual_unique_pairs": 2002970, "sampling_unit": "user",
                "sampling_seed": 42, "rating_deduplication_rule": "latest", "source_version": "v1"}
    assert submit.describe_manifest(manifest) == "t33=t33_2m;pairs=2002970;unit=user;seed=42;rule=latest;source=v1"
    assert submit.describe_manifest(json.loads(json.dumps({"ratings_sha256": "a" * 64, "seed": 42,
                                                           "user_cohort_basis_points": 500}))).startswith("ratings_sha256=")
