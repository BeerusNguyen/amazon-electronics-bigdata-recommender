"""Unit tests for the E7 GCP deployment helpers (no Spark session or cloud access needed)."""
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment" / "gcp"))

from src.common import spark_utils  # noqa: E402
from src.common.storage import RemotePath, as_path, is_uri  # noqa: E402
from src.models.run_e5 import main as run_e5_main, print_top10_recommendations  # noqa: E402
import build_package  # noqa: E402
import submit  # noqa: E402


# --- storage paths -----------------------------------------------------------------------------
def test_as_path_keeps_local_paths_and_wraps_uris():
    assert isinstance(as_path("data/processed/e4"), Path)
    remote = as_path("gs://bucket/processed/e4/")
    assert isinstance(remote, RemotePath)
    assert str(remote) == "gs://bucket/processed/e4"
    assert is_uri("gs://b/x") and not is_uri(r"C:\data\x")


def test_remote_path_supports_the_path_operations_used_by_e5():
    out = as_path("gs://bucket/runs/r1/e5")
    model = out / "models" / "als-validation"
    assert str(model) == "gs://bucket/runs/r1/e5/models/als-validation"
    assert str(model.with_suffix(".json")) == "gs://bucket/runs/r1/e5/models/als-validation.json"
    assert str((out / "metrics" / "a.json").parent) == "gs://bucket/runs/r1/e5/metrics"
    assert str((out / "metrics" / "a.json").relative_to(out)).replace("\\", "/") == "metrics/a.json"
    assert as_path("gs://bucket").parent == as_path("gs://bucket")  # never above the bucket
    assert model.name == "als-validation"
    model.mkdir(parents=True, exist_ok=True)  # no-op, must not touch the local disk
    assert not Path("gs:").exists()


def test_remote_path_needs_spark_for_io():
    with pytest.raises(RuntimeError, match="active SparkSession"):
        as_path("gs://bucket/x.json").exists()


def test_run_e5_cli_parses_gcs_uris_without_collapsing_slashes(monkeypatch):
    seen = {}

    def fake_read_config(path):
        seen["config"] = path
        raise SystemExit(0)

    monkeypatch.setattr("src.models.run_e5._read_config", fake_read_config)
    with pytest.raises(SystemExit):
        run_e5_main(["run-all", "--config", "gs://bucket/code/r1/e5.json",
                     "--data-dir", "gs://bucket/processed/e4"])
    assert str(seen["config"]) == "gs://bucket/code/r1/e5.json"


# --- spark session mode ------------------------------------------------------------------------
def test_spark_submit_detection_uses_gateway_variable(monkeypatch):
    monkeypatch.delenv("PYSPARK_GATEWAY_PORT", raising=False)
    assert not spark_utils.launched_by_spark_submit()
    monkeypatch.setenv("PYSPARK_GATEWAY_PORT", "12345")
    assert spark_utils.launched_by_spark_submit()


def test_write_parquet_never_uses_local_fallback_for_uris():
    class FailingWriter:
        def parquet(self, path):
            raise RuntimeError("cloud write failed")

        def mode(self, _):
            return self

    class Frame:
        write = FailingWriter()

    with pytest.raises(RuntimeError, match="cloud write failed"):
        spark_utils.write_parquet(Frame(), "gs://bucket/out", writer="auto")


# --- E5 printout limit -------------------------------------------------------------------------
def test_print_limit_shows_only_first_users(capsys):
    recs = pd.DataFrame([
        ("u2", 1, "b", 0.8, "als"), ("u1", 1, "c", 0.9, "als"), ("u3", 1, "a", 0.7, "popularity"),
    ], columns=["user_id", "rank", "product_id", "score", "recommendation_source"])
    assert print_top10_recommendations(recs, "ALS", k=10, max_users=2) == 2
    printed = capsys.readouterr().out
    assert "u1" in printed and "u2" in printed and "u3" not in printed
    assert print_top10_recommendations(recs, "ALS", k=10) == 3


# --- packaging and submission ------------------------------------------------------------------
def test_package_contains_src_with_regular_packages(tmp_path):
    out = build_package.build(tmp_path / "src.zip")
    names = set(zipfile.ZipFile(out).namelist())
    for required in ("src/__init__.py", "src/common/__init__.py", "src/models/__init__.py",
                     "src/models/run_e5.py", "src/common/storage.py"):
        assert required in names
    assert not any("/notebooks/" in n or n.rsplit("/", 1)[-1].startswith("test_") for n in names)


def test_run_id_is_a_valid_batch_id():
    now = datetime(2026, 11, 28, 15, 30, 12, tzinfo=timezone.utc)
    assert submit.make_run_id("e5", "run-all", "validation", now=now) == "e5-run-all-validation-20261128-153012"
    assert submit.BATCH_ID.match(submit.make_run_id("smoke", now=now))


def test_profiles_fit_the_project_vcpu_quota():
    settings = __import__("json").loads((ROOT / "configs" / "gcp.json").read_text(encoding="utf-8"))
    for profile in settings["profiles"].values():
        assert submit.profile_vcpus(profile) <= settings["project_vcpu_quota"]
        assert submit.profile_properties(profile)["spark.dynamicAllocation.enabled"] == "false"


def test_upload_verification_compares_size_and_md5(tmp_path, monkeypatch):
    local = tmp_path / "split"
    (local / "audit").mkdir(parents=True)
    (local / "train.parquet").write_bytes(b"abc")
    (local / "audit" / "map.parquet").write_bytes(b"defg")
    monkeypatch.setattr(submit, "ROOT", tmp_path)
    settings = {"bucket": "b", "project": "p"}

    def fake_run(command, dry_run=False, capture=False, check=True):
        if "objects" in command:  # remote listing: one good object, one corrupted
            return __import__("json").dumps([
                {"name": "processed/x/train.parquet", "size": 3, "crc32c_hash": "AAA=",
                 "md5_hash": submit._md5_b64(local / "train.parquet")},
                {"name": "processed/x/audit/map.parquet", "size": 4, "crc32c_hash": "AAA=", "md5_hash": "wrong"},
            ])
        if "hash" in command:  # local CRC32C, as printed by `gcloud storage hash --skip-md5`
            return "---\ncrc32c_hash: AAA=\ndigest_format: base64\n"
        return 0

    monkeypatch.setattr(submit, "run", fake_run)
    with pytest.raises(SystemExit, match="verification failed"):
        submit.upload_verified("gcloud", settings, local, "processed/x")
    record = __import__("json").loads((tmp_path / "results/gcp/uploads/processed-x.json").read_text())
    assert [c["match"] for c in record["checks"]] == [False, True]  # sorted: audit/map, train


def test_committed_records_hide_project_identifiers():
    settings = {"project": "my-proj-1", "bucket": "my-proj-1-data"}
    text = ('{"input": "gs://my-proj-1-data/processed/e4", "sa": "spark-runner@my-proj-1.iam.gserviceaccount.com", '
            '"out": "gs://dataproc-staging-asia-southeast1-123456789012-abcd/x", "run_id": "smoke-20261128-161602"}')
    clean = submit.sanitize(text, settings)
    assert "my-proj-1" not in clean and "123456789012" not in clean
    assert "gs://<BUCKET>/processed/e4" in clean and "smoke-20261128-161602" in clean
    assert submit.unsanitize_uri("gs://<BUCKET>/processed/e4", settings) == "gs://my-proj-1-data/processed/e4"


def test_entry_e5_finds_output_argument():
    import entry_e5
    assert entry_e5._out_arg(["run-all", "--out", "gs://b/runs/r1/e5", "--phase", "validation"]) == "gs://b/runs/r1/e5"
    assert entry_e5._out_arg(["run-all"]) is None


def test_submit_command_is_versioned_and_labelled():
    settings = {"project": "p", "region": "asia-southeast1", "runtime_version": "2.2"}
    command = submit.submit_command(
        gcloud="gcloud", settings=settings, run_id="smoke-20261128-153012",
        main_uri="gs://b/code/smoke-20261128-153012/smoke_job.py",
        py_files=["gs://b/code/smoke-20261128-153012/src.zip"], files=[],
        properties={"spark.executor.instances": "2"},
        labels={"run_id": "smoke-20261128-153012", "code_sha": "abc123"},
        job_args=["--input", "gs://b/in"], wait=True,
    )
    assert "--batch=smoke-20261128-153012" in command and "--version=2.2" in command
    assert "--labels=run_id=smoke-20261128-153012,code_sha=abc123" in command
    assert command[-3:] == ["--", "--input", "gs://b/in"] and "--async" not in command
    with pytest.raises(ValueError):
        submit.submit_command(gcloud="gcloud", settings=settings, run_id="Bad_ID", main_uri="x",
                              py_files=[], files=[], properties={}, labels={}, job_args=[])
