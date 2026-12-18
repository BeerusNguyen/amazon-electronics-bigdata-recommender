"""Submit versioned Dataproc Serverless batches and record each run (T31, T32; reused by T33-T35).

Every run gets one run_id, used as the batch ID, a GCP label, and the output prefix
gs://<bucket>/runs/<run_id>/, so runs never overwrite each other. Code is uploaded to
gs://<bucket>/code/<run_id>/ and the git commit is recorded. When the batch ends, its state and
approximate usage (DCU-hours, shuffle GB-hours) are saved to results/gcp/runs/<run_id>.json, and
results/gcp/runs.csv is rebuilt from those files.

Reads GCP_PROJECT_ID and GCS_BUCKET from the environment or from .env, and shared settings from
configs/gcp.json. Run from the repository root:

  python deployment/gcp/submit.py smoke
  python deployment/gcp/submit.py e5 --e5-action run-all --phase validation --print-users 20
  python deployment/gcp/submit.py e5 --profile large --label exp=t34
  python deployment/gcp/submit.py record <run_id>      # refresh a run submitted with --async
  python deployment/gcp/submit.py smoke --dry-run      # print the commands only
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment" / "gcp"))
from build_package import build  # noqa: E402

RUNS_DIR = ROOT / "results" / "gcp" / "runs"
RUNS_TABLE = ROOT / "results" / "gcp" / "runs.csv"
BATCH_ID = re.compile(r"^[a-z][a-z0-9-]{2,61}[a-z0-9]$")
LABEL_VALUE = re.compile(r"^[a-z0-9_-]{0,63}$")
TABLE_COLUMNS = [
    "run_id", "job", "e5_action", "phase", "profile", "vcpus", "state", "submitted_utc",
    "create_time", "state_time", "wall_seconds", "pending_seconds", "running_seconds",
    "dcu_hours", "shuffle_gb_hours", "usage_reported",
    "runtime_version", "code_sha", "code_dirty", "input_uri", "input_version", "output_uri", "labels",
]


# --- configuration --------------------------------------------------------------------------
def load_env(path=ROOT / ".env"):
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items()
                   if k in ("GCP_PROJECT_ID", "GCS_BUCKET", "GCP_SERVICE_ACCOUNT")})
    return values


def load_settings():
    settings = json.loads((ROOT / "configs" / "gcp.json").read_text(encoding="utf-8"))
    env = load_env()
    settings["project"] = env.get("GCP_PROJECT_ID")
    settings["bucket"] = env.get("GCS_BUCKET")
    # dedicated least-privilege batch identity; its email contains the project ID, so it lives in .env
    settings["service_account"] = env.get("GCP_SERVICE_ACCOUNT") or settings.get("service_account")
    missing = [k for k in ("project", "bucket") if not settings[k]]
    if missing:
        raise SystemExit("Set GCP_PROJECT_ID and GCS_BUCKET in .env (see .env.example); missing: "
                         + ", ".join(missing))
    return settings


def profile_properties(profile):
    """Spark properties for a resource profile; dynamic allocation off so the size is exact."""
    return {
        "spark.driver.cores": str(profile["driver_cores"]),
        "spark.executor.cores": str(profile["executor_cores"]),
        "spark.executor.instances": str(profile["executor_instances"]),
        "spark.dynamicAllocation.enabled": "false",
    }


def profile_vcpus(profile):
    return profile["driver_cores"] + profile["executor_cores"] * profile["executor_instances"]


# --- command construction (pure, unit-tested) ------------------------------------------------
def make_run_id(job, *parts, now=None):
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    raw = "-".join([job, *[p for p in parts if p], stamp]).lower()
    run_id = re.sub(r"[^a-z0-9-]+", "-", raw).strip("-")[:63].rstrip("-")
    if not BATCH_ID.match(run_id):
        raise ValueError(f"Invalid run_id/batch ID: {run_id!r}")
    return run_id


def submit_command(*, gcloud, settings, run_id, main_uri, py_files, files, properties, labels,
                   job_args, wait=True):
    if not BATCH_ID.match(run_id):
        raise ValueError(f"Invalid batch ID: {run_id!r}")
    for key, value in labels.items():
        if not LABEL_VALUE.match(str(value)):
            raise ValueError(f"Invalid label value {key}={value!r}")
    command = [
        gcloud, "dataproc", "batches", "submit", "pyspark", main_uri,
        f"--project={settings['project']}",
        f"--region={settings['region']}",
        f"--batch={run_id}",
        f"--version={settings['runtime_version']}",
        f"--py-files={','.join(py_files)}",
        f"--properties={','.join(f'{k}={v}' for k, v in properties.items())}",
        f"--labels={','.join(f'{k}={v}' for k, v in labels.items())}",
    ]
    if files:
        command.append(f"--files={','.join(files)}")
    if settings.get("service_account"):
        command.append(f"--service-account={settings['service_account']}")
    if not wait:
        command.append("--async")
    return command + ["--", *job_args]


# --- helpers that call gcloud/git ------------------------------------------------------------
def find_gcloud():
    found = shutil.which("gcloud")
    if found:
        return found
    for candidate in (
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd",
        Path("C:/Program Files (x86)/Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"),
        Path("C:/Program Files/Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"),
    ):
        if candidate.is_file():
            return str(candidate)
    raise SystemExit("gcloud not found; install the Google Cloud CLI or add it to PATH")


def run(command, dry_run=False, capture=False, check=True):
    """Run from the repo root, so local files can be passed as short ASCII relative paths
    (the repository folder name contains Vietnamese characters)."""
    print("$ " + " ".join(command), flush=True)
    if dry_run:
        return ""
    result = subprocess.run(command, check=check, text=True, cwd=ROOT,
                            capture_output=capture, encoding="utf-8" if capture else None)
    return result.stdout if capture else result.returncode


def rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:  # outside the repository (e.g. a downloaded dataset): keep the full path
        return str(path)


def git_info():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"code_sha": git("rev-parse", "HEAD") or "unknown",
            "code_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def describe_manifest(manifest):
    """One-line input version from an E4 split manifest, a T33 sample manifest or the pilot manifest."""
    if "ratings_sha256" in manifest:  # E4 split_manifest.json
        return (f"ratings_sha256={manifest['ratings_sha256'][:16]};"
                f"user_bps={manifest.get('user_cohort_basis_points')};seed={manifest.get('seed')}")
    if "dataset_name" in manifest:  # T33 manifest.json
        return (f"t33={manifest['dataset_name']};pairs={manifest.get('actual_unique_pairs')};"
                f"unit={manifest.get('sampling_unit', 'pair')};seed={manifest.get('sampling_seed')};"
                f"rule={manifest.get('rating_deduplication_rule')};source={manifest.get('source_version')}")
    if "source_sha256" in manifest:  # pilot manifest.json
        return f"source={manifest['source']};source_sha256={manifest['source_sha256'][:16]};rows={manifest.get('rows')}"
    raise ValueError("unrecognised manifest")


def input_version(gcloud, data_uri, dry_run):
    """Describe the input from the manifest stored next to it (see describe_manifest)."""
    if dry_run:
        return "dry-run"
    if data_uri.endswith(".parquet"):
        data_uri = data_uri.rsplit("/", 1)[0]
    for name in ("split_manifest.json", "manifest.json"):
        try:
            return describe_manifest(json.loads(run([gcloud, "storage", "cat", f"{data_uri}/{name}"], capture=True)))
        except Exception:  # try the next manifest name; never fatal
            continue
    return "unknown (no manifest found)"


def sanitize(text, settings):
    """Replace project-identifying values before a record is written into the (possibly public)
    repository: bucket, project ID, and the Dataproc staging bucket (contains the project number).
    Batch and run IDs stay, which is all that is needed to look a run up in the project."""
    if settings.get("bucket"):
        text = text.replace(settings["bucket"], "<BUCKET>")
    if settings.get("project"):
        text = text.replace(settings["project"], "<PROJECT_ID>")
    return re.sub(r"dataproc-(staging|temp)-[a-z0-9-]+", r"dataproc-\1-<STAGING_BUCKET>", text)


def unsanitize_uri(uri, settings):
    return uri.replace("<BUCKET>", settings["bucket"])


def save_record(record, gcloud=None, bucket=None, dry_run=False, settings=None):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{record['run_id']}.json"
    text = json.dumps(record, indent=2) + "\n"
    path.write_text(sanitize(text, settings or {}), encoding="utf-8")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS_DIR.glob("*.json"))]
    with RUNS_TABLE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TABLE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "labels": ";".join(f"{k}={v}" for k, v in row.get("labels", {}).items())})
    if gcloud and bucket:
        run([gcloud, "storage", "cp", rel(path), f"gs://{bucket}/runs/{record['run_id']}/run_manifest.json"],
            dry_run=dry_run, check=False)


def _seconds_between(start, end):
    try:
        parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
        return round((parse(end) - parse(start)).total_seconds(), 1)
    except Exception:
        return None


def refresh_from_batch(record, gcloud, settings):
    """Copy final state and approximate usage from `gcloud dataproc batches describe`."""
    batch = json.loads(run([gcloud, "dataproc", "batches", "describe", record["run_id"],
                            f"--project={settings['project']}", f"--region={settings['region']}",
                            "--format=json"], capture=True))
    usage = batch.get("runtimeInfo", {}).get("approximateUsage")  # absent until Dataproc reports it
    running_since = next((s.get("stateStartTime") for s in batch.get("stateHistory", [])
                          if s.get("state") == "RUNNING"), None)
    record.update({
        "state": batch.get("state"),
        "state_message": batch.get("stateMessage"),
        "create_time": batch.get("createTime"),
        "state_time": batch.get("stateTime"),
        "wall_seconds": _seconds_between(batch.get("createTime", ""), batch.get("stateTime", "")),
        # startup (waiting for machines) vs application time, so T34 can separate them
        "pending_seconds": _seconds_between(batch.get("createTime", ""), running_since or ""),
        "running_seconds": _seconds_between(running_since or "", batch.get("stateTime", "")),
        "dcu_hours": (round(int(usage.get("milliDcuSeconds", 0)) / 1000 / 3600, 4) if usage else None),
        "shuffle_gb_hours": (round(float(usage.get("shuffleStorageGbSeconds", 0)) / 3600, 4)
                             if usage else None),
        "usage_reported": bool(usage),
        "driver_output_uri": batch.get("runtimeInfo", {}).get("outputUri"),
        "runtime_version": batch.get("runtimeConfig", {}).get("version", record.get("runtime_version")),
        "batch_uuid": batch.get("uuid"),
        # what Dataproc recorded for the batch, not just what configs/gcp.json asked for
        "batch_properties": batch.get("runtimeConfig", {}).get("properties"),
        "batch_service_account": batch.get("environmentConfig", {}).get("executionConfig", {})
                                      .get("serviceAccount"),
    })
    return record


# --- verified uploads (T30) ---------------------------------------------------------------------
def _md5_b64(path):
    import base64
    import hashlib
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


def upload_verified(gcloud, settings, local_dir, prefix, dry_run=False):
    """Mirror a local folder to gs://<bucket>/<prefix>/ and prove every file arrived intact.

    gcloud already checks integrity while copying; this also compares each object's size and MD5
    with the local file afterwards and writes the comparison to results/gcp/uploads/.
    """
    local_dir = Path(local_dir).resolve()
    destination = f"gs://{settings['bucket']}/{prefix.strip('/')}"
    files = sorted(p for p in local_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"No files under {local_dir}")
    run([gcloud, "storage", "rsync", "--recursive", rel(local_dir), destination], dry_run=dry_run)
    if dry_run:
        return None
    listing = json.loads(run([gcloud, "storage", "objects", "list", f"{destination}/**",
                              f"--project={settings['project']}", "--format=json"], capture=True))
    remote = {}
    for obj in listing:
        name = obj.get("name") or obj.get("url", "").split(f"{settings['bucket']}/", 1)[-1]
        remote[name] = obj
    checks = []
    for path in files:
        key = f"{prefix.strip('/')}/{path.relative_to(local_dir).as_posix()}"
        obj = remote.get(key, {})
        remote_md5 = obj.get("md5_hash") or obj.get("md5Hash")
        remote_crc = obj.get("crc32c_hash") or obj.get("crc32cHash")
        hashed = run([gcloud, "storage", "hash", rel(path), "--skip-md5"], capture=True)
        local_crc = next((line.split(":", 1)[1].strip() for line in hashed.splitlines()
                          if line.strip().startswith("crc32c_hash:")), None)
        checks.append({
            "object": f"gs://{settings['bucket']}/{key}",
            "local_bytes": path.stat().st_size,
            "remote_bytes": int(obj["size"]) if obj.get("size") is not None else None,
            "local_md5": _md5_b64(path),
            "remote_md5": remote_md5,
            "local_crc32c": local_crc,
            "remote_crc32c": remote_crc,
        })
        checks[-1]["match"] = (checks[-1]["local_bytes"] == checks[-1]["remote_bytes"]
                               and local_crc is not None and local_crc == remote_crc
                               and (remote_md5 is None or remote_md5 == checks[-1]["local_md5"]))
    summary = {
        "uploaded_utc": datetime.now(timezone.utc).isoformat(), "local_dir": rel(local_dir),
        "destination": destination, "files": len(checks),
        "all_match": all(c["match"] for c in checks), "checks": checks,
        "note": "match = same size and same CRC32C (computed locally vs stored by GCS), plus same MD5 when "
                "GCS has one (large files uploaded as parallel composites have no MD5)",
    }
    out = ROOT / "results" / "gcp" / "uploads" / (re.sub(r"[^a-z0-9-]+", "-", prefix.lower()).strip("-") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(sanitize(json.dumps(summary, indent=2) + "\n", settings), encoding="utf-8")
    print(f"{len(checks)} files, all match: {summary['all_match']}  ->  {rel(out)}")
    if not summary["all_match"]:
        raise SystemExit("Upload verification failed; see the record above")
    return summary


# --- main ------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="job", required=True)
    for name in ("smoke", "e5", "t33-build", "t33-validate"):
        job = sub.add_parser(name)
        job.add_argument("--profile", default="small", help="Resource profile from configs/gcp.json")
        job.add_argument("--run-id", help="Default: <job>-...-<UTC timestamp>")
        job.add_argument("--label", action="append", default=[], metavar="KEY=VALUE",
                         help="Extra GCP label, e.g. exp=t33 (repeatable)")
        job.add_argument("--async", dest="wait", action="store_false", help="Do not wait for the batch")
        job.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    smoke = sub.choices["smoke"]
    smoke.add_argument("--input", default="processed/pilot/tiny-v1/ratings.parquet",
                       help="Bucket-relative path or gs:// URI (default: the 1,000-row pilot sample)")
    e5 = sub.choices["e5"]
    e5.add_argument("--e5-action", default="run-all",
                    choices=("popularity", "train", "generate", "run-all", "tune", "test-final"))
    e5.add_argument("--phase", default="validation", choices=("validation", "test"))
    e5.add_argument("--data", default="processed/e4/local-v1", help="E4 split prefix (bucket-relative or gs://)")
    e5.add_argument("--tuned-from", metavar="RUN_ID",
                    help="test-final only: copy tuning/best_validation.json from this tune run")
    e5.add_argument("--config", type=Path, default=ROOT / "configs" / "e5.json",
                    help="E5 configuration JSON to upload with the batch")
    e5.add_argument("--print-users", type=int, default=20)
    e5.add_argument("--shuffle-partitions", type=int, default=24)
    build = sub.choices["t33-build"]
    build.add_argument("--source", default="processed/ratings_enriched/v1", help="ratings_enriched prefix")
    build.add_argument("--source-version", default="ratings_enriched-v1_20553480-pairs_verified-2026-11-28",
                       help="no spaces/commas: passed through gcloud.cmd on Windows")
    build.add_argument("--out", required=True, help="new parent prefix for t33_* samples, e.g. processed/benchmark/t33-v1")
    build.add_argument("--targets", type=int, nargs="*", default=[2_000_000, 5_000_000, 10_000_000])
    build.add_argument("--include-full", action="store_true")
    build.add_argument("--sampling-unit", choices=("user", "pair"), default="user")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--shuffle-partitions", type=int, default=200)
    validate = sub.choices["t33-validate"]
    validate.add_argument("--dataset", required=True, help="one sample prefix, e.g. processed/benchmark/t33-v1/t33_2m")
    validate.add_argument("--shuffle-partitions", type=int, default=200)
    record = sub.add_parser("record", help="Refresh state/usage of an existing run")
    record.add_argument("run_id")
    upload = sub.add_parser("upload", help="Upload a local folder to the bucket and verify checksums")
    upload.add_argument("local_dir")
    upload.add_argument("prefix", help="Bucket-relative destination, e.g. processed/e4/local-v1")
    upload.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # never crash on non-ASCII paths when output is piped
        stream.reconfigure(errors="replace")
    args = parse_args(argv)
    settings = load_settings()
    gcloud = find_gcloud()
    bucket = settings["bucket"]

    if args.job == "upload":
        upload_verified(gcloud, settings, args.local_dir, args.prefix, args.dry_run)
        return

    if args.job == "record":
        path = RUNS_DIR / f"{args.run_id}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if str(record.get("input_version", "")).startswith("unknown"):
            record["input_version"] = input_version(gcloud, unsanitize_uri(record["input_uri"], settings), False)
        save_record(refresh_from_batch(record, gcloud, settings), gcloud, bucket, settings=settings)
        print(json.dumps(record, indent=2))
        return

    to_uri = lambda p: p if p.startswith("gs://") else f"gs://{bucket}/{p.strip('/')}"  # noqa: E731
    profile = settings["profiles"][args.profile]
    if profile_vcpus(profile) > settings.get("project_vcpu_quota", 32):
        raise SystemExit(f"Profile {args.profile} needs {profile_vcpus(profile)} vCPU, above the project quota")

    info = git_info()
    explicit_version = None
    if args.job == "smoke":
        run_id = args.run_id or make_run_id("smoke")
        data_uri = to_uri(args.input)
        output_uri = f"gs://{bucket}/runs/{run_id}/smoke"
        main_file = ROOT / "deployment" / "gcp" / "smoke_job.py"
        extra_files = []
        job_args = ["--input", data_uri, "--out", output_uri, "--run-id", run_id]
        version_source = data_uri.rsplit("/", 1)[0]
    elif args.job == "t33-build":
        run_id = args.run_id or make_run_id("t33-build")
        data_uri, output_uri = to_uri(args.source), to_uri(args.out)
        main_file = ROOT / "deployment" / "gcp" / "entry_module.py"
        extra_files = []
        job_args = ["src.benchmark.t33.build_samples", "--source", data_uri, "--out", output_uri,
                    "--source-version", args.source_version, "--seed", str(args.seed),
                    "--sampling-unit", args.sampling_unit, "--code-commit", info["code_sha"],
                    "--shuffle-partitions", str(args.shuffle_partitions), "--targets", *map(str, args.targets)]
        if args.include_full:
            job_args.append("--include-full")
        version_source, explicit_version = data_uri, f"source_version={args.source_version}"
    elif args.job == "t33-validate":
        run_id = args.run_id or make_run_id("t33-validate", args.dataset.rstrip("/").rsplit("/", 1)[-1])
        data_uri = output_uri = to_uri(args.dataset)
        main_file = ROOT / "deployment" / "gcp" / "entry_module.py"
        extra_files = []
        job_args = ["src.benchmark.t33.validate_samples", "--dataset", data_uri,
                    "--shuffle-partitions", str(args.shuffle_partitions)]
        version_source = data_uri
    else:
        if args.e5_action == "test-final" and not args.tuned_from:
            raise SystemExit("test-final needs --tuned-from <run_id of a finished tune run>")
        run_id = args.run_id or make_run_id("e5", args.e5_action, args.phase)
        data_uri = to_uri(args.data)
        output_uri = f"gs://{bucket}/runs/{run_id}/e5"
        main_file = ROOT / "deployment" / "gcp" / "entry_e5.py"
        config_path = args.config.resolve()
        if not config_path.is_file() or config_path.suffix.lower() != ".json":
            raise SystemExit("--config must point to an existing E5 JSON file")
        extra_files = [config_path]
        job_args = [args.e5_action, "--phase", args.phase, "--data-dir", data_uri, "--out", output_uri,
                    "--config", config_path.name, "--run-id", run_id,
                    "--shuffle-partitions", str(args.shuffle_partitions),
                    "--print-users", str(args.print_users)]
        version_source = data_uri

    if info["code_dirty"]:
        print("WARNING: uncommitted changes; the recorded code_sha does not fully describe this code.")
    labels = {"run_id": run_id, "job": args.job, "profile": args.profile, "code_sha": info["code_sha"][:12]}
    if args.job == "e5":
        labels["e5_action"] = args.e5_action
    for item in args.label:
        key, _, value = item.partition("=")
        labels[key.strip().lower()] = value.strip().lower()

    code_uri = f"gs://{bucket}/code/{run_id}"
    package = build()
    for local in [package, main_file, *extra_files]:
        run([gcloud, "storage", "cp", rel(local), f"{code_uri}/{local.name}"], dry_run=args.dry_run)

    tuned_from = getattr(args, "tuned_from", None)
    if tuned_from:  # each run keeps its own folder; bring in only the selected validation config
        run([gcloud, "storage", "cp", f"gs://{bucket}/runs/{tuned_from}/e5/tuning/best_validation.json",
             f"{output_uri}/tuning/best_validation.json"], dry_run=args.dry_run)

    properties = profile_properties(profile)
    record = {
        "tuned_from": tuned_from,
        "run_id": run_id, "job": args.job, "profile": args.profile, "vcpus": profile_vcpus(profile),
        "e5_action": getattr(args, "e5_action", None), "phase": getattr(args, "phase", None),
        "project": settings["project"], "region": settings["region"],
        "runtime_version": settings["runtime_version"], "properties": properties, "labels": labels,
        **info, "code_uri": code_uri, "input_uri": data_uri,
        "input_version": explicit_version or input_version(gcloud, version_source, args.dry_run),
        "output_uri": output_uri, "job_args": job_args,
        "submitted_utc": datetime.now(timezone.utc).isoformat(), "state": "SUBMITTED",
    }
    if not args.dry_run:
        save_record(record, gcloud, bucket, settings=settings)

    command = submit_command(
        gcloud=gcloud, settings=settings, run_id=run_id, main_uri=f"{code_uri}/{main_file.name}",
        py_files=[f"{code_uri}/{package.name}"], files=[f"{code_uri}/{f.name}" for f in extra_files],
        properties=properties, labels=labels, job_args=job_args, wait=args.wait,
    )
    returncode = run(command, dry_run=args.dry_run, check=False)
    if args.dry_run:
        return
    if args.wait:
        refresh_from_batch(record, gcloud, settings)
    save_record(record, gcloud, bucket, settings=settings)
    print(f"\nrun_id={run_id} state={record.get('state')} dcu_hours={record.get('dcu_hours')} "
          f"output={output_uri}\nrecord: {RUNS_DIR / (run_id + '.json')}")
    if returncode:
        raise SystemExit(returncode)


if __name__ == "__main__":
    main()
