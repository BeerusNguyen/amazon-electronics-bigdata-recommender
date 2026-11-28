# Running the pipeline on GCP (T30–T32)

All batches run on **Dataproc Serverless for Spark** (runtime 2.2, Spark 3.5) in `asia-southeast1`, submitted from your machine with [`deployment/gcp/submit.py`](gcp/submit.py). Setup and access: [docs/gcp_setup.md](../docs/gcp_setup.md). Bucket layout and upload order: [docs/gcs_layout.md](../docs/gcs_layout.md).

## What T32 covers

| Stage | Where | Notes |
| --- | --- | --- |
| E4 split (input) | Prepared locally, uploaded to `processed/e4/local-v1/` | The first cloud run uses the exact split behind the local reference results |
| E5: Popularity, ALS training, Top-10, Recall@10 / NDCG@10 / coverage | **Cloud** (`submit.py e5`) | `run-all` computes the T32 metrics itself and saves Top-10 lists and metrics to GCS |
| E6: bootstrap intervals, significance tests, figures | Local, on E5 outputs downloaded from GCS | Statistical analysis with pandas; it adds no Spark work, so it is not ported to the cloud |
| ETL from raw data | Cloud, with T33 | The original CSV is not uploaded yet; building the 2M/5M/10M samples on Dataproc is the cloud ETL step |

Report wording: "E5 model training, Top-10 generation and evaluation run on Dataproc Serverless; E6 statistical analysis runs locally on the cloud outputs." Do not describe it as a full ETL → E6 cloud pipeline until the T33 cloud ETL exists.

## Before the first run

1. Google Cloud CLI installed, `gcloud init` done with your own account.
2. `.env` in the repository root with `GCP_PROJECT_ID`, `GCS_BUCKET` (and `GCP_SERVICE_ACCOUNT` once the `spark-runner` account exists).
3. Commit your changes first: each run records the git commit (`code_sha`) and warns if the code is uncommitted.

## Commands

Run from the repository root:

```powershell
# T30: upload with checksum verification (tiny pilot first, then the E4 split)
python deployment/gcp/make_pilot_sample.py
python deployment/gcp/submit.py upload dist/gcp/pilot/tiny-v1 processed/pilot/tiny-v1
python deployment/gcp/submit.py upload data/processed/e4 processed/e4/local-v1

# T31: smoke test on the tiny pilot (GCS read, code import, executors, GCS write + read-back)
python deployment/gcp/submit.py smoke

# T32: E5 on the E4 split (Popularity + ALS train + Top-10 + metrics, validation phase)
python deployment/gcp/submit.py e5 --e5-action run-all --phase validation

# Tuning on validation, then the final test run with the selected settings
python deployment/gcp/submit.py e5 --e5-action tune --phase validation
python deployment/gcp/submit.py e5 --e5-action test-final --phase test --tuned-from <tune run_id>

# Second resource configuration for T34
python deployment/gcp/submit.py e5 --profile large --label exp=t34

# Show the commands without running anything; refresh a run submitted with --async
python deployment/gcp/submit.py e5 --dry-run
python deployment/gcp/submit.py record <run_id>
```

| Option | Meaning |
| --- | --- |
| `--profile small/large` | Resource size from `configs/gcp.json` (12 or 28 vCPU; dynamic allocation off) |
| `--data processed/e4/local-v1` | E4 split to use (bucket-relative or `gs://`) |
| `--print-users 20` | Print Top-10 lists for 20 users (about 200 lines per model). Without a limit E5 prints every user, millions of lines, which distorts runtime. |
| `--label exp=t33` | Extra label, used to find a run's cost in the billing export |
| `--tuned-from <run_id>` | For `test-final`: copy `tuning/best_validation.json` from that tune run into the new run's folder |
| `--async` | Return immediately; use `record` later |

Run `train` and `generate` together through `run-all`: each run has its own folder, so a separate `generate` run would not find the model trained by an earlier `train` run.

## What each run leaves behind

- `gs://<BUCKET>/code/<run_id>/`: the zip of `src/`, the entry script and the config actually used.
- `gs://<BUCKET>/runs/<run_id>/`: all outputs, `run_manifest.json`, and for E5 runs `spark_resources.json` (executor count, hosts, cores and memory the batch **actually** received).
- `results/gcp/runs/<run_id>.json` and `results/gcp/runs.csv` (committed): run ID = batch ID, git commit, input version (from the E4 `split_manifest.json`), requested and Dataproc-recorded Spark properties, service account, final state, wall time, **DCU-hours** and shuffle GB-hours.
- `results/gcp/uploads/<prefix>.json`: per-file size and MD5 comparison for each upload.
- GCP labels `run_id`, `job`, `profile`, `code_sha` on the batch; they also appear in the billing export.

Dry runs and unit tests prove only that commands are built correctly. T31 and T32 are complete only with a real batch ID, a `SUCCEEDED` state and the saved outputs.

## Checking the cloud results

Local reference, validation phase (E6 `results/e6/model_comparison.csv`; Popularity re-confirmed on 2026-11-28 with PySpark 3.5.3 + JDK 17):

| Method | Local Recall@10 | Local NDCG@10 |
| --- | ---: | ---: |
| Popularity | 0.005992012763 | 0.002352743015 |
| ALS + Popularity | 0.003747 | 0.001465 |

Popularity must match exactly. ALS may differ slightly, because Spark's ALS results depend on partitioning; any difference is reported, not hidden.

## Local testing notes (Windows)

- Use **Python 3.10, JDK 17, PySpark 3.5.3** (`requirements.txt`). Spark 3.5 does not support JDK 21+.
- If Spark fails with `Invalid Spark URL: spark://HeartbeatReceiver@...`, the computer's hostname contains characters Spark rejects: set `SPARK_LOCAL_HOSTNAME=localhost` (and `SPARK_LOCAL_IP=127.0.0.1`).
- Saving an ALS model locally on Windows needs Hadoop `winutils` (`HADOOP_HOME and hadoop.home.dir are unset`). Run the full E5 pipeline in WSL2, or on GCP, which is Linux.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `Subnetwork 'default' does not support Private Google Access` | Turn it on: `gcloud compute networks subnets update default --region=asia-southeast1 --enable-private-ip-google-access` |
| `Insufficient 'CPUS_ALL_REGIONS' quota` | Another batch is running, or the profile is above 32 vCPU. Wait, or use `--profile small`. |
| `ModuleNotFoundError: src` | The batch did not get `src.zip`; run through `submit.py`, not by hand. |
| Upload verification failed | Re-run the same `upload` command; `rsync` re-copies only differing files. |
