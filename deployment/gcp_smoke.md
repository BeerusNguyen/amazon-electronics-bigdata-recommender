# T31: first managed Spark batch (smoke test)

**Result: PASS.** One Dataproc Serverless batch read Parquet from Cloud Storage, imported the project code, ran tasks on two executor hosts, and wrote results back to Cloud Storage, which it then read back.

## The batch

| Field | Value |
| --- | --- |
| Batch ID / run ID | `smoke-20261128-161602` |
| Batch UUID | `00921053-defa-4acf-92ca-dfab6ecfcc60` |
| Final state | **SUCCEEDED** |
| Region | `asia-southeast1` |
| Runtime | Dataproc Serverless **2.2.91**: Spark **3.5.3**, Python **3.12.3**, Linux (Debian 12) |
| Identity | `spark-runner` service account (Dataproc Worker + bucket access only) |
| Code | commit `2b04b041a889`, uploaded to `gs://<BUCKET>/code/smoke-20261128-161602/` (`src.zip`, `smoke_job.py`); no uncommitted changes |
| Input | `gs://<BUCKET>/processed/pilot/tiny-v1/ratings.parquet`, 1,000 rows from the E4 train split (source SHA-256 `3a2ec640d080d17e…`) |
| Output | `gs://<BUCKET>/runs/smoke-20261128-161602/` |
| Created → finished (UTC) | 2026-11-28 16:16:23 → 16:18:12 |
| Wall time | **108.9 s** = 71.3 s waiting for machines (PENDING) + 37.6 s running |
| Labels | `run_id`, `job=smoke`, `profile=small`, `code_sha=2b04b041a889` |

Full record: [`results/gcp/runs/smoke-20261128-161602.json`](../results/gcp/runs/smoke-20261128-161602.json).

## What was checked

| Check | Evidence from the job's `SMOKE_SUMMARY` | Result |
| --- | --- | --- |
| Reads Parquet from GCS | 1,000 rows, 921 distinct users, 965 distinct products; ratings 1★ 117, 2★ 45, 3★ 69, 4★ 165, 5★ 604 | ✅ |
| Project code imports on the cluster | `src.common.*` and `src.models.run_e5` imported from `src.zip` | ✅ |
| Runs on executors, not only the driver | 2 executors registered; a 32-task job reported hosts `…-w-0` and `…-w-1`, separate from driver `…-m` | ✅ |
| Spark master is the cluster | `spark://…-m:7077`, not `local[*]` (confirms the `get_spark()` fix) | ✅ |
| Writes Parquet to GCS and reads it back | `runs/…/smoke/rating_counts` written by Spark; read back 5 rows (one per rating value) | ✅ |
| Writes small files to GCS | `runs/…/smoke/smoke_summary.json` written through the Hadoop filesystem (`RemotePath`) | ✅ |

## Resources the batch actually received

| Setting | Requested (`small` profile) | Applied (from the job and Dataproc) |
| --- | --- | --- |
| Driver | 4 cores | 4 cores, 9,600 MB |
| Executors | 2 × 4 cores | 2 × 4 cores, 9,600 MB + 3,840 MB overhead each |
| Dynamic allocation | off | off |
| Default parallelism | n/a | 8 |
| Total vCPU | 12 | 12 (within the 32-vCPU project quota) |

Python packages on the runtime: pandas 2.2.3, numpy 1.26.4, pyarrow 15.0.2.

## Usage and cost

Dataproc reports usage a few minutes after a batch ends; right after the run the record showed `usage_reported: false`, and `submit.py record` filled it in later:

| Measure (Dataproc `approximateUsage`) | Value |
| --- | ---: |
| Compute | **0.1975 DCU-hours** |
| Shuffle storage | 20.0 GB-hours |

These are usage figures, not money. The billed cost for T35 comes from the billing export, filtered by the `run_id` label, and is reported separately from any estimate.

## Problems found and fixed during T31

| Problem | Fix |
| --- | --- |
| The run record wrote `dcu_hours = 0.0` when Dataproc had not reported usage | Now `null` with `usage_reported: false`; `submit.py record <run_id>` refreshes it later |
| `input_version` was unknown for the pilot input (it has `manifest.json`, not E4's `split_manifest.json`) | `submit.py` reads either manifest |
| Startup time was mixed into runtime | Records now split `pending_seconds` (machines) and `running_seconds` (application) |
| Records contained the bucket name, project ID and project number | Copies written to the repository use `<BUCKET>`, `<PROJECT_ID>`, `<STAGING_BUCKET>` |

## Reproduce

```powershell
python deployment/gcp/make_pilot_sample.py
python deployment/gcp/submit.py upload dist/gcp/pilot/tiny-v1 processed/pilot/tiny-v1
python deployment/gcp/submit.py smoke
```
