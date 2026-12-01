# T32: first E5 run on Dataproc Serverless (validation phase)

**Result: SUCCEEDED, and the cloud pipeline reproduces the local results.** Popularity and coverage match exactly; ALS-based ranking differs slightly, as expected for Spark ALS on a different cluster layout.

Scope (see [run_gcp.md](run_gcp.md)): E5 model training, Top-10 generation and evaluation ran in the cloud on the exact E4 split behind the local results. E6 statistical analysis stays local. Cloud ETL comes with T33.

## The batch

| Field | Value |
| --- | --- |
| Batch ID / run ID | `e5-run-all-validation-20261128-162243` |
| Final state | **SUCCEEDED** |
| Runtime / identity | Dataproc Serverless 2.2.91 (Spark 3.5.3, Python 3.12.3), `spark-runner` service account |
| Code | commit `d5845d0844ec`, no uncommitted changes; `src.zip`, `entry_e5.py`, `e5.json` in `gs://<BUCKET>/code/<run_id>/` |
| Input | `gs://<BUCKET>/processed/e4/local-v1/`, input version `ratings_sha256=1ce756643c0abed1; user_bps=500; seed=42` (verified byte-identical to the local split, see `results/gcp/uploads/processed-e4-local-v1.json`) |
| Action | `run-all --phase validation`: Popularity → ALS train + save → reload → Top-10 + fallback → metrics |
| ALS settings | `configs/e5.json`: rank 16, maxIter 5, regParam 0.1, seed 42, explicit feedback |
| Resources received | driver 4 cores / 9,600 MB; **2 executors** × 4 cores / 9,600 MB + 3,840 MB overhead; dynamic allocation off; 24 shuffle partitions (from `spark_resources.json`) |
| Wall time | **476.3 s** = 65.6 s waiting for machines + 410.7 s running |
| Labels | `run_id`, `job=e5`, `profile=small`, `e5_action=run-all`, `exp=t32`, `code_sha` |

Full record: [`results/gcp/runs/e5-run-all-validation-20261128-162243.json`](../results/gcp/runs/e5-run-all-validation-20261128-162243.json).

## Outputs in Cloud Storage

Under `gs://<BUCKET>/runs/e5-run-all-validation-20261128-162243/e5/`:

| Path | Content |
| --- | --- |
| `run-summary-validation.json` | Metrics for all three methods, cohort metrics, stage runtimes |
| `metrics/` | Per-method metrics and cohort metrics (6 JSON files) |
| `recommendations/` | Top-10 lists: `popularity-validation`, `als-only-validation`, `als-validation` (ALS + Popularity fallback), Parquet |
| `models/als-validation/` + `.json` | Saved ALS model and its config sidecar (trained, saved, then reloaded for generation) |
| `popularity/validation/` | Popularity ranking |
| `spark_resources.json` | Resources the batch actually received |

## Cloud vs local (validation, 73,221 users, 55,265 with a relevant item)

Local reference: E6 `results/e6/model_comparison.csv` (`feature/e6-evaluation`), same E4 split and config. Full table: [`results/gcp/e5_cloud_vs_local_validation.csv`](../results/gcp/e5_cloud_vs_local_validation.csv).

| Method | Metric | Local | Cloud | Difference |
| --- | --- | ---: | ---: | ---: |
| Popularity | Recall@10 | 0.005992012763 | 0.005992012763 | **0** |
| Popularity | NDCG@10 | 0.002352743015 | 0.002352743015 | **0** |
| ALS + Popularity | Recall@10 | 0.003746742818 | 0.003747195183 | +0.012% |
| ALS + Popularity | NDCG@10 | 0.001465333662 | 0.001452992729 | −0.842% |
| ALS only | Recall@10 | 0.0000447842 | 0.0000452366 | +1.0% |
| ALS only | NDCG@10 | 0.0000339644 | 0.0000216235 | −36% (tiny absolute values) |
| All methods | User coverage (≥1 and =10) | identical | identical | 0 (ALS alone: 38.63%) |

**Why ALS differs and Popularity does not.** Popularity is a deterministic count, so the same data gives the same numbers anywhere. Spark ALS uses a fixed seed, but its alternating least-squares updates add partial results in an order that depends on how work is spread over cores and machines (2 local cores vs 2 × 4-core executors). The learned factors therefore differ slightly, and a few items swap positions in some users' lists. ALS alone has a hit for only about 5 of 55,265 users (local E6 hit rate 0.0000905), so moving one hit by a rank or two changes its NDCG by tens of percent while Recall and coverage barely change. For ALS + Popularity the effect is below 1%. The conclusion from E5/E6 is unchanged: on this split, Popularity beats ALS.

## Runtime

| Stage (in-application) | Cloud (12 vCPU, GCS) | Local reference (2 cores, laptop disk) |
| --- | ---: | ---: |
| Popularity (fit, Top-10, metrics, save) | 130.6 s | 75.1 s |
| ALS training + save | 84.9 s | 23.2 s |
| ALS generation + evaluation | 172.9 s (candidates 97.7, metrics 29.6, writing 10.2, fallback 9.0, filtering 6.3, assembly 4.2) | 107.8 s* |
| **Total in application** | **388.9 s** | ≈ 206 s |
| Machine startup (PENDING) | 65.6 s | none |

\* Local generation time = ALS end-to-end 131.0 s − training 23.2 s, from E6 `runtime.csv`.

At this size (≈ 1M pairs) the 12-vCPU cloud batch is **about 1.9× slower** than the 2-core laptop run, plus about a minute of machine startup. Likely reasons, to be tested in T33/T34 rather than assumed: every read, write, model save and reload goes to Cloud Storage over the network instead of a local disk; the data is small enough that distributing it adds more coordination cost than it saves; and shuffles cross machines instead of staying in one process. This is the baseline that the T33 size benchmark and T34 resource comparison will build on.

## Usage and cost

| Measure (Dataproc `approximateUsage`, reported a few minutes after the batch ended) | Value |
| --- | ---: |
| Compute | **1.3496 DCU-hours** (about 6.8× the smoke test, for about 4.4× the wall time) |
| Shuffle storage | 136.67 GB-hours |

These are usage figures, not money. The billed cost will be taken from the billing export by the `run_id` label in T35 and reported separately from DCU-based estimates.

## Reproduce

```powershell
python deployment/gcp/submit.py upload data/processed/e4 processed/e4/local-v1
python deployment/gcp/submit.py e5 --e5-action run-all --phase validation --label exp=t32
```
