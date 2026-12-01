# E7 / E8 progress log

**Date:** 2026-11-28, last updated 2026-12-01 (E7 and E8 finished) · **Branch:** `feature/e7-gcp`, merged into `main` on 2026-12-01 (`fe25111`) · **Scope:** E7 GCP Deployment (T29–T32), E8 Benchmark & Cost (T33–T36)

Project ID, bucket and billing details are kept out of Git, as with the other docs: they are in the owner's local `.env`, and the project ID is written `<PROJECT_ID>` below.

## Status at a glance

**Update 2026-11-28 evening:** the first two Dataproc batches ran and succeeded (smoke test, then E5 on the E4 split). Evidence: [deployment/gcp_smoke.md](../deployment/gcp_smoke.md), [deployment/gcp_e5_run.md](../deployment/gcp_e5_run.md), `results/gcp/`.

| Ticket | Status | What is left |
| --- | --- | --- |
| T29 Shared GCP project, IAM, budget | **Done** (verified) | Confirm the billing export's first table arrives; add teammates (optional). `spark-runner` service account created and used by every batch; the empty older project is unlinked, so the budget covers all spending. |
| T30 GCS data zones + pilot upload | **Done** | Bucket created (private, `asia-southeast1`); tiny pilot (2 files) and E4 split (11 files) uploaded and verified file by file (size + MD5) |
| T31 First managed Spark batch | **Done** | `smoke-20261128-161602` SUCCEEDED: GCS read, code import, 2 executor hosts, GCS write + read-back |
| T32 Cloud model pipeline | **Done for the agreed scope** | `e5-run-all-validation-20261128-162243` SUCCEEDED; Popularity and coverage match local exactly, ALS within expected variation. Optional: run E6 locally on the cloud outputs; `tune` / `test-final` in the cloud |
| T33 Benchmark increasing sizes | **Done** | Samples 2M / 5M / 10M / full (20.6M) built and validated on Dataproc; E5 run on each (small profile). [`results/e8/scalability.csv`](../results/e8/scalability.csv) |
| T34 Two resource configurations | **Done** | 5M sample, 2 runs each on `small` (12 vCPU) and `large` (28 vCPU), sequential. [`results/e8/resource_benchmark.csv`](../results/e8/resource_benchmark.csv) |
| T35 Billed cost + job evidence | **Done** | Method in [billing_method.md](billing_method.md); billed cost per batch from the billing export for all 14 batches, plus Dataproc DCU usage. [`results/e8/cost_report.csv`](../results/e8/cost_report.csv) |
| T36 Performance–cost analysis | **Done** | [benchmark_findings.md](benchmark_findings.md): 5 findings from measured values |

---

## 1. Planning

- Turned the ticket plan into an E7/E8 checklist with dependencies. E7 T29–T31 could start at once. T32 needed the E5 models, which turned out to exist on `feature/e5-cli-top10` (not yet merged into `main`). All of E8 waits on T32.
- **Where to work:** code, job submission and analysis from VS Code with the Google Cloud CLI (`gcloud`), so every run is scripted and versioned. The Cloud Console is used only for one-time setup (billing, budget, IAM) and for viewing logs and costs.

## 2. GCP setup (T29)

Done in this order:

1. Installed the Google Cloud CLI on the owner's laptop and ran `gcloud init`.
2. **Created a dedicated project** `<PROJECT_ID>` under the university Google organization.
3. **Linked billing.** Free Trial, **₫7,754,701 credit (≈ US$300), 90 days left on 2026-11-28, so it ends around 2027-02-26.** All cloud runs must finish by then.
4. **Enabled APIs:** Compute Engine, Dataproc, Cloud Storage, BigQuery.
5. **Default region** `asia-southeast1` (Singapore) for Dataproc and Compute.
6. **Private Google Access** on the `default` subnet in `asia-southeast1` (Dataproc Serverless needs it).
7. **Quotas:** 32 vCPU across all regions (the binding limit), 100 in the region, 4,096 GB disk. Every batch must fit in 32 vCPU; benchmark jobs must not overlap.
8. **Budget `amz-elec-recsys-budget`:** alerts only, monthly ₫2,500,000, emails at 50/90/100% of actual spend, this project only. "Other savings" credits unticked so the trial credit does not hide spending. A budget alert is a notification, not a cap.
9. **Billing export:** detailed usage cost export **Enabled** into BigQuery dataset `<PROJECT_ID>:billing_export` (US), confirmed in the Billing Console. No table yet at the last check; the first data takes hours to a day.

**Read-only re-check after the review** (all via `gcloud`): active project correct; billing linked; one older project shares the billing account; four APIs enabled; Private Google Access `True`; quotas 32 / 100 / 4,096 with nothing in use; IAM = owner + Google service agents, and the Compute Engine default service account has Editor. Details: [gcp_setup.md](gcp_setup.md).

**Access decisions:** only members who submit jobs or read logs get GCP roles; others can get Viewer. No passwords or key files are shared. Batches should run as a dedicated `spark-runner` account (Dataproc Worker + bucket access only) instead of the broad default account; this is prepared and waiting for approval.

## 3. Data decisions

| Question | Answer |
| --- | --- |
| What does the model train on? | The **E4 split** (`data/processed/e4/`: 1,031,437 pairs = 5% of users). E5 reads only these files. |
| Can E3's cleaned Parquet replace it? | No. E3 keeps the *latest* rating per pair, E4 the *earliest*. They are not interchangeable and E4 data is never silently replaced. |
| What goes to the cloud first? | A 1,000-row pilot sample, then the exact E4 split, so the cloud run can be checked against local results. |
| `ratings_enriched` (E3 + metadata, 2 GB)? | Uploaded only when needed: product titles for the demo (T37), or as the stated source of T33 samples if the original CSV stays unavailable. |
| When is the original `Electronics.csv` needed? | For T33 samples. It is not on the owner's laptop. |

**Check of `ratings_enriched`:** 20,553,480 rows in 11 files (complete); 0 duplicate pairs; 9,838,676 users and 756,489 products (identical to the E2 profile); no empty IDs; ratings 1–5; dates 1997-12-04 to 2018-10-05; 99.95% of rows have metadata. It differs from E4's rule on at most **14,611 pairs (0.07%)**: the E2 profile counts 440,873 rows that repeat a user–item pair, of which 426,262 are exact copies, so only 14,611 extra distinct ratings exist that could make the two rules choose differently.

**Rating policy across epics (decided 2026-12-01: keep both, no reruns).**

| Data | Policy | How |
| --- | --- | --- |
| E3 `ratings_enriched` | Latest | Cleans the original data, keeps each user's most recent rating |
| E4 split | Earliest | Reads the original CSV itself (not E3's output); drops pairs with conflicting scores at the first timestamp (68 in the main split) |
| E5, E6, E7 T32 | Earliest | Inherited: they read the E4 split; E7 uploaded the same files (checksums match) |
| E8 (T33 samples and runs) | Latest | Inherited from `ratings_enriched`; recorded in every sample manifest |

Why not unify: E8 measures time and cost, which depend on data volume; the rules differ on at most 0.07% of pairs, below the 6.3% run-to-run variation measured in T34. E8 also samples different users and sizes by design, so its Recall/NDCG would not be comparable with E5/E6 even under one rule. E4's rule cannot be re-applied to `ratings_enriched` (earlier ratings are gone); making E8 earliest would need the original CSV and a full E8 rerun (≈ ₫110k). The report states the difference as a limitation and does not compare E8 quality metrics with E5/E6.

## 4. Problems found and their status

| Problem | Effect | Status |
| --- | --- | --- |
| `get_spark()` only accepted `local[...]` | Cloud jobs would crash or run on one machine | **Fixed** |
| Folders passed through `pathlib.Path` in E5 | `gs://bucket/x` became `gs:/bucket/x` | **Fixed** (E4 left for T33) |
| E5 printed every user's Top-10 | Millions of log lines, inflated runtime | **Fixed** (`--print-users`; cloud default 20 users) |
| `configs/e5.json` missing on the E5 branch | E5 cannot start | **Copied** from `feature/e6-evaluation` |
| PySpark 4.0.5 in `requirements.txt` vs Spark 3.5 for E2/E4 and Dataproc runtime 2.2 | Version mismatch | **Aligned on the branch to PySpark 3.5.3 + JDK 17** (team to confirm in review) |
| E4 `prepare` collects the split to the driver (`toPandas()`) | Fails at 5–10M pairs | Open (T33) |
| Local Windows: hostname rejected by Spark | Spark fails to start | Workaround documented (`SPARK_LOCAL_HOSTNAME=localhost`) |
| Local Windows: ALS model save needs Hadoop `winutils` | Full E5 run cannot finish on Windows | Documented; run full E5 on GCP (Linux) or WSL2 |

## 5. Code changes on `feature/e7-gcp`

The branch starts from `feature/e5-cli-top10` (commit `efa3147`).

| File | Change |
| --- | --- |
| [`src/common/spark_utils.py`](../src/common/spark_utils.py) | Uses the cluster when started by `spark-submit`/Dataproc; `gs://` writes always use Spark. |
| [`src/common/storage.py`](../src/common/storage.py) | **New.** `as_path()`: local `pathlib.Path` or `RemotePath` for `gs://`, reading/writing small files through Spark's Hadoop filesystem. |
| [`src/models/run_e5.py`](../src/models/run_e5.py), [`als.py`](../src/models/als.py) | `gs://` paths work; `--print-users N`. Local behaviour unchanged. |
| [`configs/e5.json`](../configs/e5.json), [`configs/gcp.json`](../configs/gcp.json) | E5 config (copied); region, runtime 2.2, profiles `small`/`large`. |
| [`deployment/gcp/submit.py`](../deployment/gcp/submit.py) | **New.** `smoke`, `e5`, `record`, `upload` (checksum-verified), `--dry-run`, `--tuned-from`. Records git commit, input version, requested and Dataproc-recorded properties, service account, state, DCU usage. |
| [`deployment/gcp/smoke_job.py`](../deployment/gcp/smoke_job.py) | **New.** GCS read, code import, executor hosts and registered executor count, memory settings, GCS write + read-back. |
| [`deployment/gcp/entry_e5.py`](../deployment/gcp/entry_e5.py) | **New.** E5 entry point; writes `spark_resources.json` with the resources actually received. |
| [`deployment/gcp/make_pilot_sample.py`](../deployment/gcp/make_pilot_sample.py), [`build_package.py`](../deployment/gcp/build_package.py) | **New.** 1,000-row pilot sample with manifest; zip of `src/` for batches. |
| [`requirements.txt`](../requirements.txt), [`README.md`](../README.md) | PySpark 3.5.3, JDK 17. |
| [`docs/gcp_setup.md`](gcp_setup.md), [`docs/gcs_layout.md`](gcs_layout.md), [`deployment/run_gcp.md`](../deployment/run_gcp.md) | T29 record with verification, T30 layout and upload order, how to run jobs, T32 scope, local testing notes. |
| [`tests/test_gcp_deploy.py`](../tests/test_gcp_deploy.py) | **New.** 14 tests. |
| `.gitignore` | Ignore `dist/`; allow `results/gcp/` run and upload records. |

## 6. Verification so far

- **All 25 tests pass with Python 3.10, PySpark 3.5.3 and JDK 17**, including the Spark test that was skipped earlier under Java 23, the E4 audit tests and the Spark smoke test.
- **Local E5 run after the version change:** the Popularity stage reproduced the reference **exactly** (Recall@10 0.005992012763, NDCG@10 0.002352743015, 73,221 users) and `--print-users` limited the printout. The ALS stage stopped at model saving because Windows lacks Hadoop `winutils`; ALS is verified on GCP instead.
- **Dry runs** of `smoke`, `e5`, `test-final` and `upload` produce the expected commands.

**On Google Cloud (2026-11-28):**

| Run | Result | Key evidence |
| --- | --- | --- |
| Upload tiny pilot | 2/2 files match | `results/gcp/uploads/processed-pilot-tiny-v1.json` |
| `smoke-20261128-161602` | SUCCEEDED, 108.9 s (71.3 startup + 37.6 running) | 1,000 rows read; 2 executors on 2 hosts; master `spark://…`, not local; write + read-back OK; ran as `spark-runner` |
| Upload E4 split | 11/11 files match | `results/gcp/uploads/processed-e4-local-v1.json` |
| `e5-run-all-validation-20261128-162243` | SUCCEEDED, 476.3 s (65.6 startup + 410.7 running) | Popularity Recall@10 0.005992012763 / NDCG@10 0.002352743015, **identical to local**; ALS + Popularity Recall +0.012%, NDCG −0.84%; coverage identical |

Findings for E8: at about 1M pairs the 12-vCPU cloud batch took 388.9 s in-application vs about 206 s on a 2-core laptop (≈1.9× slower) plus about 1 minute of machine startup. Likely causes (GCS I/O, coordination overhead on small data, network shuffles) are to be measured in T33/T34, not assumed. Dataproc-reported usage: smoke 0.1975 DCU-hours (20.0 shuffle GB-hours), E5 1.3496 DCU-hours (136.67 shuffle GB-hours). Billed cost for T35 comes from the billing export.

## 7. Response to the action-plan review

| Review point | What was done |
| --- | --- |
| Verify project, billing, quota, APIs, network, IAM | Re-checked with read-only `gcloud` commands; results in [gcp_setup.md](gcp_setup.md) |
| Prepayment / account-activation warning | None shown in the Billing Console (only the Free Trial banner); nothing to resolve |
| Budget covers all projects that share the credit | The only other project was an empty auto-created "My First Project"; checked (no buckets, keys or extra services) and unlinked from billing. The budget now covers all spending. |
| Budget alert is not a cap | Stated in gcp_setup.md |
| Billing export enabled and receiving records | Enabled (confirmed in the Console); first table not delivered yet, to be re-checked before T35 |
| Least-privilege submitting / batch identity | `spark-runner` service account prepared; `submit.py` reads it from `.env` and records it per batch |
| Record actual resources, not profile values | `spark_resources.json` per E5 run, executor count and memory in the smoke summary, Dataproc-recorded properties in each run record |
| Tiny Parquet sample before the E4 split | `make_pilot_sample.py`; smoke test defaults to it |
| Verify uploads against manifest | `submit.py upload` compares size and MD5 per file and saves the comparison |
| Upload `ratings_enriched` only when needed | Deferred |
| Keep one bucket layout | Kept the existing `raw/processed/code/runs` layout; T30's `models/results/logs` live inside each run folder (explained in gcs_layout.md) |
| E5/E6 scope of T32 | E5 (including Recall/NDCG/coverage) on the cloud; E6 statistics stay local on cloud outputs; cloud ETL comes with T33. Report wording fixed in run_gcp.md. |
| Align Spark 3.5.x and JDK 17; re-run skipped tests | Done on the branch; 25/25 pass |
| Run E5 and E6 locally after alignment | E5 Popularity reproduced exactly; E5 ALS blocked locally by Windows `winutils`; E6 lives on `feature/e6-evaluation` and was not re-run |
| Keep per-user logging off by default | Cloud runs print 20 users (≈200 lines per model); local default unchanged so E5's existing behaviour and tests stay the same |
| E3/E4 rule mismatch for T33 | One rule, stated in every benchmark manifest and applied to all sizes; E4 data never replaced silently |

## 7b. Pre-E8 check (2026-11-29)

| Item | Result |
| --- | --- |
| `gcloud` login | Expired overnight (university re-authentication); owner signed in again |
| Git | `feature/e7-gcp` clean; GitHub has the same commit (`fefbb52`) |
| Batches | Both runs listed as SUCCEEDED |
| Bucket | `code/`, `processed/e4/`, `processed/pilot/`, `runs/` present |
| Billing export | Table exists (created 2026-11-28 16:36 UTC, updated 2026-11-29 14:16 UTC) but has **0 rows** so far. The two batches ran at 16:16–16:31 UTC, just before the table was created; if they never appear, their cost comes from the Billing Reports page and the export is used from E8 on. |
| Billing Reports (Console, 2026-11-29) | November 1–29: **₫3,677 gross cost, fully covered by trial credit (net ₫0)**. Credit remaining ₫7,751,489 of ₫7,754,701 (₫3,212 deducted so far; the ₫465 gap is most likely usage not yet applied to the balance). This total covers everything so far: both batches, storage, and BigQuery. Per-SKU split: "SKUs – this month" report. |
| E4 team results (`results.rar`) | `main` split byte-identical to `data/processed/e4` (and so to the uploaded copy); `pilot` split = 81,430 / 10,628 / 10,275 = 102,333 pairs as in the E4 README; no pair in two splits, no duplicates, time boundaries respected, ID-map sizes match |
| Tests | 26/26 pass (Python 3.10, PySpark 3.5.3, JDK 17) |

**Billing by SKU, November 1–29** (Console → Billing → Reports → "SKUs – this month", screenshot 2026-11-29, list prices before credits; all covered by trial credit):

| SKU | Usage | Cost |
| --- | ---: | ---: |
| Dataproc Serverless Batch, Data Compute Unit (milli) hours, asia-southeast1 | 1,549.5 mDCU-hours = **1.5495 DCU-hours** | ₫2,965 |
| Network Intelligence Center: Network Analyzer / Topology and Performance / Internet to Google Cloud Performance (resource hours) | 6 each | ₫171 + ₫171 + ₫124 = ₫466 |
| 11th SKU (on page 2 of the report, not yet seen; likely Dataproc shuffle storage, 0.215 GB-months recorded) | n/a | ₫246 (by subtraction) |
| Cloud Storage Class A / B operations, network transfer (intra-zone, Google services) | 2,166 / 2,770 ops; < 2 GiB each | ₫0 |
| **Total** | | **₫3,677** |

**Reconciliation with our run records:** the billed 1.5495 DCU-hours match the Dataproc-reported usage of the two batches (0.1975 + 1.3496 = 1.5471 DCU-hours) within **0.16%**. Effective price ₫1,913.5 per DCU-hour. Splitting the DCU cost by each run's DCU share gives ≈ ₫378 (smoke) and ≈ ₫2,582 (E5); these per-run figures are **estimates**, since the report is per SKU, not per batch. Network Intelligence Center charges (≈ 13% of the total) are an extra fee that appears automatically with the batch VMs; they cannot be attributed to a single batch from this report.

**Decision for T33:** benchmark samples are built from **`ratings_enriched`** (the original CSV is not available). It holds one row per user–item pair with the **latest** rating, so samples use that rule, not E4's earliest-rating rule; this is stated in every sample manifest and applied to all sizes.

**Why E4's code cannot be reused as-is for T33** (`src/splitting/`):
- Spark does the reading, validation, user sampling and de-duplication, but then each split is pulled onto the driver with `toPandas()` and written by pandas to a local folder (`prepare_e4.py:86-91`), and the checks and the whole audit / ID-map step run in pandas on that one machine (`audit_e4.py`).
- On Dataproc that local folder is the driver's own disk, not the bucket, so the files would be lost when the batch ends; `--csv`/`--out` are `pathlib.Path` (`run_e4.py:74-80`), which breaks `gs://`.
- It reads only the raw CSV (`prepare_e4.py:46-47`), not Parquet.
- The split/audit stage would run on one machine, so its T33 timing would measure pandas on the driver rather than how Spark scales.
- Memory is not the main problem: measured 154 bytes per row in pandas, so about 1.5 GB per copy at 10M pairs against a 9.6 GB driver.

## 7c. E8 runs (2026-11-30)

All batches SUCCEEDED, one at a time, as `spark-runner`. Full analysis: [benchmark_findings.md](benchmark_findings.md).

| Step | Batches | Result |
| --- | --- | --- |
| T33 sample build (cloud ETL) | `t33-build-20261130-134121` | 4 nested user-level samples from `ratings_enriched` v1 (latest rule, seed 42): 2,002,983 / 5,007,032 / 10,007,178 / 20,553,480 pairs. 2.06 DCU-hours. |
| T33 validation | 4 × `t33-validate-*` | Counts, no duplicate pairs, no pair in two splits, time cutoffs, ID maps: all pass |
| T33 E5 per size (small) | 4 × `e5-run-all-validation-*` | 694 / 1,219 / 2,376 / 5,769 s in-app; full data on 12 vCPU in 96 min |
| T34 (5M, small vs large) | 3 more E5 runs | large 2.0× faster for +18% DCU; repeats within 6.3% |

**Total E8 cost:** 52.14 DCU-hours, **₫108,130 billed** (list price, from the billing export; within the ₫250k approved). E7 + E8 together: ₫111,342. All covered by trial credit (₫0 paid).

**Billing account incident (2026-12-01):** when checked on 2026-12-01 (it still worked at 18:05 UTC on 2026-11-30), the billing account showed as closed (`OPEN=False`, project billing disabled) and every bucket request returned 403. Nothing in our scripts changes billing; the cause was not visible from the CLI (Cloud Logging API is not enabled). By 14:55 UTC the same day the account was open again and billing re-enabled. A check afterwards found the bucket complete: all 14 run folders, the 4 T33 samples, `processed/e4`, `pilot` and `ratings_enriched`. Because of this, billed costs are now also saved in the repo (`results/gcp/billed_by_run.json`).

**Main results:** run time grows faster than the data beyond 10M pairs because ALS Top-10 scoring compares every evaluated user with every item (≈ 330–350 s per 10¹¹ scores on 12 vCPU at all sizes; 68% of the full run). Usage is a fixed rate per running hour per vCPU, so cost = time × profile size; start-up (≈ 1 min) is not billed.

## 8. Notes for other teammates

- **Everyone:** `main` now uses **PySpark 3.5.3**: run `pip install -r requirements.txt` after pulling; use Python 3.10 and JDK 17. On Windows also set `SPARK_LOCAL_HOSTNAME=localhost` and `PYSPARK_PYTHON` to your venv's python (otherwise Spark tests fail with "Python worker failed to connect back").
- **T33 teammate:** your sample builder is in `main` under `src/benchmark/t33/`, made fully distributed (see [T33_SAMPLE_BUILDER.md](T33_SAMPLE_BUILDER.md)). `feature/t33-sample-builder` is superseded and conflicts with `main` in 7 files; don't merge it, close it.
- **E6 owner:** `feature/e6-evaluation` (1 commit, 44 files) is not in `main` yet. It conflicts only in `.gitignore`; open a PR when ready.
- **E3 owner:** `src/etl/test_metadata.py::test_profile_counts` fails on `main`: the metadata profile has no `removed_by_cleaning_top10` key.
- **E4 / E5 owners:** E4's 8 result files in `src/splitting/results/` (present at E4's commit `7939d2b`) are no longer in `main`; they were removed with the E5 merge. Restore with `git checkout 7939d2b -- src/splitting/results` if the report needs them.
- **E5 owner:** `run_e5.py`/`als.py` now accept `gs://` paths and `--print-users N` (default unchanged: all users).

## 9. Next steps

**Done on 2026-11-28 (owner approved):** billing export confirmed, empty project unlinked, `spark-runner` created, commits on `feature/e7-gcp`, bucket created, uploads verified, smoke and E5 batches run.

**Done since:** billing export matched to every run by `run_id` (first two: ₫3,212.05 = credit deducted); T33–T36 (section 7c).

**Done 2026-12-01:** `feature/e7-gcp` merged into `main` (`fe25111`). E7 (T29–T32) and E8 (T33–T36) are complete.

**Left for the team:** the items in section 8, plus E9 (demo from T37) and the final report and slides, which are not in the repo yet.

**Optional, not required by the tickets:** run E6 locally on the cloud E5 outputs; run `tune` and `test-final` in the cloud.

**After grading:** delete the bucket (or the whole GCP project). All evidence needed for the report is in the repo; the trial credit ends around 2027-02-26.
