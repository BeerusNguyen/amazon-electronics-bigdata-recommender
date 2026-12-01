# E8 benchmark findings (T36)

What the cloud benchmark measured, and what it means for running this recommender at larger scale. Every number here comes from a recorded run; nothing is extrapolated.

| Evidence | Where |
| --- | --- |
| Per-run tables | [`results/e8/scalability.csv`](../results/e8/scalability.csv) (T33), [`results/e8/resource_benchmark.csv`](../results/e8/resource_benchmark.csv) (T34), [`results/e8/cost_report.csv`](../results/e8/cost_report.csv) (T35) |
| Figures | [`results/e8/figures/`](../results/e8/figures/) |
| Raw run records | `results/gcp/runs/<run_id>.json` (Dataproc state, timings, DCU usage, properties), `results/gcp/e5_summaries/<run_id>.json` (E5's own timers and metrics) |
| Samples | `results/gcp/t33_manifests/` (counts, thresholds, build times, validation) and [T33_SAMPLE_BUILDER.md](T33_SAMPLE_BUILDER.md) |
| How cost is measured | [billing_method.md](billing_method.md); billed cost per run saved in `results/gcp/billed_by_run.json` |

## What was run

| | |
| --- | --- |
| Workload | E5 `run-all --phase validation` with [`configs/e5.json`](../configs/e5.json): Popularity baseline, ALS (rank 16, 5 iterations, reg 0.1, seed 42) train + save + reload, ALS Top-10 with Popularity fallback, Recall/NDCG@10 and coverage |
| Data | T33 samples `t33-v1` of `ratings_enriched` v1 (latest rating per pair): whole users kept by a hash of `user_id` (seed 42), nested 2M ⊂ 5M ⊂ 10M ⊂ full, split by E4's time cutoffs. Built and validated on Dataproc (cloud ETL). |
| Platform | Dataproc Serverless, runtime 2.2 (Spark 3.5.3), `asia-southeast1`, one batch at a time (project quota 32 vCPU) |
| Profiles | `small`: driver 4 + 2 executors × 4 vCPU = **12 vCPU**. `large`: driver 4 + 6 executors × 4 vCPU = **28 vCPU**. Executor memory 9,600 MB + 3,840 MB overhead; dynamic allocation off, so every run got exactly the requested executors (checked in `spark_resources.json`). |
| Time measures | **In-application:** E5's own stage timers. **Running:** Dataproc RUNNING state. **Pending:** waiting for machines before Spark starts. **Wall** = pending + running. |

## Finding 1: run time grows faster than the data beyond 10M pairs

Small profile (12 vCPU), one run per size:

| Sample | Pairs | Users | Items | In-app seconds | Seconds per million pairs | DCU-hours | Billed cost (₫) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2M | 2,002,983 | 957,595 | 298,555 | 694 | 347 | 2.34 | 4,862 |
| 5M | 5,007,032 | 2,394,612 | 448,221 | 1,219 | 244 | 4.09 | 8,470 |
| 10M | 10,007,178 | 4,789,382 | 588,681 | 2,376 | 237 | 7.89 | 16,369 |
| Full | 20,553,480 | 9,838,676 | 756,489 | 5,769 | 281 | 19.06 | 39,505 |

- **2M → 5M:** 2.5× the data, 1.76× the time. Fixed costs (Spark start-up inside the job, model save/reload, small shuffles) dominate small runs.
- **5M → 10M:** 2.0× the data, 1.95× the time, close to linear.
- **10M → full:** 2.05× the data, **2.43×** the time. The cost per million pairs rises again, from 237 s to 281 s.

The full dataset (20.6M pairs, 9.8M users) runs to completion on 12 vCPU in 96 minutes, with no failed tasks or retries. Figure: [`t33_scaling_curve.png`](../results/e8/figures/t33_scaling_curve.png).

## Finding 2: the bottleneck is ALS Top-10 scoring, which grows with users × items

Seconds per stage (from [`t33_runtime_by_stage.png`](../results/e8/figures/t33_runtime_by_stage.png)):

| Sample | Popularity | ALS train + save | ALS Top-10 + metrics | of which candidate scoring | Candidate scoring share of run |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2M | 237 | 122 | 335 | 142 | 20% |
| 5M | 294 | 176 | 749 | 509 | 42% |
| 10M | 420 | 253 | 1,702 | 1,383 | 58% |
| Full | 902 | 467 | 4,400 | 3,901 | **68%** |

ALS candidate scoring (`recommendForUserSubset`, 50 candidates per user) compares **every evaluated user with every item**. Its time divided by (evaluation users × items) is nearly constant:

| Sample | Evaluation users × items | Scoring seconds per 10¹¹ user–item pairs |
| --- | ---: | ---: |
| 2M | 0.42 × 10¹¹ | 336 |
| 5M | 1.59 × 10¹¹ | 320 |
| 10M | 4.18 × 10¹¹ | 331 |
| Full | 11.05 × 10¹¹ | 353 |

So this stage costs about 330–350 s per 10¹¹ scores on 12 vCPU at every size (±5%). Users grow in step with the data (sampling keeps whole users) and items also grow (299k → 756k), so the scoring work grows faster than the number of ratings. That explains Finding 1's superlinear step. ALS **training** grows more slowly than the data (1.85× for 2.05× from 10M to full), and Popularity close to linearly.

**Implication:** to go beyond the full dataset, the scoring step is the one to change, not training: score only a candidate subset of items (e.g. popular or same-category items, or approximate nearest neighbours) or give it more executors (Finding 3).

## Finding 3: 2.3× the vCPU gives 2.0× the speed for 18% more cost (T34)

Same 5M sample, code, config and seed; two runs per profile, one at a time. The first `small` run is the T33 5M run; the job code is identical between the two commits used.

| Mean of 2 runs | small (12 vCPU, 2 executors) | large (28 vCPU, 6 executors) | small ÷ large |
| --- | ---: | ---: | ---: |
| Popularity | 278 s | 171 s | 1.62× |
| ALS train + save | 167 s | 89 s | 1.88× |
| ALS Top-10 + metrics | 736 s | 329 s | 2.24× |
| – of which candidate scoring | 512 s | 207 s | **2.48×** |
| **In-application total** | **1,182 s** | **589 s** | **2.01×** |
| Running (Dataproc) | 1,202 s | 608 s | 1.98× |
| Pending (start-up) | 57 s | 58 s | same |
| Wall | 1,260 s | 666 s | 1.89× |
| DCU-hours | 3.96 | 4.67 | 0.85× (large costs **+18%**) |
| Billed cost | ₫8,204 | ₫9,677 | 0.85× |

- **The speed-up is real but not proportional.** 2.33× the vCPU (3× the executor cores, since the driver stays at 4) gives 2.0× the speed, which is 86% of the ideal per vCPU. Because usage is billed per vCPU-hour (Finding 4), anything short of a perfect speed-up costs more: here, +18%.
- **The bottleneck gains most.** Candidate scoring (independent dot products per user) speeds up 2.48×; Popularity, which is a few short shuffles with fixed overhead, only 1.62×.
- **Start-up does not shrink** with more machines (≈ 58 s either way), so the wall-time gain (1.89×) is a little smaller than the running-time gain.
- **Run-to-run noise:** the two `small` runs differ by 6.3% (1,219 vs 1,144 s) and the two `large` runs by 1.8%. Differences below about 6% between single runs should not be read as real.

**Choice:** `large` when time matters (a 5M run in 10 minutes instead of 20, for ≈ ₫1,500 more); `small` when cost matters or the quota is shared. Figure: [`t34_resource_profiles.png`](../results/e8/figures/t34_resource_profiles.png).

## Finding 4: cost is running time × profile rate; start-up is a fixed overhead

- **Usage tracks running time exactly.** Every small-profile batch longer than a minute used **11.82–11.85 DCU per running hour** (11 batches: E5, sample build, validation) and both large batches **27.65 DCU per running hour**, which is 28/12 × 11.85. Data size does not change the rate; only time and vCPU do. Dataproc's per-batch usage matched the billed SKU total within 0.16% ([billing_method.md](billing_method.md)).
- **Shuffle storage is also time-based:** about 400 GB-hours per machine per running hour (1,200 on small with 3 machines, 2,800 on large with 7) at every size. It is provisioned capacity, not the amount of data shuffled.
- **Start-up:** 49–86 s pending per batch (median ≈ 60 s), paid in wall time but not in DCU. That is 6.5% of the 2M run's wall time and 1.1% of the full run's. The 38-second smoke batch was charged 0.1975 DCU-hours (≈ 60 s × 11.85 DCU), which matches a one-minute minimum charge per batch.
- **Billed vs estimate:** for all 14 batches, billed cost (DCU + shuffle storage, from the billing export) is **8.3–8.6%** above the DCU-only estimate. Shuffle storage is charged by time too, and both profiles provision the same disk per vCPU, so the gap is the same for every batch.
- **What it cost:** all 12 E8 batches (sample build, 4 validations, 4 E5 sizes, 3 extra T34 runs) used **52.14 DCU-hours, billed ₫108,130** at list price. The full 20.6M run alone was ₫39,505. E7 added ₫3,212, so E7 + E8 together come to **₫111,342**. All of it was covered by the Free Trial credit (₫0 paid). Figure: [`t35_cost_vs_runtime.png`](../results/e8/figures/t35_cost_vs_runtime.png). Figure: [`t35_cost_vs_runtime.png`](../results/e8/figures/t35_cost_vs_runtime.png).

## Finding 5: results stay consistent across sizes (sanity check)

| Sample | Evaluation users | Popularity Recall@10 | ALS + Pop Recall@10 | ALS user coverage |
| --- | ---: | ---: | ---: | ---: |
| 2M | 141,806 | 0.00773 | 0.00493 | 38.6% |
| 5M | 354,764 | 0.00596 | 0.00377 | 38.6% |
| 10M | 710,487 | 0.00620 | 0.00380 | 38.5% |
| Full | 1,460,270 | 0.00590 | 0.00366 | 38.5% |

Evaluation users grow in proportion to the sample and ALS coverage stays at 38.5%, so each size did the same work on a proportionally larger input. This is a check that the benchmark compares like with like, not a model-quality result (E6 covers model quality).

## Limitations

- **One run per size in T33.** T34's repeats on the 5M sample differ by up to 6.3%, so size-to-size changes much larger than that (all of Finding 1) are meaningful; small ones would not be.
- **Data rule:** samples keep the **latest** rating per pair (from E3's `ratings_enriched`), while E4–E7 use E4's **earliest** rating, taken from the original CSV. The two rules can differ on at most 14,611 of 20,553,480 pairs (0.07%, from the E2 profile), far below the 6.3% run-to-run variation, so the time and cost results are unaffected. Because E8 also samples different users and sizes, its Recall/NDCG must not be compared with E5/E6. The E4-split cloud run (1.03M pairs, 389 s in-app) is not on the same curve.
- **Quota:** 32 vCPU per project, so the largest profile is 28 vCPU and benchmark jobs cannot overlap.
- **No Spark UI metrics** (spill, GC, task skew): Dataproc Serverless keeps them only with a persistent history server, which was not set up. Explanations above rest on stage timers and counts, not on memory metrics.
- **Validation phase only;** `tune` and `test-final` were not benchmarked.
- **`code_dirty`:** several run records show uncommitted changes. They were results files and `deployment/gcp/e8_report.py`, which are not part of the job payload (`src.zip`, entry script, `e5.json`), so the job code is the recorded commit.

## Reproduce

```powershell
python deployment/gcp/submit.py t33-build --out processed/benchmark/t33-v1 --include-full
python deployment/gcp/submit.py t33-validate --dataset processed/benchmark/t33-v1/t33_5m
python deployment/gcp/submit.py e5 --data processed/benchmark/t33-v1/t33_5m --profile small --label exp=t33
python deployment/gcp/submit.py e5 --data processed/benchmark/t33-v1/t33_5m --profile large --label exp=t34
python deployment/gcp/submit.py record <run_id>
python deployment/gcp/e8_report.py
```
