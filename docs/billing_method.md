# How GCP cost is measured (T35)

Every number in [`results/e8/cost_report.csv`](../results/e8/cost_report.csv) is labelled with where it came from. Three sources are used, from most to least specific.

## 1. Per batch: Dataproc usage (measured, available minutes after a batch ends)

`deployment/gcp/submit.py` records, for every batch, the `approximateUsage` that Dataproc reports:

- **DCU-hours** (Data Compute Units × hours; the unit Dataproc Serverless compute is billed in)
- **shuffle storage GB-hours**

plus wall time, split into **pending** (waiting for machines) and **running** (the application). These are in `results/gcp/runs/<run_id>.json` and `results/gcp/runs.csv`.

**Check:** for November 1–29, the Billing Console's SKU report billed **1.5495 DCU-hours**; the two batches of that period recorded 0.1975 + 1.3496 = **1.5471 DCU-hours** (difference **0.16%**). Usage recorded per batch can be trusted.

## 2. Per batch: billed cost from the BigQuery billing export (measured, hours to a day later)

The detailed usage cost export writes every billed line to BigQuery (`<PROJECT_ID>:billing_export`). Every batch carries a `run_id` label (set by `submit.py`), and the label is copied onto its billing lines, so:

```sql
SELECT (SELECT value FROM UNNEST(labels) WHERE key = 'run_id') AS run_id,
       SUM(cost) AS cost, SUM((SELECT SUM(c.amount) FROM UNNEST(credits) c)) AS credits
FROM `<PROJECT_ID>.billing_export.gcp_billing_export_resource_v1_*`
GROUP BY run_id
```

gives the **billed cost of each batch**. `deployment/gcp/e8_report.py` runs this query and fills `billed_cost_vnd` and `billed_credits_vnd`.

**Check:** the first two batches billed ₫409.41 + ₫2,802.64 = **₫3,212.05**, exactly the amount the Billing Console showed as deducted from the trial credit (₫7,754,701 → ₫7,751,489).

Labelled lines cover **Dataproc compute (DCU) and shuffle storage**. That is why billed cost is **8.3–8.6%** above an estimate from DCU-hours alone, for every one of the 14 batches (both profiles).

The query result is saved in `results/gcp/billed_by_run.json` (run_id, cost, credits, query time), so the report can be rebuilt with `--no-fetch` without access to the billing account.

## 3. Per month: Billing Console reports by SKU (measured, not per batch)

Some charges carry no batch label and can only be reported per month:

| Charge (November 1–29) | Amount | Why it is not per batch |
| --- | ---: | --- |
| Network Intelligence Center (Network Analyzer, Topology and Performance, Internet-to-Google performance), 6 resource-hours each | ₫466 | Charged per VM resource-hour by a separate service; no `run_id` label |
| Cloud Storage operations and network transfer | ₫0 | Within free tier at this volume |
| BigQuery (billing export, queries) | ₫0 | Within free tier |

These appear in the report as **unattributed** costs, never spread across batches by guesswork.

## Rules used in the report

| Column | Meaning |
| --- | --- |
| `billed_cost_vnd` | **Measured.** Billing export lines with this `run_id` label (list price, before credits). Empty until the export has data for the batch. |
| `billed_credits_vnd` | **Measured.** Free-trial credit applied to the same lines (negative). On the Free Trial, cost + credits = ₫0 paid. |
| `est_cost_vnd` | **Estimate.** DCU-hours × ₫1,913.5 per DCU-hour, the effective rate billed for "Data Compute Unit (milli) Hours, Dataproc Serverless Batch, asia-southeast1" in November 2026 (₫2,965 ÷ 1.5495). Leaves out shuffle storage and network fees, so it is lower than billed cost. Used only when billed cost is not yet available. |
| `cost_source` | States which of the above a row uses. |

- Costs are **list prices before credits**; on the Free Trial the amount actually paid is ₫0.
- **Billing delay:** Dataproc usage appears a few minutes after a batch ends; billing export lines take hours to a day (the 2026-11-30 batches were not in the export the same evening and were all there by 2026-12-01 14:57 UTC). A row filled from an estimate is re-run with `e8_report.py` once the export catches up.
- Prices are the rates actually billed to this project in `asia-southeast1`, not the public price list, and may differ in other regions.

## Reproduce

```powershell
python deployment/gcp/submit.py record <run_id>     # refresh a batch's state and usage
python deployment/gcp/e8_report.py                  # rebuild results/e8/*.csv (queries the billing export)
python deployment/gcp/e8_report.py --no-fetch       # same, offline, from the saved summaries and billed costs
```
