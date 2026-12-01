# GCP project setup (T29)

Set up on 2026-11-28. The project ID, bucket name and service-account email are kept out of Git: they live in each member's local `.env` (see `.env.example`) and were shared in the team chat.

## What exists

| Item | Value |
| --- | --- |
| Project | `<PROJECT_ID>`, created under the university Google organization |
| Billing | Free Trial billing account, ₫7,754,701 credit (≈ US$300) and 90 days left on 2026-11-28 (Billing Console banner), so it **ends around 2027-02-26**. All cloud runs must finish before then. |
| Region | `asia-southeast1` (Singapore) for Dataproc, Cloud Storage and Compute |
| APIs enabled | Compute Engine, Dataproc, Cloud Storage, BigQuery |
| Network | Private Google Access **on** for the `default` subnet in `asia-southeast1` (Dataproc Serverless needs it) |
| Budget | `amz-elec-recsys-budget`: alerts only, monthly ₫2,500,000, emails at 50%, 90% and 100% of actual spend, **scoped to this project only** |
| Billing export | Detailed usage cost and pricing → BigQuery dataset `<PROJECT_ID>:billing_export` (US multi-region), for T35. Detailed usage cost **Enabled** (confirmed in the Billing Console, 2026-11-28). Pricing export (official SKU prices for T35 estimates) being enabled with "No service account"; confirm it shows *Enabled*. The `gcp_billing_export_resource_v1_*` table appears once Google delivers the first data (hours to a day). Other exports (FOCUS, standard, CUD) are off; the detailed export already contains the standard data plus resource-level rows and labels. |

## Verification (2026-11-28, read-only `gcloud` checks)

| Check | Result |
| --- | --- |
| Active `gcloud` project | `<PROJECT_ID>` |
| Billing linked | Yes, to the Free Trial billing account |
| Projects sharing that billing account | At first this project and an empty auto-created "My First Project". That project was **unlinked from billing** (2026-11-28) after checking it had no buckets, API keys or non-default services. Now **only this project** uses the credit. |
| Required APIs | `dataproc`, `storage`, `compute`, `bigquery` enabled |
| Private Google Access (`default`, `asia-southeast1`) | `True` |
| `CPUS_ALL_REGIONS` / regional `CPUS` / `DISKS_TOTAL_GB` | 32 / 100 / 4,096, none in use |
| IAM | Owner (project creator) + Google service agents only; Compute Engine default service account has **Editor** |
| Billing export | Detailed usage cost **Enabled** in the Console; no table yet at the last check (first data takes hours to a day) |

## Money: what the budget does and does not do

- **A budget alert is a notification, not a spending cap.** It does not stop jobs or prevent charges. Cost data can also lag a day or more, so alerts arrive late. Check `dcu_hours` in `results/gcp/runs.csv` after each run instead of waiting for alerts.
- On the Free Trial no card is charged: when the credit or the 90 days run out, Google stops the resources. Spend caps were not used because a cap could pause a benchmark mid-run.
- "Other savings" credits are **excluded** from the budget: the trial credit counts there and including it would show ₫0 spend, so no alert would ever fire.
- The budget is scoped to this project, which is now the **only project on the billing account** (the empty "My First Project" was unlinked), so it sees all spending from the credit. A project linked to this billing account later would need its own budget.
- Billable jobs are submitted only after the project owner approves them.

## Quotas that limit job size

Every batch must fit in **32 vCPU** (driver + all executors; regional quota is 100, the global quota binds first). The profiles in [`configs/gcp.json`](../configs/gcp.json) do: `small` = 4-core driver + 2 × 4-core executors = 12 vCPU, `large` = 4 + 6 × 4 = 28 vCPU, with dynamic allocation off so the executor count is fixed. Benchmark jobs run one at a time. The resources a batch actually received are recorded per run (`spark_resources.json`, `batch_properties`), not assumed from the profile.

## Access

| Who | Roles |
| --- | --- |
| Project owner | Owner, billing admin |
| Members who submit jobs or read logs (E7/E8) | Dataproc Editor, Storage Object Admin, Service Account User |
| Other members (optional) | Viewer |
| Batch identity `spark-runner` (created 2026-11-28, see below) | Dataproc Worker; Storage Object Admin on the project bucket only |

- Nobody shares passwords or service-account key files. Each member signs in with their own Google account. No key file is ever created for `spark-runner`.
- Large benchmark jobs (T33/T34) are submitted only by the E8 lead and helper, one at a time.

### Least-privilege batch identity (created 2026-11-28)

Without it, batches would run as the Compute Engine default service account, which has the broad Editor role. All batches now run as a dedicated account, created with:

```powershell
gcloud services enable iam.googleapis.com
gcloud iam service-accounts create spark-runner --display-name="Dataproc Serverless batches"
gcloud projects add-iam-policy-binding <PROJECT_ID> --member=serviceAccount:spark-runner@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/dataproc.worker
gcloud storage buckets add-iam-policy-binding gs://<BUCKET> --member=serviceAccount:spark-runner@<PROJECT_ID>.iam.gserviceaccount.com --role=roles/storage.objectAdmin
```

`GCP_SERVICE_ACCOUNT=spark-runner@<PROJECT_ID>.iam.gserviceaccount.com` is in `.env`; `submit.py` passes it to every batch and records it. Both batches so far ran as `spark-runner` (see `batch_service_account` in `results/gcp/runs/`), which also shows these two roles are enough.

The bucket `gs://<BUCKET>` was created the same day: `asia-southeast1`, Standard, uniform bucket-level access, public access prevention **enforced**; no `allUsers`/`allAuthenticatedUsers` members.

## Onboarding a teammate

1. The owner adds the member in **IAM & Admin → IAM → Grant access** with the roles above (use their UIT Google account).
2. The member installs the Google Cloud CLI and runs:
   ```powershell
   gcloud init                                    # sign in, pick <PROJECT_ID>
   gcloud config set dataproc/region asia-southeast1
   ```
3. The member creates `.env` in the repository root:
   ```text
   GCP_PROJECT_ID=<PROJECT_ID>
   GCS_BUCKET=<BUCKET>
   GCP_SERVICE_ACCOUNT=spark-runner@<PROJECT_ID>.iam.gserviceaccount.com
   ```
4. Check access: `gcloud storage ls gs://<BUCKET>/` and `python deployment/gcp/submit.py smoke --dry-run`.

## Cost rules for the team

1. Run small first: tiny pilot smoke test, then the E4 split, then larger data.
2. Look at `dcu_hours` in `results/gcp/runs.csv` after each run before starting a bigger one.
3. One benchmark job at a time; never leave interactive sessions running.
4. Billed cost (from the billing export) and estimates (DCU-hours × price) are reported separately in T35, with any cost that cannot be attributed to one batch labelled as such.
