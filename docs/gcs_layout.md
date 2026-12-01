# Cloud Storage layout (T30)

One private bucket, `gs://<BUCKET>` (named in `.env`), in `asia-southeast1`, the same region as the Spark batches. Standard storage class, uniform bucket-level access, public access prevention enforced. **Created 2026-11-28.** Uploaded and verified so far: `processed/pilot/tiny-v1/` (2/2 files match) and `processed/e4/local-v1/` (11/11 files match); runs so far under `runs/smoke-20261128-161602/` and `runs/e5-run-all-validation-20261128-162243/`.

```text
gs://<BUCKET>/
├── raw/                              original files, uploaded once, never modified
│   └── ratings/Electronics.csv       (when obtained; source for bigger E4 samples in T33)
├── processed/                        prepared data, versioned by folder name
│   ├── pilot/tiny-v1/                1,000 rows of the E4 train split + manifest (smoke test only)
│   ├── e4/local-v1/                  E4 handoff from data/processed/e4: 1,031,437 pairs (5% of users)
│   │   ├── train.parquet, validation.parquet, test.parquet
│   │   ├── split_manifest.json       ratings SHA-256, seed, user sample, cutoffs, clean pair count
│   │   ├── split_statistics.csv
│   │   └── audit/<validation|test>/  user_id_map.parquet, item_id_map.parquet
│   ├── benchmark/<size>-v1/          T33 samples (2m, 5m, 10m), each with its own manifest
│   └── ratings_enriched/v1/          E3 ratings + metadata (20,553,480 rows); uploaded only when needed
├── code/<run_id>/                    exact code used by one run: src.zip, entry script, config
└── runs/<run_id>/                    every output of one run, never shared between runs
    ├── run_manifest.json             run_id, code_sha, input version, Spark settings, state, DCU usage
    └── smoke/ or e5/                 job outputs: models/, recommendations/, metrics/, spark_resources.json
```

The T30 ticket lists `raw/processed/models/results/logs`. Here `models/` and results live inside each `runs/<run_id>/` so one run's model, outputs and record stay together; driver logs stay in Cloud Logging and the batch's own output URI, both recorded in the run record.

## Rules

- **Never overwrite.** New data gets a new version folder (`local-v2`, `v2`); every run writes under its own `runs/<run_id>/`. `deployment/gcp/submit.py` creates the run ID.
- **Inputs are read-only.** Jobs read from `raw/` and `processed/` and write only to `runs/`.
- **Nothing public.** Never grant `allUsers` or `allAuthenticatedUsers` on the bucket or any object.
- **Upload only what a task needs.** `ratings_enriched` (2 GB) is not needed for the first E5 run; upload it for the demo (T37) or a defined larger-data experiment.

## Upload order (T30)

1. Create the bucket (owner, once).
2. Upload the tiny pilot sample and verify it, then run the smoke test on it (T31). This proves the Spark read/write route before anything large is moved.
3. Upload the E4 split and verify it against the local files.
4. Later, as needed: benchmark samples, `ratings_enriched`.

Every upload goes through `submit.py upload`, which mirrors the folder, then compares each object's size and MD5 with the local file and writes the comparison to `results/gcp/uploads/<prefix>.json`. Identical bytes mean identical rows, so the E4 upload is checked against the counts already recorded in `split_manifest.json` / `split_statistics.csv`.

```powershell
gcloud storage buckets create gs://<BUCKET> --location=asia-southeast1 --uniform-bucket-level-access --public-access-prevention

python deployment/gcp/make_pilot_sample.py
python deployment/gcp/submit.py upload dist/gcp/pilot/tiny-v1 processed/pilot/tiny-v1
python deployment/gcp/submit.py upload data/processed/e4 processed/e4/local-v1
```

## Source of each processed dataset

| Folder | Produced by | Checked |
| --- | --- | --- |
| `processed/pilot/tiny-v1/` | `deployment/gcp/make_pilot_sample.py` (first 1,000 rows of E4 train) | `manifest.json` with source SHA-256 |
| `processed/e4/local-v1/` | E4 `run_e4 prepare --cohort-bps 500` + `audit`, run locally | `split_manifest.json`: 1,031,437 clean pairs; upload MD5s |
| `processed/ratings_enriched/v1/` | E3 `clean_ratings.py` (latest rating per pair) + `join_metadata.py` | 20,553,480 rows = unique pairs in the original; 0 duplicate pairs; 9,838,676 users; 756,489 items; 99.95% of rows have metadata |

**E3 and E4 are not interchangeable.** `ratings_enriched` keeps the **latest** rating of each user–item pair; E4 keeps the **earliest** and drops pairs with conflicting scores at that timestamp. Model training and evaluation use E4 splits only. If T33 builds larger samples from `ratings_enriched` (because the original CSV is unavailable), that choice and its rating rule are stated in every benchmark manifest and applied to all sizes.
