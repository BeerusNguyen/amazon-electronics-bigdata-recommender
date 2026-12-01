"""Make the tiny pilot sample used by the T30/T31 smoke test (first N rows of the E4 train split).

It only proves that cloud storage and Spark work end to end; it is not representative data.

Usage (from the repository root):
  python deployment/gcp/make_pilot_sample.py            # 1,000 rows -> dist/gcp/pilot/tiny-v1/
  python deployment/gcp/submit.py upload dist/gcp/pilot/tiny-v1 processed/pilot/tiny-v1
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    sys.stdout.reconfigure(errors="replace")  # the repo path has non-ASCII characters
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "processed" / "e4" / "train.parquet")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "gcp" / "pilot" / "tiny-v1")
    args = parser.parse_args()

    table = pq.read_table(args.source).slice(0, args.rows)
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out / "ratings.parquet")
    manifest = {
        "purpose": "T30/T31 smoke test only; not representative",
        "source": args.source.resolve().relative_to(ROOT).as_posix(),
        "source_sha256": sha256(args.source),
        "rows": table.num_rows,
        "columns": table.column_names,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {table.num_rows} rows to {args.out / 'ratings.parquet'}")


if __name__ == "__main__":
    main()
