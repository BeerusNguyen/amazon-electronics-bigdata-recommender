"""Run one configured T33 workload and persist a reproducible timing record.

This coordinator deliberately does not include sample-building time in the
workload runtime.  Build and validate T33 data first, then pass a Python
callable (for example an E5 workload wrapper) that accepts ``spark`` and
``dataset_path``.  The callable is responsible for model artifacts; this file
records the benchmark context and elapsed time in the specified output path.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from src.benchmark.t33.build_samples import _write_manifest, git_commit, join_path
from src.common.spark_utils import get_spark


def resolve_workload(reference: str):
    try:
        module_name, function_name = reference.split(":", 1)
        function = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ModuleNotFoundError, AttributeError) as exc:
        raise ValueError("--workload must have the form package.module:function") from exc
    if not callable(function):
        raise ValueError(f"workload is not callable: {reference}")
    return function


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="validated T33 dataset directory")
    parser.add_argument("--out", required=True, help="durable local/HDFS/GCS root for benchmark records")
    parser.add_argument("--workload", required=True, help="callable reference: package.module:function")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workload-config", default="{}", help="JSON object passed to the workload")
    parser.add_argument("--shuffle-partitions", type=int, default=200)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        workload_config = json.loads(args.workload_config)
    except json.JSONDecodeError as exc:
        raise ValueError("--workload-config must be valid JSON") from exc
    if not isinstance(workload_config, dict):
        raise ValueError("--workload-config must be a JSON object")

    run_id = args.run_id or f"t33-{uuid.uuid4().hex[:12]}"
    spark = get_spark("T33-scaling", args.shuffle_partitions)
    started = datetime.now(timezone.utc)
    started_clock = time.perf_counter()
    try:
        result = resolve_workload(args.workload)(spark, args.dataset, workload_config)
        elapsed = time.perf_counter() - started_clock
        record = {
            "run_id": run_id,
            "dataset_path": args.dataset,
            "workload": args.workload,
            "workload_config": workload_config,
            "started_at_utc": started.isoformat(),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "workload_runtime_seconds": elapsed,
            "runtime_scope": "workload only; excludes T33 sample build and validation",
            "spark_application_id": spark.sparkContext.applicationId,
            "spark_master": spark.sparkContext.master,
            "spark_version": spark.version,
            "shuffle_partitions": args.shuffle_partitions,
            "code_commit": git_commit(),
            "workload_result": result if result is not None else {},
        }
        _write_manifest(spark, join_path(args.out, "runs", run_id), record, filename="scaling_run.json")
        print(json.dumps(record, ensure_ascii=False, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
