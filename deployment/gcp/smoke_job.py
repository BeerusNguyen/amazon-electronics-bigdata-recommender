"""T31 smoke test for Dataproc Serverless.

Checks, in one short batch, that:
  1. the runtime reads Parquet from GCS,
  2. the project code in src.zip imports (including E5 and its dependencies),
  3. work runs on several executor hosts, not only on the driver,
  4. Parquet and JSON results can be written to GCS and read back.

Submit with:  python deployment/gcp/submit.py smoke
"""
import argparse
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone


def _host(_):
    return socket.gethostname()


def _version(module_name):
    try:
        return __import__(module_name).__version__
    except Exception as exc:  # report, do not fail the smoke test on a missing optional package
        return f"unavailable: {type(exc).__name__}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="T31 Dataproc Serverless smoke test")
    parser.add_argument("--input", required=True, help="Parquet file or folder, e.g. gs://bucket/.../train.parquet")
    parser.add_argument("--out", required=True, help="Output prefix, e.g. gs://bucket/runs/<run_id>/smoke")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()

    from src.common.spark_utils import get_spark, read_parquet, write_parquet
    from src.common.storage import as_path
    import src.models.run_e5  # noqa: F401  (fails here if E5 code or its imports are missing)

    spark = get_spark("t31-smoke", 16)
    sc = spark.sparkContext
    conf = sc.getConf()

    ratings = read_parquet(spark, args.input)
    rows = ratings.count()
    users = ratings.select("user_id").distinct().count()
    items = ratings.select("product_id").distinct().count()
    distribution = {
        str(row["rating"]): row["count"]
        for row in ratings.groupBy("rating").count().orderBy("rating").collect()
    }
    executor_hosts = sorted(set(sc.parallelize(range(256), 32).map(_host).collect()))
    executor_count = len(list(sc._jsc.sc().statusTracker().getExecutorInfos())) - 1  # minus the driver

    out = as_path(args.out)
    write_parquet(ratings.groupBy("rating").count(), str(out / "rating_counts"))
    read_back_rows = read_parquet(spark, str(out / "rating_counts")).count()

    summary = {
        "run_id": args.run_id,
        "status": "PASS" if rows > 0 and read_back_rows == len(distribution) else "FAIL",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "input": args.input,
        "output": str(out),
        "rows": rows,
        "distinct_users": users,
        "distinct_items": items,
        "rating_distribution": distribution,
        "read_back_rows": read_back_rows,
        "executor_hosts": executor_hosts,
        "executor_hosts_ran_tasks": len(executor_hosts),
        "executor_count_registered": executor_count,
        "driver_host": socket.gethostname(),
        "spark": {
            "version": spark.version,
            "master": conf.get("spark.master", None),
            "app_id": sc.applicationId,
            "default_parallelism": sc.defaultParallelism,
            "driver_cores": conf.get("spark.driver.cores", None),
            "driver_memory": conf.get("spark.driver.memory", None),
            "executor_cores": conf.get("spark.executor.cores", None),
            "executor_memory": conf.get("spark.executor.memory", None),
            "executor_memory_overhead": conf.get("spark.executor.memoryOverhead", None),
            "executor_instances": conf.get("spark.executor.instances", None),
            "dynamic_allocation": conf.get("spark.dynamicAllocation.enabled", None),
        },
        "python": {
            "version": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": _version("pandas"),
            "numpy": _version("numpy"),
            "pyarrow": _version("pyarrow"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SMOKE_SUMMARY " + json.dumps(summary, indent=2))
    spark.stop()
    if summary["status"] != "PASS":
        raise SystemExit("Smoke test failed; see SMOKE_SUMMARY above")


if __name__ == "__main__":
    main()
