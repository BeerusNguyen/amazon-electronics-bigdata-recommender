"""Dataproc Serverless entry point for E5 (a batch's main file must be a .py file, not ``-m``).

Arguments are passed straight to ``src.models.run_e5``; ``src`` comes from the ``--py-files`` zip.
Just before E5 stops Spark, the resources the batch actually received (executor count, hosts,
cores, memory) are written to ``<--out>/spark_resources.json``, so T34 compares real allocations
rather than the requested profile.
"""
import json
import sys
from datetime import datetime, timezone

import src.models.run_e5 as run_e5
from src.common.storage import as_path


def actual_resources(spark):
    sc = spark.sparkContext
    conf = sc.getConf()
    infos = list(sc._jsc.sc().statusTracker().getExecutorInfos())  # one entry per executor + the driver
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "spark_version": spark.version,
        "app_id": sc.applicationId,
        "executor_count": len(infos) - 1,
        "hosts": sorted({i.host() for i in infos}),
        "driver_host": conf.get("spark.driver.host", None),
        "default_parallelism": sc.defaultParallelism,
        "conf": {key: conf.get(key, None) for key in (
            "spark.master", "spark.driver.cores", "spark.driver.memory", "spark.executor.cores",
            "spark.executor.memory", "spark.executor.memoryOverhead", "spark.executor.instances",
            "spark.dynamicAllocation.enabled", "spark.sql.shuffle.partitions",
            "spark.dataproc.driver.disk.size", "spark.dataproc.executor.disk.size",
        )},
    }


def _out_arg(argv):
    return argv[argv.index("--out") + 1] if "--out" in argv else None


def main(argv):
    out = _out_arg(argv)
    original_get_spark = run_e5.get_spark

    def get_spark_recording(*args, **kwargs):
        spark = original_get_spark(*args, **kwargs)
        original_stop = spark.stop

        def stop_after_recording():
            try:
                record = actual_resources(spark)
                print("SPARK_RESOURCES " + json.dumps(record))
                if out:
                    (as_path(out) / "spark_resources.json").write_text(json.dumps(record, indent=2) + "\n")
            except Exception as exc:  # evidence is best effort; never fail the E5 run because of it
                print(f"WARNING: could not record Spark resources: {exc}")
            original_stop()

        spark.stop = stop_after_recording
        return spark

    run_e5.get_spark = get_spark_recording
    run_e5.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
