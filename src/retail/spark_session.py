"""Builds one SparkSession configured for a laptop (local[*]) or a YARN queue."""
from __future__ import annotations

from pyspark.sql import SparkSession

from .config import Config


def get_spark(cfg: Config, app_suffix: str = "") -> SparkSession:
    sc = cfg["spark"]
    builder = (
        SparkSession.builder.appName(f"{sc['app_name']}{('-' + app_suffix) if app_suffix else ''}")
        .master(sc["master"])
        .config("spark.driver.memory", sc["driver_memory"])
        .config("spark.sql.shuffle.partitions", sc["shuffle_partitions"])
        .config("spark.sql.session.timeZone", "UTC")
        # Dynamic partition overwrite: re-running a stage replaces only its partitions
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if sc["master"].startswith("yarn"):
        builder = builder.config("spark.yarn.queue", sc["yarn_queue"])
    if cfg.storage_mode == "hdfs":
        builder = builder.config("spark.hadoop.fs.defaultFS", cfg["storage"]["hdfs_uri"])
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(sc["log_level"])
    return spark
