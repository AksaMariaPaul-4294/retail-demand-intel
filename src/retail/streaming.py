"""SIMULATED streaming with Spark Structured Streaming (Unit 5: Spark Streaming).

This is NOT production streaming. Historical transactions for the last N days are
split into one file per day (scripts/make_stream_files.py) and replayed into a
landing folder at a controlled rate (scripts/stream_replay.sh, which uses
`hdfs dfs -put -`). Spark watches the landing folder and
processes each new file as a micro-batch:

    landing/*.csv --(readStream)--> standardise + validate --(foreachBatch)-->
        stream/output/clean_lines   (append, Parquet)
        stream/output/rejected      (append, Parquet)
        artifacts/stream_metrics.jsonl  (one line per micro-batch: rows, latency)

    python -m retail.streaming --once        # process whatever has landed, then stop
    python -m retail.streaming --seconds 120 # keep listening for 2 minutes
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql.types import StructType

from .config import load_config
from .schemas import RAW_SCHEMA
from .spark_session import get_spark
from .transforms import add_reject_reason, map_store, standardise

STREAM_SCHEMA = StructType([f for f in RAW_SCHEMA.fields if f.name != "_corrupt_record"])


def make_batch_handler(cfg):
    out_clean = cfg.layer_path("stream_output", "clean_lines")
    out_rej = cfg.layer_path("stream_output", "rejected")
    metrics_path = cfg.artifacts_dir() / "stream_metrics.jsonl"
    regex = cfg["rules"]["product_code_regex"]
    stores = cfg.store_of_country()

    def handle(batch_df, batch_id: int):
        t0 = time.time()
        n_in = batch_df.count()
        if n_in == 0:
            return
        df = add_reject_reason(standardise(batch_df), regex)
        # de-duplicate inside the micro-batch on the same keys as the batch pipeline
        df = df.dropDuplicates(["invoice", "stock_code", "quantity", "unit_price", "invoice_ts", "customer_id"])
        df = map_store(df, stores).withColumn("sale_date", F.to_date("invoice_ts")) \
                                  .withColumn("batch_id", F.lit(batch_id)) \
                                  .withColumn("processed_utc", F.current_timestamp())
        valid = df.filter(F.col("reject_reason").isNull())
        rejected = df.filter(F.col("reject_reason").isNotNull())
        valid.write.mode("append").parquet(out_clean)
        rejected.write.mode("append").parquet(out_rej)
        dates = valid.agg(F.min("sale_date").alias("d0"), F.max("sale_date").alias("d1"),
                          F.sum("quantity").alias("units")).collect()[0]
        rec = {"batch_id": batch_id, "processed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "rows_in": n_in, "valid_lines": (nv := valid.count()), "rejected_lines": (nr := rejected.count()),
               "duplicates_dropped": n_in - nv - nr,
               "units": int(dates.units or 0), "data_from": str(dates.d0), "data_to": str(dates.d1),
               "latency_sec": round(time.time() - t0, 2), "label": "SIMULATED STREAM (file replay)"}
        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[micro-batch {batch_id}] {rec}")

    return handle


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process available files then stop")
    ap.add_argument("--seconds", type=int, default=120, help="listen time when not --once")
    ap.add_argument("--trigger", default="5 seconds")
    args = ap.parse_args(argv)
    cfg = load_config()
    spark = get_spark(cfg, "stream")
    stream = (spark.readStream.option("header", True).option("maxFilesPerTrigger", 1)
              .schema(STREAM_SCHEMA).csv(cfg.layer_path("stream_landing")))
    writer = (stream.writeStream.foreachBatch(make_batch_handler(cfg))
              .option("checkpointLocation", cfg.layer_path("checkpoints", "replay")))
    writer = writer.trigger(availableNow=True) if args.once else writer.trigger(processingTime=args.trigger)
    q = writer.start()
    if args.once:
        q.awaitTermination()
    else:
        q.awaitTermination(args.seconds)
        q.stop()
    spark.stop()


if __name__ == "__main__":
    main()
