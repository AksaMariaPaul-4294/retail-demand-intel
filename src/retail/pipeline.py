"""End-to-end Spark pipeline:  raw -> bronze -> silver (+quarantine, returns) -> gold -> serving.

Usage:
    python -m retail.pipeline --stage all          # everything
    python -m retail.pipeline --stage silver       # one stage (re-runnable / idempotent)

Each stage reads only from the previous layer, overwrites its own output, and records
row counts + data-quality results in artifacts/runs/run_<id>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pyspark.sql import functions as F

from . import quality as dq
from .config import load_config
from .run_log import RunManifest, setup_logging
from .schemas import RAW_COLUMNS, RAW_SCHEMA
from .spark_session import get_spark
from .transforms import (
    add_reject_reason, add_time_features, build_silver_sales, canonical_descriptions,
    complete_grid, daily_store_sku, future_calendar, drop_exact_duplicates, standardise, trading_calendar,
)

STAGES = ["bronze", "silver", "gold", "kpis"]


def local_uri(p: Path) -> str:
    return "file://" + str(p.resolve())


# ---------------------------------------------------------------------------
def stage_bronze(spark, cfg, m):
    with m.step("bronze_ingest") as s:
        raw_path = cfg.layer_path("raw", cfg["source"]["file_name"])
        df = (spark.read.option("header", True).option("mode", "PERMISSIVE")
              .option("columnNameOfCorruptRecord", "_corrupt_record")
              .option("multiLine", False).option("escape", '"')
              .schema(RAW_SCHEMA).csv(raw_path))
        df = (df.withColumn("_ingest_file", F.lit(cfg["source"]["file_name"]))
                .withColumn("_ingest_ts", F.current_timestamp())
                .withColumn("_row_hash", F.sha2(F.concat_ws("||", *[F.coalesce(F.col(f"`{c}`"), F.lit("")) for c in RAW_COLUMNS]), 256))
                .withColumn("year_month", F.coalesce(F.substring("InvoiceDate", 1, 7), F.lit("unknown"))))
        out = cfg.layer_path("bronze", "transactions")
        df.write.mode("overwrite").partitionBy("year_month").parquet(out)
        bronze = spark.read.parquet(out)
        # Contract checks run on the persisted copy (Spark cannot query the corrupt-record
        # column directly on a raw CSV scan).
        results = dq.check_raw_contract(bronze, RAW_COLUMNS)
        dq.enforce(results)
        n = bronze.count()
        s.update({"source": raw_path, "rows": n, "dq": results})
        m.data["bronze_rows"] = n


def stage_silver(spark, cfg, m):
    rules = cfg["rules"]
    bronze = spark.read.parquet(cfg.layer_path("bronze", "transactions"))
    bronze_n = bronze.count()

    with m.step("silver_standardise_dedupe_validate") as s:
        std = standardise(bronze).cache()
        dedup, dups = drop_exact_duplicates(std)
        checked = add_reject_reason(dedup, rules["product_code_regex"]).cache()
        dup_n = dups.count()
        # Duplicates are also kept (as evidence) in quarantine with their own reason.
        dups.withColumn("reject_reason", F.lit("EXACT_DUPLICATE")) \
            .write.mode("overwrite").parquet(cfg.layer_path("quarantine", "duplicates"))
        reasons = {r["reject_reason"] or "VALID": r["count"]
                   for r in checked.groupBy("reject_reason").count().collect()}
        s.update({"bronze_rows": bronze_n, "exact_duplicates_removed": dup_n, "by_reason": reasons})

    with m.step("silver_quarantine_and_returns") as s:
        rejected = checked.filter(F.col("reject_reason").isNotNull() & (F.col("reject_reason") != "RETURN"))
        rejected.write.mode("overwrite").partitionBy("reject_reason").parquet(cfg.layer_path("quarantine", "rejected"))
        returns = (checked.filter(F.col("reject_reason") == "RETURN")
                   .filter(F.col("stock_code").rlike(rules["product_code_regex"])))
        returns = returns.select("invoice", "invoice_ts", F.to_date("invoice_ts").alias("return_date"),
                                 "stock_code", F.abs("quantity").alias("return_qty"), "unit_price",
                                 "customer_id", "country")
        returns.write.mode("overwrite").parquet(cfg.layer_path("silver", "returns"))
        s.update({"quarantined_rows": rejected.count(), "return_lines": returns.count()})

    with m.step("silver_conform_sales") as s:
        valid = checked.filter(F.col("reject_reason").isNull())
        desc = canonical_descriptions(valid)
        cutoff = rules["stats_cutoff_date"]
        sku_median = (valid.filter(F.col("invoice_ts") < F.lit(cutoff))
                      .groupBy("stock_code").agg(F.expr("percentile_approx(quantity, 0.5)").alias("sku_median_qty")))
        sales = build_silver_sales(valid, desc, cfg.store_of_country(), sku_median,
                                   rules["outlier_min_qty"], rules["outlier_multiple_of_sku_median"])
        out = cfg.layer_path("silver", "sales")
        sales.write.mode("overwrite").partitionBy("store_id").parquet(out)
        sales = spark.read.parquet(out)
        # Headerless CSV copy for Apache Pig / Hadoop Streaming cross-checks
        (sales.select("invoice", F.date_format("sale_date", "yyyy-MM-dd").alias("sale_date"), "stock_code",
                      "category", "quantity", "unit_price", "revenue", "store_id", "is_bulk_outlier")
              .coalesce(4).write.mode("overwrite").option("header", False).csv(cfg.layer_path("silver", "sales_csv")))
        sku_dim = (sales.groupBy("stock_code").agg(F.first("description").alias("description"),
                                                    F.first("category").alias("category"),
                                                    F.min("sale_date").alias("sku_first_sale")))
        sku_dim.write.mode("overwrite").parquet(cfg.layer_path("silver", "sku_dim"))
        silver_n = sales.count()
        results = dq.check_silver(sales)
        q_n = checked.filter(F.col("reject_reason").isNotNull()).count()
        results += dq.check_reconciliation(bronze_n, silver_n, q_n, dup_n)
        dq.enforce(results)
        outliers = sales.filter("is_bulk_outlier = 1").count()
        s.update({"silver_rows": silver_n, "skus": sku_dim.count(), "bulk_outlier_lines": outliers, "dq": results})
        m.data["silver_rows"] = silver_n
    std.unpersist(); checked.unpersist()


def stage_gold(spark, cfg, m):
    fc = cfg["forecast"]
    H = fc["horizon_days"]
    sales = spark.read.parquet(cfg.layer_path("silver", "sales"))
    sku_dim = spark.read.parquet(cfg.layer_path("silver", "sku_dim")).select("stock_code", "category", "description")

    with m.step("gold_daily_grid") as s:
        cal = trading_calendar(spark, sales).cache()
        cal.write.mode("overwrite").parquet(cfg.layer_path("gold", "calendar"))
        daily = daily_store_sku(sales)
        grid = complete_grid(daily, cal, sku_dim)
        out = cfg.layer_path("gold", "daily_store_sku")
        grid.write.mode("overwrite").partitionBy("store_id").parquet(out)
        grid = spark.read.parquet(out)
        results = dq.check_gold(grid)
        dq.enforce(results)
        s.update({"grid_rows": grid.count(), "series": grid.select("store_id", "stock_code").distinct().count(),
                  "calendar_days": cal.count(), "open_days": cal.filter("is_open = 1").count(), "dq": results})

    with m.step("gold_series_profile") as s:
        # Demand classification (Syntetos-Boylan) on the period BEFORE the first backtest origin.
        first_origin = fc["backtest_origins"][0]
        hist = grid.filter((F.col("sale_date") <= F.lit(first_origin)) & (F.col("is_open") == 1))
        prof = hist.groupBy("store_id", "stock_code", "category").agg(
            F.count("*").alias("open_days"),
            F.sum((F.col("qty_demand") > 0).cast("int")).alias("sale_days"),
            F.sum("qty_demand").alias("total_units"),
            F.avg(F.when(F.col("qty_demand") > 0, F.col("qty_demand"))).alias("mean_nonzero"),
            F.stddev(F.when(F.col("qty_demand") > 0, F.col("qty_demand"))).alias("std_nonzero"),
            F.sum("revenue").alias("revenue"),
        )
        prof = (prof.withColumn("adi", F.col("open_days") / F.greatest(F.col("sale_days"), F.lit(1)))
                    .withColumn("cv2", F.pow(F.coalesce(F.col("std_nonzero") / F.col("mean_nonzero"), F.lit(0.0)), 2))
                    .withColumn("demand_class",
                                F.when(F.col("sale_days") < 2, "insufficient")
                                 .when((F.col("adi") < 1.32) & (F.col("cv2") < 0.49), "smooth")
                                 .when((F.col("adi") < 1.32), "erratic")
                                 .when(F.col("cv2") < 0.49, "intermittent")
                                 .otherwise("lumpy"))
                    .withColumn("is_modelled", (F.col("sale_days") >= fc["min_sale_days_for_model"]).cast("int")))
        prof.write.mode("overwrite").parquet(cfg.layer_path("gold", "series_profile"))
        prof = spark.read.parquet(cfg.layer_path("gold", "series_profile"))
        s.update({"series_profiled": prof.count(), "modelled_series": prof.filter("is_modelled = 1").count(),
                  "by_class": {r["demand_class"]: r["count"] for r in prof.groupBy("demand_class").count().collect()}})

    with m.step("gold_features") as s:
        keep = prof.filter("is_modelled = 1").select("store_id", "stock_code")
        g = grid.join(F.broadcast(keep), ["store_id", "stock_code"], "inner").withColumn("is_future", F.lit(0))
        # Append the next H days (unknown demand) so the operational forecast uses the
        # exact same feature code as the backtest.
        last_date = grid.agg(F.max("sale_date")).collect()[0][0]
        fut_cal = future_calendar(spark, last_date, H)
        series = g.select("store_id", "stock_code", "first_sale", "category", "description").distinct()
        fut = series.crossJoin(F.broadcast(fut_cal)).withColumn("is_future", F.lit(1))
        g = g.unionByName(fut, allowMissingColumns=True)
        feats = add_time_features(g, H)
        out = cfg.layer_path("gold", "features")
        feats.write.mode("overwrite").partitionBy("store_id").parquet(out)
        n = spark.read.parquet(out).count()
        s.update({"feature_rows": n, "horizon_days": H, "future_days_appended": H, "data_last_date": str(last_date)})


def stage_kpis(spark, cfg, m):
    """Spark SQL KPI views + export of small 'serving' tables for the dashboard."""
    serving = cfg.artifacts_dir() / "serving"
    serving.mkdir(parents=True, exist_ok=True)

    def export(df, name):
        df.coalesce(1).write.mode("overwrite").parquet(local_uri(serving / name))

    with m.step("kpi_sql_views") as s:
        spark.read.parquet(cfg.layer_path("silver", "sales")).createOrReplaceTempView("sales")
        spark.read.parquet(cfg.layer_path("silver", "returns")).createOrReplaceTempView("returns")
        spark.read.parquet(cfg.layer_path("gold", "daily_store_sku")).createOrReplaceTempView("daily")
        spark.read.parquet(cfg.layer_path("gold", "calendar")).createOrReplaceTempView("calendar")
        spark.read.parquet(cfg.layer_path("gold", "series_profile")).createOrReplaceTempView("profile")
        spark.read.parquet(cfg.layer_path("silver", "sku_dim")).createOrReplaceTempView("sku_dim")
        sql_dir = Path(__file__).resolve().parent / "sql"
        written = []
        for f in sorted(sql_dir.glob("*.sql")):
            df = spark.sql(f.read_text())
            export(df, f.stem)
            written.append(f.stem)
        s.update({"kpi_tables": written})

    with m.step("serving_exports") as s:
        # Daily store x category and store x SKU history (for trend charts) - small enough for pandas
        export(spark.sql("""SELECT store_id, category, sale_date, SUM(qty) qty, SUM(qty_demand) qty_demand,
                            ROUND(SUM(revenue),2) revenue FROM daily GROUP BY store_id, category, sale_date"""),
               "daily_store_category")
        export(spark.sql("SELECT * FROM daily WHERE sale_date >= DATE'2011-01-01'"), "daily_store_sku_recent")
        export(spark.table("profile"), "series_profile")
        export(spark.table("calendar"), "calendar")
        export(spark.table("sku_dim"), "sku_dim")
        # Features for the forecasting stage (local Parquet, read by pandas/LightGBM)
        feats = spark.read.parquet(cfg.layer_path("gold", "features"))
        feats.write.mode("overwrite").parquet(local_uri(cfg.artifacts_dir() / "features"))
        s.update({"serving_dir": str(serving)})

    with m.step("storage_benchmark") as s:
        s.update(benchmark_storage(spark, cfg))


def benchmark_storage(spark, cfg) -> dict:
    """Evidence for the Parquet + partitioning decision: same query on raw CSV vs partitioned Parquet."""
    res = {}
    q_csv = (spark.read.option("header", True).schema(RAW_SCHEMA).csv(cfg.layer_path("raw", cfg["source"]["file_name"]))
             .filter("Country IN ('Germany','France')").groupBy("StockCode").agg(F.count("*")))
    q_pq = (spark.read.parquet(cfg.layer_path("silver", "sales")).filter("store_id = 'EU'")
            .groupBy("stock_code").agg(F.count("*")))
    for name, q in [("csv_full_scan", q_csv), ("parquet_partition_pruned", q_pq)]:
        times = []
        for _ in range(3):
            t0 = time.time(); q.count(); times.append(time.time() - t0)
        res[name + "_sec"] = round(sorted(times)[1], 3)
    plan = q_pq._jdf.queryExecution().executedPlan().toString()
    res["parquet_plan_has_partition_filter"] = "PartitionFilters: [isnotnull(store_id" in plan
    out = cfg.artifacts_dir() / "benchmarks.json"
    out.write_text(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    art = cfg.artifacts_dir()
    logger = setup_logging(art / "logs")
    m = RunManifest(art / "runs", logger)
    m.data.update({"stage": args.stage, "storage_mode": cfg.storage_mode, "spark_master": cfg["spark"]["master"]})
    spark = get_spark(cfg, args.stage)
    stages = STAGES if args.stage == "all" else [args.stage]
    try:
        for st in stages:
            globals()[f"stage_{st}"](spark, cfg, m)
        path = m.finish("SUCCESS")
        logger.info("Pipeline SUCCESS. Manifest: %s", path)
    except Exception:
        path = m.finish("FAILED")
        logger.exception("Pipeline FAILED. Manifest: %s", path)
        sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
