"""Cross-checks between independent engines: MapReduce vs Spark, and Pig vs Spark SQL.

If two different engines produce the same numbers from the same data, the pipeline
logic is trustworthy. Results go to artifacts/crosscheck_*.json and the dashboard.

    python -m retail.crosscheck mapreduce     # needs artifacts/mapreduce_profile.tsv
    python -m retail.crosscheck pig           # needs artifacts/pig/store_month/part-*
"""
from __future__ import annotations

import glob
import json
import sys

import pandas as pd
from pyspark.sql import functions as F

from .config import load_config
from .spark_session import get_spark


def spark_raw_profile(spark, cfg) -> pd.DataFrame:
    """Same counters as mapreduce/mapper.py, computed by Spark on the bronze layer."""
    b = spark.read.parquet(cfg.layer_path("bronze", "transactions"))
    inv = F.trim("Invoice"); sku = F.upper(F.trim("StockCode"))
    q = F.col("Quantity").cast("double").cast("int"); p = F.col("Price").cast("double")
    reason = (F.when(inv.startswith("C"), "returns").when(inv.startswith("A"), "accounting_adjustment")
              .when(~sku.rlike(cfg["rules"]["product_code_regex"]), "non_product_code")
              .when(q <= 0, "non_positive_qty").when(p <= 0, "non_positive_price").otherwise("valid_lines"))
    b = b.withColumn("reason", reason).withColumn("country", F.trim("Country"))
    agg = b.groupBy("country").agg(
        F.count("*").alias("rows"),
        F.sum(F.when(F.trim(F.coalesce(F.col("`Customer ID`"), F.lit(""))) == "", 1).otherwise(0)).alias("missing_customer"),
        *[F.sum((F.col("reason") == r).cast("int")).alias(r) for r in
          ["returns", "accounting_adjustment", "non_product_code", "non_positive_qty", "non_positive_price", "valid_lines"]],
        F.sum(F.when(F.col("reason") == "valid_lines", q)).alias("valid_units"),
        F.sum(F.when(F.col("reason") == "valid_lines", F.round(q * p * 100))).cast("long").alias("valid_revenue_pence"),
    ).toPandas()
    return agg.melt(id_vars="country", var_name="metric", value_name="spark").fillna(0)


def check_mapreduce(cfg, path=None) -> dict:
    path = path or str(cfg.artifacts_dir() / "mapreduce_profile.tsv")
    mr = pd.read_csv(path, sep="\t", names=["country", "metric", "mapreduce"])
    spark = get_spark(cfg, "crosscheck-mr")
    try:
        sp = spark_raw_profile(spark, cfg)
    finally:
        spark.stop()
    m = sp.merge(mr, on=["country", "metric"], how="outer").fillna(0)
    m = m[~((m.spark == 0) & (m.mapreduce == 0))]
    m["diff"] = m["spark"].astype("int64") - m["mapreduce"].astype("int64")
    # revenue rounding can differ by a few pence per country
    tol = m.metric.eq("valid_revenue_pence") * 50
    m["match"] = m["diff"].abs() <= tol
    totals = m.groupby("metric")[["spark", "mapreduce"]].sum().astype("int64").to_dict("index")
    res = {"engines": "Hadoop Streaming MapReduce vs Spark (bronze)", "comparisons": int(len(m)),
           "mismatches": int((~m["match"]).sum()), "all_match": bool(m["match"].all()), "totals": totals}
    (cfg.artifacts_dir() / "crosscheck_mapreduce.json").write_text(json.dumps(res, indent=2))
    return res


def check_pig(cfg, pig_dir=None) -> dict:
    pig_dir = pig_dir or str(cfg.artifacts_dir() / "pig")
    files = glob.glob(f"{pig_dir}/store_month/part-*")
    pig = pd.concat([pd.read_csv(f, names=["store_id", "month", "revenue", "units", "lines"]) for f in files])
    sql = pd.read_parquet(cfg.artifacts_dir() / "serving" / "01_kpi_store_month")
    m = sql.merge(pig, on=["store_id", "month"], suffixes=("_spark", "_pig"), how="outer")
    m["rev_diff"] = (m["revenue_spark"] - m["revenue_pig"]).abs()
    m["units_diff"] = (m["units_spark"] - m["units_pig"]).abs()
    ok = (m["rev_diff"] <= 0.05) & (m["units_diff"] == 0)
    res = {"engines": "Apache Pig vs Spark SQL (store x month KPIs)", "rows_compared": int(len(m)),
           "mismatches": int((~ok).sum()), "all_match": bool(ok.all()),
           "total_revenue_spark": round(float(m["revenue_spark"].sum()), 2),
           "total_revenue_pig": round(float(m["revenue_pig"].sum()), 2)}
    (cfg.artifacts_dir() / "crosscheck_pig.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    cfg = load_config()
    which = sys.argv[1] if len(sys.argv) > 1 else "mapreduce"
    print(json.dumps(check_mapreduce(cfg) if which == "mapreduce" else check_pig(cfg), indent=2))
