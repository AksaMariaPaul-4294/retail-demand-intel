"""Data-quality checks run inside the pipeline. Critical failures stop the run.

Each check returns a dict that is stored in the run manifest and shown on the
dashboard's 'Data & model health' page.
"""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class DataQualityError(RuntimeError):
    pass


def _check(name: str, passed: bool, value, threshold, critical: bool) -> dict:
    return {"check": name, "passed": bool(passed), "value": value,
            "threshold": threshold, "critical": critical}


def check_raw_contract(df: DataFrame, expected_cols: list[str]) -> list[dict]:
    missing = [c for c in expected_cols if c not in df.columns]
    corrupt = df.filter(F.col("_corrupt_record").isNotNull()).count() if "_corrupt_record" in df.columns else 0
    n = df.count()
    return [
        _check("raw_has_expected_columns", not missing, missing, "[]", True),
        _check("raw_not_empty", n > 0, n, "> 0", True),
        _check("raw_corrupt_rows", corrupt == 0, corrupt, "0", False),
    ]


def check_silver(sales: DataFrame) -> list[dict]:
    agg = sales.agg(
        F.count("*").alias("n"),
        F.sum(F.col("invoice").isNull().cast("int")).alias("null_invoice"),
        F.sum(F.col("stock_code").isNull().cast("int")).alias("null_sku"),
        F.sum((F.col("quantity") <= 0).cast("int")).alias("non_pos_qty"),
        F.sum((F.col("unit_price") <= 0).cast("int")).alias("non_pos_price"),
        F.sum(F.col("store_id").isNull().cast("int")).alias("null_store"),
        F.countDistinct("store_id").alias("n_stores"),
    ).collect()[0]
    from .transforms import DUP_KEYS
    dup = (sales.groupBy(*DUP_KEYS)
                .count().filter("count > 1").count())
    return [
        _check("silver_not_empty", agg.n > 0, agg.n, "> 0", True),
        _check("silver_no_null_keys", agg.null_invoice + agg.null_sku == 0, agg.null_invoice + agg.null_sku, "0", True),
        _check("silver_positive_quantity", agg.non_pos_qty == 0, agg.non_pos_qty, "0", True),
        _check("silver_positive_price", agg.non_pos_price == 0, agg.non_pos_price, "0", True),
        _check("silver_store_assigned", agg.null_store == 0, agg.null_store, "0", True),
        _check("silver_no_exact_duplicates", dup == 0, dup, "0", True),
        _check("silver_expected_store_count", agg.n_stores == 4, agg.n_stores, "4", False),
    ]


def check_gold(grid: DataFrame) -> list[dict]:
    dup = grid.groupBy("store_id", "stock_code", "sale_date").count().filter("count > 1").count()
    neg = grid.filter((F.col("qty") < 0) | (F.col("qty_demand") < 0)).count()
    closed_sales = grid.filter((F.col("is_open") == 0) & (F.col("qty") > 0)).count()
    demand_gt_qty = grid.filter(F.col("qty_demand") > F.col("qty")).count()
    return [
        _check("gold_unique_store_sku_day", dup == 0, dup, "0", True),
        _check("gold_non_negative_qty", neg == 0, neg, "0", True),
        _check("gold_no_sales_on_closed_days", closed_sales == 0, closed_sales, "0", True),
        _check("gold_demand_le_qty", demand_gt_qty == 0, demand_gt_qty, "0", True),
    ]


def check_reconciliation(bronze_n: int, silver_n: int, quarantine_n: int, dup_n: int) -> list[dict]:
    """Every bronze row must end up in exactly one place: silver, quarantine or duplicates."""
    total = silver_n + quarantine_n + dup_n
    return [_check("row_reconciliation_bronze_eq_silver_plus_rejected", total == bronze_n,
                   {"bronze": bronze_n, "silver": silver_n, "quarantine": quarantine_n,
                    "duplicates": dup_n}, "silver+quarantine+duplicates == bronze", True)]


def enforce(results: list[dict]) -> None:
    failed = [r for r in results if r["critical"] and not r["passed"]]
    if failed:
        raise DataQualityError("Critical data-quality checks failed: " +
                               ", ".join(f"{r['check']}={r['value']}" for r in failed))
