"""Unit tests for the Spark transformations (bronze -> silver -> gold)."""
import datetime as dt

import pytest
from pyspark.sql import functions as F

from conftest import raw_rows
from retail.transforms import (
    add_reject_reason, add_time_features, canonical_descriptions, complete_grid, daily_store_sku,
    drop_exact_duplicates, flag_bulk_outliers, future_calendar, map_store, standardise, trading_calendar,
)

REGEX = "^[0-9]{5}[A-Z]{0,2}$"
ROW = ("536365", "85123A", "WHITE HANGING HEART", "6", "2010-12-01 08:26:00", "2.55", "17850.0", "United Kingdom")


def std(spark, rows):
    return standardise(raw_rows(spark, rows).withColumn("_row_hash", F.lit("x")))


def test_standardise_cleans_identifiers(spark):
    r = std(spark, [("536365", " 85123a ", "  WHITE   HEART ", "6", "2010-12-01 08:26:00", "2.55", "17850.0", " EIRE ")]).collect()[0]
    assert r.stock_code == "85123A"            # trimmed + upper-cased
    assert r.customer_id == "17850"            # float artefact removed
    assert r.country == "EIRE"
    assert r.description_raw == "WHITE HEART"  # whitespace collapsed
    assert r.quantity == 6 and abs(r.unit_price - 2.55) < 1e-9


def test_bad_values_become_null_not_crash(spark):
    r = std(spark, [("1", "85123A", "X", "abc", "not-a-date", "?", None, "UK")]).collect()[0]
    assert r.quantity is None and r.unit_price is None and r.invoice_ts is None


@pytest.mark.parametrize("row,reason", [
    (ROW, None),
    (("C536379", "85123A", "X", "-1", "2010-12-01 09:41:00", "2.55", "1", "United Kingdom"), "RETURN"),
    (("A563185", "B", "Adjust bad debt", "1", "2011-08-12 14:50:00", "11062.06", None, "United Kingdom"), "ACCOUNTING_ADJUSTMENT"),
    (("536370", "POST", "POSTAGE", "3", "2010-12-01 08:45:00", "18", "1", "France"), "NON_PRODUCT_CODE"),
    (("536371", "85123A", "X", "0", "2010-12-01 08:45:00", "2.55", "1", "France"), "NON_POSITIVE_QTY"),
    (("536372", "85123A", "X", "5", "2010-12-01 08:45:00", "0", "1", "France"), "NON_POSITIVE_PRICE"),
    (("536373", "85123A", "X", "x", "2010-12-01 08:45:00", "1", "1", "France"), "BAD_QUANTITY"),
    (("536374", "85123A", "X", "1", "garbage", "1", "1", "France"), "BAD_TIMESTAMP"),
])
def test_reject_reasons(spark, row, reason):
    r = add_reject_reason(std(spark, [row]), REGEX).collect()[0]
    assert r.reject_reason == reason


def test_exact_duplicates_removed_once(spark):
    df = std(spark, [ROW, ROW, ROW, ("536366",) + ROW[1:]])
    kept, dups = drop_exact_duplicates(df)
    assert kept.count() == 2 and dups.count() == 2


def test_duplicates_ignore_description_variants(spark):
    other_desc = ROW[:2] + ("WHITE HANGING HEART T-LIGHT",) + ROW[3:]
    kept, dups = drop_exact_duplicates(std(spark, [ROW, other_desc]))
    assert kept.count() == 1 and dups.count() == 1


def test_canonical_description_is_most_frequent(spark):
    rows = [ROW, ROW, ROW[:2] + ("OLD NAME",) + ROW[3:]]
    d = canonical_descriptions(std(spark, rows)).collect()[0]
    assert d.description == "WHITE HANGING HEART"


def test_store_mapping_and_default(spark):
    df = spark.createDataFrame([("United Kingdom",), ("EIRE",), ("Germany",), ("Japan",)], ["country"])
    out = {r.country: r.store_id for r in map_store(df, {"United Kingdom": "UK", "EIRE": "IE", "Germany": "EU"}).collect()}
    assert out == {"United Kingdom": "UK", "EIRE": "IE", "Germany": "EU", "Japan": "ROW"}


def test_bulk_outlier_needs_both_conditions(spark):
    df = spark.createDataFrame([("A", 2000), ("A", 50), ("B", 1500)], ["stock_code", "quantity"])
    med = spark.createDataFrame([("A", 12), ("B", 400)], ["stock_code", "sku_median_qty"])
    out = {(r.stock_code, r.quantity): r.is_bulk_outlier for r in flag_bulk_outliers(df, med, 1000, 10).collect()}
    assert out[("A", 2000)] == 1        # >= 1000 and >= 10 x 12
    assert out[("A", 50)] == 0
    assert out[("B", 1500)] == 0        # >= 1000 but < 10 x 400 (normal for this SKU)


def _sales(spark, rows):
    return spark.createDataFrame(
        [(s, k, dt.date.fromisoformat(d), q, q * 1.0, f"inv{i}", 0) for i, (s, k, d, q) in enumerate(rows)],
        ["store_id", "stock_code", "sale_date", "quantity", "revenue", "invoice", "is_bulk_outlier"])


def test_grid_fills_missing_days_from_first_sale_only(spark):
    sales = _sales(spark, [("UK", "A", "2011-01-03", 5), ("UK", "A", "2011-01-06", 2),
                           ("UK", "B", "2011-01-05", 1)])
    cal = trading_calendar(spark, sales)
    grid = complete_grid(daily_store_sku(sales), cal,
                         spark.createDataFrame([("A", "c", "d"), ("B", "c", "d")], ["stock_code", "category", "description"]))
    a = {r.sale_date.isoformat(): r.qty for r in grid.filter("stock_code = 'A'").collect()}
    assert a == {"2011-01-03": 5, "2011-01-04": 0, "2011-01-05": 0, "2011-01-06": 2}
    b = [r.sale_date.isoformat() for r in grid.filter("stock_code = 'B'").collect()]
    assert min(b) == "2011-01-05"       # no rows before the SKU existed (cold start is explicit)
    assert grid.groupBy("store_id", "stock_code", "sale_date").count().filter("count > 1").count() == 0


def test_calendar_marks_days_without_any_sale_closed(spark):
    sales = _sales(spark, [("UK", "A", "2011-01-03", 1), ("UK", "A", "2011-01-05", 1)])
    cal = {r.sale_date.isoformat(): r.is_open for r in trading_calendar(spark, sales).collect()}
    assert cal == {"2011-01-03": 1, "2011-01-04": 0, "2011-01-05": 1}


def test_time_features_do_not_leak(spark):
    """lag_14 at day t must equal demand at t-14; rolling windows must end at t-14."""
    days = [dt.date(2011, 1, 1) + dt.timedelta(days=i) for i in range(60)]
    df = spark.createDataFrame([("UK", "A", d, i, days[0]) for i, d in enumerate(days)],
                               ["store_id", "stock_code", "sale_date", "qty_demand", "first_sale"])
    df = df.withColumn("avg_price", F.lit(1.0))
    f = {r.sale_date: r for r in add_time_features(df, 14).collect()}
    r = f[days[40]]
    assert r.lag_14 == 26                      # value 14 days earlier
    assert r.roll_mean_7 == sum(range(20, 27)) / 7   # days t-20 .. t-14
    assert r.roll_max_28 == 26                 # nothing newer than t-14 is visible
    assert f[days[5]].lag_14 is None


def test_future_calendar_known_schedule(spark):
    fc = {r.sale_date.isoformat(): r.is_open for r in future_calendar(spark, "2011-12-09", 16).collect()}
    assert fc["2011-12-10"] == 0               # Saturday
    assert fc["2011-12-12"] == 1               # Monday
    assert fc["2011-12-24"] == 0               # Christmas closure
    assert len(fc) == 16
