"""Data-quality checks and derived reference data."""
import datetime as dt

import pytest

from retail import quality as dq
from retail.reference import UK_BANK_HOLIDAYS, categorise, category_case_sql


def _silver(spark, rows):
    cols = ["invoice", "stock_code", "quantity", "unit_price", "invoice_ts", "customer_id", "store_id"]
    return spark.createDataFrame(rows, cols)


def test_silver_checks_pass_on_clean_data(spark):
    ts = dt.datetime(2011, 1, 1, 10)
    df = _silver(spark, [("1", "A", 1, 1.0, ts, "c", "UK"), ("2", "A", 2, 1.0, ts, "c", "EU"),
                         ("3", "B", 1, 2.0, ts, None, "IE"), ("4", "B", 1, 2.0, ts, None, "ROW")])
    res = dq.check_silver(df)
    assert all(r["passed"] for r in res)
    dq.enforce(res)


def test_silver_checks_catch_problems(spark):
    ts = dt.datetime(2011, 1, 1, 10)
    df = _silver(spark, [("1", "A", -1, 1.0, ts, "c", "UK"), ("1", "A", -1, 1.0, ts, "c", "UK"),
                         ("2", "A", 2, 0.0, ts, "c", None)])
    res = {r["check"]: r for r in dq.check_silver(df)}
    assert not res["silver_positive_quantity"]["passed"]
    assert not res["silver_positive_price"]["passed"]
    assert not res["silver_store_assigned"]["passed"]
    assert not res["silver_no_exact_duplicates"]["passed"]
    with pytest.raises(dq.DataQualityError):
        dq.enforce(list(res.values()))


def test_reconciliation_detects_lost_rows():
    assert dq.check_reconciliation(100, 90, 6, 4)[0]["passed"]
    assert not dq.check_reconciliation(100, 90, 5, 4)[0]["passed"]


def test_non_critical_failure_does_not_stop_run():
    dq.enforce([{"check": "x", "passed": False, "critical": False, "value": 1}])


@pytest.mark.parametrize("desc,cat", [
    ("PAPER CHAIN KIT 50'S CHRISTMAS", "Seasonal & Christmas"),
    ("WHITE HANGING HEART T-LIGHT HOLDER", "Home Decor & Lighting"),
    ("JUMBO BAG RED RETROSPOT", "Bags & Storage"),
    ("REGENCY CAKESTAND 3 TIER", "Kitchen & Dining"),
    ("RED RETROSPOT STRING BAG", "Bags & Storage"),     # 'STRING' must not match 'RING'
    ("SPACEBOY LUNCH BOX", "Kitchen & Dining"),
    ("XYZ UNKNOWN THING", "Other"),
    (None, "Other"),
])
def test_categorise(desc, cat):
    assert categorise(desc) == cat


def test_python_and_spark_sql_categories_agree(spark):
    descs = ["PAPER CHAIN KIT 50'S CHRISTMAS", "JUMBO BAG RED RETROSPOT", "RED RETROSPOT STRING BAG",
             "ASSORTED COLOUR BIRD ORNAMENT", "PACK OF 72 RETROSPOT CAKE CASES", "SET OF 3 CAKE TINS PANTRY DESIGN",
             "HOT WATER BOTTLE KEEP CALM", "GIN AND TONIC DIET METAL SIGN", "SKULL DESIGN TV DINNER TRAY"]
    df = spark.createDataFrame([(d,) for d in descs], ["description"])
    got = {r.description: r.c for r in df.selectExpr("description", f"{category_case_sql()} AS c").collect()}
    assert got == {d: categorise(d) for d in descs}


def test_holidays_are_valid_dates():
    for h in UK_BANK_HOLIDAYS:
        dt.date.fromisoformat(h)
    assert "2011-04-29" in UK_BANK_HOLIDAYS     # Royal Wedding
