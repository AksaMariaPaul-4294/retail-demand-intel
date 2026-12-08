"""Hadoop Streaming mapper/reducer, tested with Unix pipes (map -> sort -> reduce)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LINES = """536365,85123A,"WHITE HANGING HEART, T-LIGHT HOLDER",6,2010-12-01 08:26:00,2.55,17850.0,United Kingdom
536365,85123A,"WHITE HANGING HEART, T-LIGHT HOLDER",6,2010-12-01 08:26:00,2.55,17850.0,United Kingdom
C536379,D,Discount,-1,2010-12-01 09:41:00,27.5,14527.0,United Kingdom
536370,POST,POSTAGE,3,2010-12-01 08:45:00,18.0,12583.0,France
536371,22423,REGENCY CAKESTAND 3 TIER,0,2010-12-01 08:45:00,12.75,,France
"""


def run_mr(text):
    m = subprocess.run([sys.executable, str(ROOT / "mapreduce" / "mapper.py")], input=text, capture_output=True, text=True, check=True)
    s = "".join(sorted(m.stdout.splitlines(keepends=True)))
    r = subprocess.run([sys.executable, str(ROOT / "mapreduce" / "reducer.py")], input=s, capture_output=True, text=True, check=True)
    return {(c, k): int(v) for c, k, v in (l.split("\t") for l in r.stdout.strip().splitlines())}


def test_mapreduce_profile_counts():
    out = run_mr(LINES)
    assert out[("United Kingdom", "rows")] == 3
    assert out[("United Kingdom", "valid_lines")] == 2           # duplicates counted raw (dedup is Spark's job)
    assert out[("United Kingdom", "valid_units")] == 12
    assert out[("United Kingdom", "valid_revenue_pence")] == 2 * 6 * 255
    assert out[("United Kingdom", "returns")] == 1
    assert out[("France", "non_product_code")] == 1
    assert out[("France", "non_positive_qty")] == 1
    assert out[("France", "missing_customer")] == 1


def test_quoted_commas_do_not_break_parsing():
    out = run_mr(LINES.splitlines()[0] + "\n")
    assert ("__BAD__", "malformed_rows") not in out
