import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master("local[2]").appName("tests")
         .config("spark.sql.shuffle.partitions", 2).config("spark.ui.enabled", "false")
         .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def raw_rows(spark, rows):
    """Build a raw-contract DataFrame from tuples of the 8 source columns (all strings)."""
    from retail.schemas import RAW_COLUMNS
    schema = ", ".join(f"`{c}` string" for c in RAW_COLUMNS)
    return spark.createDataFrame(rows, schema)


needs_artifacts = pytest.mark.skipif(not (ARTIFACTS / "inventory" / "recommendations.parquet").exists(),
                                     reason="run scripts/run_all.sh first to create artifacts")
