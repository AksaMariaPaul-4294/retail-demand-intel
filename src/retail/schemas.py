"""Data contracts: the schema each layer must satisfy.

The raw CSV is read with an explicit schema (no inference), so a changed
source file fails loudly instead of silently producing wrong types.
"""
from pyspark.sql.types import (
    DateType, DoubleType, IntegerType, LongType, StringType, StructField,
    StructType, TimestampType,
)

# Raw source contract (column names exactly as in UCI Online Retail II).
RAW_SCHEMA = StructType([
    StructField("Invoice", StringType(), True),
    StructField("StockCode", StringType(), True),
    StructField("Description", StringType(), True),
    StructField("Quantity", StringType(), True),     # read as string -> validated cast
    StructField("InvoiceDate", StringType(), True),
    StructField("Price", StringType(), True),
    StructField("Customer ID", StringType(), True),
    StructField("Country", StringType(), True),
    StructField("_corrupt_record", StringType(), True),
])
RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
               "InvoiceDate", "Price", "Customer ID", "Country"]

SILVER_SALES_SCHEMA = StructType([
    StructField("invoice", StringType(), False),
    StructField("invoice_ts", TimestampType(), False),
    StructField("sale_date", DateType(), False),
    StructField("stock_code", StringType(), False),
    StructField("description", StringType(), True),
    StructField("category", StringType(), False),
    StructField("quantity", IntegerType(), False),
    StructField("unit_price", DoubleType(), False),
    StructField("revenue", DoubleType(), False),
    StructField("customer_id", StringType(), True),
    StructField("country", StringType(), False),
    StructField("store_id", StringType(), False),
    StructField("is_bulk_outlier", IntegerType(), False),
])

GOLD_DAILY_KEYS = ["store_id", "stock_code", "sale_date"]

# Columns required by the dashboard / models from gold daily table
GOLD_DAILY_REQUIRED = {
    "store_id": "string", "stock_code": "string", "sale_date": "date",
    "qty": "bigint", "qty_demand": "bigint", "revenue": "double",
    "is_open": "int", "category": "string",
}

LONG = LongType
