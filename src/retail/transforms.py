"""Pure DataFrame -> DataFrame transformations (unit-tested in tests/).

Bronze -> Silver: validate, quarantine, standardise, de-duplicate, flag outliers.
Silver -> Gold:   daily store-SKU grid with closed-day handling and features.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .reference import UK_BANK_HOLIDAYS, category_case_sql

NON_PRODUCT = "NON_PRODUCT_CODE"
# A duplicate = same invoice line content. Description is NOT part of the key: the source
# sometimes repeats a line with a slightly different description text.
DUP_KEYS = ["invoice", "stock_code", "quantity", "unit_price", "invoice_ts", "customer_id"]

# ---------------------------------------------------------------------------
# Bronze -> Silver
# ---------------------------------------------------------------------------

def standardise(df: DataFrame) -> DataFrame:
    """Rename to snake_case, trim/upper-case identifiers, cast types safely.

    Inconsistent identifiers handled here:
      * stock codes: '85123a' vs '85123A', stray spaces -> trimmed, upper-case
      * country: trimmed; EIRE kept as source value, store mapping done later
      * Customer ID: '13085.0' -> '13085'
    try_cast returns NULL instead of failing, so bad values reach quarantine.
    """
    return (
        df.select(
            F.trim(F.col("Invoice")).alias("invoice"),
            F.upper(F.trim(F.col("StockCode"))).alias("stock_code"),
            F.trim(F.regexp_replace(F.col("Description"), r"\s+", " ")).alias("description_raw"),
            F.expr("try_cast(Quantity AS INT)").alias("quantity"),
            F.expr("try_to_timestamp(InvoiceDate)").alias("invoice_ts"),
            F.expr("try_cast(Price AS DOUBLE)").alias("unit_price"),
            F.regexp_replace(F.trim(F.col("`Customer ID`")), r"\.0$", "").alias("customer_id"),
            F.trim(F.col("Country")).alias("country"),
            *[c for c in ["_ingest_file", "_ingest_ts", "_row_hash"] if c in df.columns],
        )
    )


def add_reject_reason(df: DataFrame, product_regex: str) -> DataFrame:
    """Attach the FIRST failing validation rule as reject_reason (NULL = valid sale line).

    Cancellations ('C' invoices) are not errors: they become the returns table.
    """
    reason = (
        F.when(F.col("invoice").isNull() | F.col("stock_code").isNull(), F.lit("MISSING_KEY"))
        .when(F.col("invoice_ts").isNull(), F.lit("BAD_TIMESTAMP"))
        .when(F.col("quantity").isNull(), F.lit("BAD_QUANTITY"))
        .when(F.col("unit_price").isNull(), F.lit("BAD_PRICE"))
        .when(F.col("invoice").startswith("C"), F.lit("RETURN"))
        .when(F.col("invoice").startswith("A"), F.lit("ACCOUNTING_ADJUSTMENT"))
        .when(~F.col("stock_code").rlike(product_regex), F.lit(NON_PRODUCT))
        .when(F.col("quantity") <= 0, F.lit("NON_POSITIVE_QTY"))
        .when(F.col("unit_price") <= 0, F.lit("NON_POSITIVE_PRICE"))
    )
    return df.withColumn("reject_reason", reason)


def drop_exact_duplicates(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Exact duplicate lines (same invoice, SKU, qty, price, timestamp, customer).

    Returns (deduplicated, duplicates_removed). The first copy is kept.
    """
    w = Window.partitionBy(*DUP_KEYS).orderBy(F.col("_row_hash") if "_row_hash" in df.columns else F.lit(1))
    ranked = df.withColumn("_dup_rank", F.row_number().over(w))
    return (ranked.filter("_dup_rank = 1").drop("_dup_rank"),
            ranked.filter("_dup_rank > 1").drop("_dup_rank"))


def canonical_descriptions(df: DataFrame) -> DataFrame:
    """One description per SKU = the most frequent one (648 SKUs have several)."""
    counts = (df.filter(F.col("description_raw").isNotNull() & (F.length("description_raw") > 0))
                .groupBy("stock_code", "description_raw").count())
    w = Window.partitionBy("stock_code").orderBy(F.desc("count"), F.asc("description_raw"))
    return (counts.withColumn("r", F.row_number().over(w)).filter("r = 1")
                  .select("stock_code", F.col("description_raw").alias("description")))


def map_store(df: DataFrame, country_to_store: dict) -> DataFrame:
    mapping = F.create_map([F.lit(x) for kv in country_to_store.items() for x in kv])
    return df.withColumn("store_id", F.coalesce(mapping[F.col("country")], F.lit("ROW")))


def flag_bulk_outliers(df: DataFrame, sku_median: DataFrame, min_qty: int, multiple: float) -> DataFrame:
    """A line is a bulk/anomalous order if qty >= min_qty AND qty >= multiple x SKU median line qty.

    sku_median must be computed on the training period only (no future leakage).
    Flagged lines stay in revenue KPIs but are excluded from the demand signal.
    """
    j = df.join(F.broadcast(sku_median), "stock_code", "left")
    return j.withColumn(
        "is_bulk_outlier",
        F.when((F.col("quantity") >= min_qty) &
               (F.col("quantity") >= F.coalesce(F.col("sku_median_qty"), F.lit(1)) * multiple), 1).otherwise(0)
    ).drop("sku_median_qty")


def build_silver_sales(valid: DataFrame, descriptions: DataFrame, country_to_store: dict,
                       sku_median: DataFrame, min_qty: int, multiple: float) -> DataFrame:
    out = (valid.join(F.broadcast(descriptions), "stock_code", "left")
                .withColumn("description", F.coalesce("description", "description_raw"))
                .withColumn("category", F.expr(category_case_sql("description")))
                .withColumn("sale_date", F.to_date("invoice_ts"))
                .withColumn("revenue", F.round(F.col("quantity") * F.col("unit_price"), 2)))
    out = map_store(out, country_to_store)
    out = flag_bulk_outliers(out, sku_median, min_qty, multiple)
    return out.select("invoice", "invoice_ts", "sale_date", "stock_code", "description", "category",
                      "quantity", "unit_price", "revenue", "customer_id", "country", "store_id",
                      "is_bulk_outlier")


# ---------------------------------------------------------------------------
# Silver -> Gold
# ---------------------------------------------------------------------------

def trading_calendar(spark, sales: DataFrame) -> DataFrame:
    """Full date range with is_open (any invoice that day, whole business) and holiday flags.

    The shop is an online business that does not trade on Saturdays and closes over
    Christmas: those days are 'closed' (demand unobservable), NOT zero demand.
    """
    bounds = sales.agg(F.min("sale_date").alias("d0"), F.max("sale_date").alias("d1")).collect()[0]
    cal = spark.sql(f"SELECT explode(sequence(DATE'{bounds.d0}', DATE'{bounds.d1}', INTERVAL 1 DAY)) AS sale_date")
    open_days = sales.select("sale_date").distinct().withColumn("is_open", F.lit(1))
    hol = spark.createDataFrame([(h,) for h in UK_BANK_HOLIDAYS], ["h"]).select(F.to_date("h").alias("sale_date"))
    hol = hol.withColumn("is_holiday", F.lit(1))
    return (cal.join(open_days, "sale_date", "left").join(hol, "sale_date", "left")
               .fillna({"is_open": 0, "is_holiday": 0}))


def future_calendar(spark, last_date, horizon: int) -> DataFrame:
    """Next `horizon` days after the data ends, with the KNOWN trading schedule.

    Schedule observed in 2009-2011: closed on Saturdays, on bank holidays and from
    24 Dec to 3 Jan. Future demand is unknown (qty NULL) - these rows only carry
    features, which are all lagged >= horizon days, so they can be computed today.
    """
    hol = ", ".join(f"DATE'{h}'" for h in UK_BANK_HOLIDAYS)
    return spark.sql(f"""
        SELECT d AS sale_date,
               CASE WHEN dayofweek(d) = 7 OR d IN ({hol})
                         OR (month(d) = 12 AND day(d) >= 24) OR (month(d) = 1 AND day(d) <= 3)
                    THEN 0 ELSE 1 END AS is_open,
               CASE WHEN d IN ({hol}) THEN 1 ELSE 0 END AS is_holiday
        FROM (SELECT explode(sequence(date_add(DATE'{last_date}', 1),
                                      date_add(DATE'{last_date}', {horizon}), INTERVAL 1 DAY)) AS d)""")


def daily_store_sku(sales: DataFrame) -> DataFrame:
    """Aggregate transaction lines to one row per store x SKU x day."""
    return (sales.groupBy("store_id", "stock_code", "sale_date").agg(
        F.sum("quantity").cast("bigint").alias("qty"),
        F.sum(F.when(F.col("is_bulk_outlier") == 0, F.col("quantity")).otherwise(0)).cast("bigint").alias("qty_demand"),
        F.round(F.sum("revenue"), 2).alias("revenue"),
        F.countDistinct("invoice").alias("n_orders"),
        F.round(F.sum("revenue") / F.sum("quantity"), 4).alias("avg_price"),
    ))


def complete_grid(daily: DataFrame, calendar: DataFrame, sku_dim: DataFrame) -> DataFrame:
    """Fill missing dates with zero sales for every store-SKU from its first sale onwards.

    Before a series' first sale the SKU did not exist in that store -> no rows (this is
    what makes cold-start explicit). Closed days keep qty=0 but is_open=0.
    """
    first = daily.groupBy("store_id", "stock_code").agg(F.min("sale_date").alias("first_sale"))
    grid = (first.crossJoin(F.broadcast(calendar))
                 .filter(F.col("sale_date") >= F.col("first_sale")))
    out = (grid.join(daily, ["store_id", "stock_code", "sale_date"], "left")
               .fillna({"qty": 0, "qty_demand": 0, "revenue": 0.0, "n_orders": 0})
               .join(F.broadcast(sku_dim), "stock_code", "left"))
    return out


def add_time_features(grid: DataFrame, horizon: int = 14) -> DataFrame:
    """Lag / rolling features that are ALL known at the forecast origin.

    For any target day t inside a horizon of H days after origin, every feature only
    uses data up to t - H  <= origin. Lags are multiples of 7 so the weekday aligns.
    """
    H = horizon
    w = Window.partitionBy("store_id", "stock_code").orderBy("sale_date")
    y = F.col("qty_demand").cast("double")

    def roll(n):  # rows from t-H-n+1 .. t-H
        return w.rowsBetween(-(H + n - 1), -H)

    out = grid
    for lag in (H, H + 7, H + 14, H + 21, H + 28, 364):
        out = out.withColumn(f"lag_{lag}", F.lag(y, lag).over(w))
    out = (out
           .withColumn("roll_mean_7", F.avg(y).over(roll(7)))
           .withColumn("roll_mean_28", F.avg(y).over(roll(28)))
           .withColumn("roll_mean_91", F.avg(y).over(roll(91)))
           .withColumn("roll_std_28", F.stddev(y).over(roll(28)))
           .withColumn("roll_max_28", F.max(y).over(roll(28)))
           .withColumn("nonzero_frac_28", F.avg((y > 0).cast("double")).over(roll(28)))
           .withColumn("price_ref_28", F.expr("percentile_approx(avg_price, 0.5)").over(roll(28)))
           .withColumn("series_age_days", F.datediff("sale_date", "first_sale"))
           .withColumn("dow", F.dayofweek("sale_date"))
           .withColumn("month", F.month("sale_date"))
           .withColumn("week_of_year", F.weekofyear("sale_date"))
           .withColumn("day_of_month", F.dayofmonth("sale_date"))
           .withColumn("days_to_xmas",
                       F.datediff(F.make_date(F.year("sale_date"), F.lit(12), F.lit(25)), "sale_date"))
           )
    # Store-level demand momentum (all SKUs), also lagged by H
    return out
