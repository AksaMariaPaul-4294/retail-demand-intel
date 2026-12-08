/*
 * Apache Pig cross-check of the Spark KPI layer (Unit 4: Pig).
 *
 * Reads the cleaned silver sales CSV that the Spark pipeline wrote to HDFS and
 * independently recomputes (1) revenue/units/lines per store per month and
 * (2) the top 10 SKUs by revenue. scripts/crosscheck.py compares these numbers
 * with Spark SQL's 01_kpi_store_month and 04_kpi_abc_skus.
 *
 * Run (MapReduce mode on YARN):
 *   pig -x mapreduce -Dmapreduce.job.queuename=default \
 *       -param SILVER=/user/<you>/retail/silver/sales_csv \
 *       -param OUT=/user/<you>/retail/pig pig/store_month_kpis.pig
 * Run (local mode, no Hadoop):
 *   pig -x local -param SILVER=data/silver/sales_csv -param OUT=artifacts/pig pig/store_month_kpis.pig
 */

sales = LOAD '$SILVER' USING PigStorage(',') AS (
    invoice:chararray, sale_date:chararray, stock_code:chararray, category:chararray,
    quantity:int, unit_price:double, revenue:double, store_id:chararray, is_bulk_outlier:int);

-- Diagnostic operator: show the schema Pig inferred
DESCRIBE sales;

-- Row-level operators: derive the month and keep the needed columns
with_month = FOREACH sales GENERATE store_id, SUBSTRING(sale_date, 0, 7) AS month,
                                    stock_code, quantity, revenue;

-- (1) Store x month KPIs
by_store_month = GROUP with_month BY (store_id, month);
store_month = FOREACH by_store_month GENERATE
    FLATTEN(group) AS (store_id, month),
    ROUND_TO(SUM(with_month.revenue), 2) AS revenue,
    SUM(with_month.quantity)             AS units,
    COUNT(with_month)                    AS lines;
store_month_sorted = ORDER store_month BY store_id, month;

-- (2) Top 10 SKUs by revenue
by_sku = GROUP with_month BY stock_code;
sku_rev = FOREACH by_sku GENERATE group AS stock_code,
                                  ROUND_TO(SUM(with_month.revenue), 2) AS revenue,
                                  SUM(with_month.quantity) AS units;
sku_sorted = ORDER sku_rev BY revenue DESC;
top10 = LIMIT sku_sorted 10;

rmf $OUT/store_month
rmf $OUT/top10_skus
STORE store_month_sorted INTO '$OUT/store_month' USING PigStorage(',');
STORE top10 INTO '$OUT/top10_skus' USING PigStorage(',');
DUMP top10;
