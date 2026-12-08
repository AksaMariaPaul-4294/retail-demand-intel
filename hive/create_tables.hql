-- Optional (Unit 4: Hive). Registers the pipeline's HDFS Parquet layers as Hive
-- EXTERNAL tables, so the same data can be queried with HiveQL. Dropping these
-- tables never deletes data (EXTERNAL). Replace <you> with your HDFS user.
--   hive -f hive/create_tables.hql      (or paste into beeline / spark-sql)

CREATE DATABASE IF NOT EXISTS retail;
USE retail;

CREATE EXTERNAL TABLE IF NOT EXISTS silver_sales (
  invoice STRING, invoice_ts TIMESTAMP, sale_date DATE, stock_code STRING,
  description STRING, category STRING, quantity INT, unit_price DOUBLE,
  revenue DOUBLE, customer_id STRING, country STRING, is_bulk_outlier INT)
PARTITIONED BY (store_id STRING)
STORED AS PARQUET
LOCATION '/user/<you>/retail/silver/sales';
MSCK REPAIR TABLE silver_sales;          -- discovers store_id=UK/IE/EU/ROW partitions

CREATE EXTERNAL TABLE IF NOT EXISTS gold_daily_store_sku (
  stock_code STRING, sale_date DATE, first_sale DATE, is_open INT, is_holiday INT,
  qty BIGINT, qty_demand BIGINT, revenue DOUBLE, n_orders BIGINT, avg_price DOUBLE,
  category STRING, description STRING)
PARTITIONED BY (store_id STRING)
STORED AS PARQUET
LOCATION '/user/<you>/retail/gold/daily_store_sku';
MSCK REPAIR TABLE gold_daily_store_sku;

-- Example HiveQL with partition pruning: monthly revenue for the EU channel only
SELECT date_format(sale_date, 'yyyy-MM') AS month, ROUND(SUM(revenue), 2) AS revenue
FROM silver_sales WHERE store_id = 'EU'
GROUP BY date_format(sale_date, 'yyyy-MM') ORDER BY month;

-- Example view used by the replenishment team
CREATE VIEW IF NOT EXISTS v_weekly_units AS
SELECT store_id, stock_code, weekofyear(sale_date) AS wk, year(sale_date) AS yr, SUM(qty_demand) AS units
FROM gold_daily_store_sku WHERE is_open = 1
GROUP BY store_id, stock_code, weekofyear(sale_date), year(sale_date);
