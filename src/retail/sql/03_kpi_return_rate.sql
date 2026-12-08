-- KPI: return rate (returned units / sold units) by category and store
WITH sold AS (
  SELECT stock_code, store_id, SUM(quantity) AS sold_units FROM sales GROUP BY stock_code, store_id
),
ret AS (
  SELECT r.stock_code,
         CASE WHEN r.country = 'United Kingdom' THEN 'UK' WHEN r.country = 'EIRE' THEN 'IE'
              WHEN r.country IN ('Germany','France','Netherlands','Spain','Switzerland','Belgium','Portugal',
                                 'Italy','Sweden','Denmark','Austria','Finland','Norway','Poland','Greece',
                                 'Cyprus','Lithuania','Iceland','Malta','Czech Republic','Channel Islands',
                                 'European Community') THEN 'EU' ELSE 'ROW' END AS store_id,
         SUM(r.return_qty) AS returned_units
  FROM returns r GROUP BY 1, 2
)
SELECT d.category, s.store_id,
       SUM(s.sold_units)                                         AS sold_units,
       COALESCE(SUM(r.returned_units), 0)                        AS returned_units,
       ROUND(COALESCE(SUM(r.returned_units), 0) / SUM(s.sold_units), 4) AS return_rate
FROM sold s
JOIN sku_dim d ON s.stock_code = d.stock_code
LEFT JOIN ret r ON s.stock_code = r.stock_code AND s.store_id = r.store_id
GROUP BY d.category, s.store_id
ORDER BY return_rate DESC
