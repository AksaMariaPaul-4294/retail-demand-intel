-- KPI: ABC classification of SKUs by revenue share (A = top 80% of revenue, B = next 15%, C = rest)
WITH rev AS (
  SELECT stock_code, ROUND(SUM(revenue), 2) AS revenue, SUM(quantity) AS units
  FROM sales GROUP BY stock_code
),
ranked AS (
  SELECT r.*, SUM(revenue) OVER (ORDER BY revenue DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
              / SUM(revenue) OVER () AS cum_share,
         ROW_NUMBER() OVER (ORDER BY revenue DESC) AS revenue_rank
  FROM rev r
)
SELECT k.stock_code, d.description, d.category, k.revenue, k.units, k.revenue_rank,
       ROUND(k.cum_share, 4) AS cum_share,
       CASE WHEN k.cum_share <= 0.80 THEN 'A' WHEN k.cum_share <= 0.95 THEN 'B' ELSE 'C' END AS abc_class
FROM ranked k JOIN sku_dim d ON k.stock_code = d.stock_code
ORDER BY k.revenue_rank
