-- Diagnostic (descriptive only): unit uplift on 'discount days' = day's avg price < 90% of the SKU's
-- median price in that store. DERIVED proxy for promotions (dataset has no promo flag); NOT used as a
-- model feature because the realised price is only known after the sale (leakage).
WITH ref AS (
  SELECT store_id, stock_code, percentile_approx(avg_price, 0.5) AS ref_price
  FROM daily WHERE qty > 0 GROUP BY store_id, stock_code
),
tagged AS (
  SELECT d.store_id, d.category, d.qty_demand,
         CASE WHEN d.avg_price < 0.9 * r.ref_price THEN 'discount_day' ELSE 'normal_day' END AS day_type
  FROM daily d JOIN ref r ON d.store_id = r.store_id AND d.stock_code = r.stock_code
  WHERE d.qty > 0
)
SELECT category, day_type, COUNT(*) AS sku_days, ROUND(AVG(qty_demand), 2) AS avg_units_when_sold
FROM tagged GROUP BY category, day_type ORDER BY category, day_type
