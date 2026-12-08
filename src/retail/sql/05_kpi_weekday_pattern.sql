-- Diagnostic: average daily units by weekday and store (open days only)
SELECT d.store_id, date_format(d.sale_date, 'E') AS weekday, dayofweek(d.sale_date) AS dow,
       ROUND(SUM(d.qty_demand) / COUNT(DISTINCT d.sale_date), 1) AS avg_daily_units
FROM daily d
WHERE d.is_open = 1
GROUP BY d.store_id, date_format(d.sale_date, 'E'), dayofweek(d.sale_date)
ORDER BY d.store_id, dow
