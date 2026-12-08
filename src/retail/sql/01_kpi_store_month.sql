-- KPI: revenue, units, orders, customers and average order value per store per month
SELECT store_id,
       date_format(sale_date, 'yyyy-MM')               AS month,
       ROUND(SUM(revenue), 2)                          AS revenue,
       SUM(quantity)                                   AS units,
       COUNT(DISTINCT invoice)                         AS orders,
       COUNT(DISTINCT customer_id)                     AS customers,
       ROUND(SUM(revenue) / COUNT(DISTINCT invoice), 2) AS avg_order_value,
       COUNT(DISTINCT stock_code)                      AS active_skus
FROM sales
GROUP BY store_id, date_format(sale_date, 'yyyy-MM')
ORDER BY store_id, month
