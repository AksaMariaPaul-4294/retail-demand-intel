-- KPI: revenue and units by category per month (seasonality by category)
SELECT category,
       date_format(sale_date, 'yyyy-MM') AS month,
       ROUND(SUM(revenue), 2)            AS revenue,
       SUM(quantity)                     AS units
FROM sales
GROUP BY category, date_format(sale_date, 'yyyy-MM')
ORDER BY category, month
