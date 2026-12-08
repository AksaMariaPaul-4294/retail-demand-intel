-- Cold-start context: how many SKUs are launched per month (first ever sale)
SELECT date_format(sku_first_sale, 'yyyy-MM') AS month, category, COUNT(*) AS new_skus
FROM sku_dim GROUP BY date_format(sku_first_sale, 'yyyy-MM'), category ORDER BY month, category
