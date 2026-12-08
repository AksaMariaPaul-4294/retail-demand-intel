-- Diagnostic: Syntetos-Boylan demand classes per store (drives model scope + cold-start rule)
SELECT store_id, demand_class, COUNT(*) AS series, SUM(is_modelled) AS modelled_series,
       ROUND(SUM(revenue), 2) AS revenue
FROM profile GROUP BY store_id, demand_class ORDER BY store_id, series DESC
