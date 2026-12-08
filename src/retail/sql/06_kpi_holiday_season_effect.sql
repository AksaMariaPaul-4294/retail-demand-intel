-- Diagnostic: demand in the days before bank holidays and across seasons vs normal open days
WITH day_tot AS (
  SELECT d.sale_date, SUM(d.qty_demand) AS units
  FROM daily d WHERE d.is_open = 1 GROUP BY d.sale_date
),
pre_holiday AS (
  SELECT DISTINCT t.sale_date
  FROM day_tot t JOIN calendar h
    ON h.is_holiday = 1 AND datediff(h.sale_date, t.sale_date) BETWEEN 1 AND 3
),
tagged AS (
  SELECT t.units,
         CASE WHEN month(t.sale_date) IN (9, 10, 11) THEN '1 Pre-Christmas build-up (Sep-Nov)'
              WHEN month(t.sale_date) = 12 THEN '2 December'
              WHEN month(t.sale_date) IN (1, 2) THEN '3 Post-Christmas (Jan-Feb)'
              ELSE '4 Rest of year (Mar-Aug)' END AS season,
         p.sale_date IS NOT NULL AS within_3_days_before_holiday
  FROM day_tot t LEFT JOIN pre_holiday p ON t.sale_date = p.sale_date
)
SELECT season, within_3_days_before_holiday, COUNT(*) AS open_days, ROUND(AVG(units), 1) AS avg_daily_units
FROM tagged GROUP BY season, within_3_days_before_holiday ORDER BY season, within_3_days_before_holiday
