### Limitations you should know before acting on these numbers

**Data**
- **Inventory is simulated.** The UCI data has sales only. Stock on hand, lead times, costs and therefore stockout risk, lost sales and excess stock are *illustrations of the decision logic*, not facts about the real business.
- **Demand is censored.** We only see what was sold. If an item was out of stock, the lost demand is invisible, so forecasts may under-estimate true demand.
- **"Stores" are regional channels** of one UK online retailer (UK, Europe, Ireland, Rest of World), not physical shops. Non-UK channels are sparse.
- **Categories are derived** from product descriptions with keyword rules (~13% "Other").
- **No promotion data.** Price-drop days are only a diagnostic; promotions enter as simulated shocks.

**Model**
- Daily SKU-level error is high (~98% WAPE) because most series are intermittent; use 14-day totals and the P90 band for ordering, not single-day point values.
- The model under-forecasts by ~13% in the November peak; safety stock / P90 ordering compensates.
- New SKUs (cold start) have high per-SKU uncertainty; the launch prior is unbiased only at portfolio level.
- Stockout risk uses a Normal approximation, which is rough for very slow movers (0–1 units/day).

**Operational**
- Data ends 9 Dec 2011; "today" is fixed to that date. In production the pipeline would run nightly and retrain weekly.
- Recommendations assume no orders are already in transit (`on_order = 0`).
- The policy simulator replays observed demand from Oct–Dec 2011 for the top 300 series by revenue; results are directional.
