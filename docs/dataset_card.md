# Dataset card — UCI Online Retail II (+ derived and simulated fields)

## Source
| Field | Value |
|---|---|
| Name | Online Retail II |
| Publisher | UCI Machine Learning Repository (Chen, D., 2012) |
| URL | https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) — reuse allowed with attribution |
| Access | Public download, `online_retail_II.xlsx` (45.6 MB, 2 sheets: *Year 2009-2010*, *Year 2010-2011*) |
| Business | UK-based, non-store online retailer of all-occasion gift-ware; many customers are wholesalers |
| Time coverage | 2009-12-01 07:45 → 2011-12-09 12:50 (739 calendar days, 604 trading days) |
| Size | 1,067,371 transaction lines; 43 countries; 5,305 raw stock codes; ~5,900 customers |
| Granularity | One row = one product line on one invoice |

## Fields (raw → conformed)
| Raw column | Type | Meaning | Conformed name / rule |
|---|---|---|---|
| Invoice | string | 6-digit invoice no.; prefix **C** = cancellation/return; **A** = accounting adjustment | `invoice` |
| StockCode | string | 5-digit product code + optional letter variant | `stock_code` (trimmed, upper-cased) |
| Description | string | Product name (several variants per SKU in the source) | `description` = most frequent text per SKU |
| Quantity | int | Units per line; negative for returns/adjustments | `quantity` (> 0 in silver) |
| InvoiceDate | timestamp | Invoice date-time (UK) | `invoice_ts`, `sale_date` |
| Price | float | Unit price in GBP | `unit_price` (> 0 in silver) |
| Customer ID | float | 5-digit customer number; **23% missing** (guest orders) | `customer_id` (string, '.0' removed) |
| Country | string | Customer country | `country`, mapped to `store_id` |

## Profiling results (from the pipeline run manifest)
| Issue | Rows | Handling |
|---|---|---|
| Exact duplicate lines | 34,337 | Removed (first copy kept); copies kept in `quarantine/duplicates` |
| Cancellations / returns (C-invoices) | 19,104 after dedup | Moved to `silver/returns` (17,914 product lines) → return-rate KPI; not subtracted from demand |
| Non-product codes (POST, DOT, M, BANK CHARGES, AMAZONFEE, gift vouchers, TEST…) | 4,784 | Quarantine `NON_PRODUCT_CODE` |
| Quantity ≤ 0 (non-return adjustments, damages) | 3,362 | Quarantine `NON_POSITIVE_QTY` |
| Price ≤ 0 (free items, write-offs) | 2,566 | Quarantine `NON_POSITIVE_PRICE` |
| Accounting adjustments (A-invoices) | 6 | Quarantine `ACCOUNTING_ADJUSTMENT` |
| SKUs with >1 description | 648 | Canonical description |
| Lower-case / padded SKU codes | ~3,400 lines | Trimmed and upper-cased |
| Bulk / anomalous orders (≥1,000 units and ≥10× SKU median line) | 321 lines | Kept for revenue, excluded from the demand signal (`qty_demand`) |
| **Clean sales lines (silver)** | **1,003,212** | Reconciliation: 1,003,212 + 29,822 + 34,337 = 1,067,371 ✓ |

Cross-check: an independent Hadoop Streaming MapReduce job recomputes the raw counters per country; all 9 counters × 43 countries match Spark exactly.

## Derived fields (labelled DERIVED)
| Field | Rule | Why |
|---|---|---|
| `store_id` | Countries grouped into regional fulfilment channels: **UK**, **IE** (EIRE), **EU** (22 European countries), **ROW** | The source is one web shop; single countries outside the UK are too sparse (e.g. only 9 EIRE series have ≥60 sale days). |
| `category` | 9 categories from keyword rules on the description (word-start regex, first match wins) | No product hierarchy in the source; needed for category-level analysis and cold-start priors. Implemented once in Python and once as Spark SQL; a test asserts they agree. |
| `is_open` | A day is open if the business issued any invoice that day | The shop never trades on Saturdays (one exception) and closes 24 Dec–3 Jan and bank holidays → closed ≠ zero demand. |
| `is_holiday` | England & Wales bank holidays 2009–2011 (incl. Royal Wedding 29-Apr-2011) | Calendar effect. |
| `qty_demand` | Daily units excluding bulk outliers | Demand signal for forecasting. |
| `demand_class` | Syntetos–Boylan (ADI ≥ 1.32, CV² ≥ 0.49) on data before the first backtest origin | Drives model scope and error analysis. |
| Discount-day flag (diagnostic only) | Daily avg price < 90% of SKU's usual price | Proxy for promotions; **not** a model feature (realised price is only known after the sale and reflects volume pricing). |

## Simulated fields (labelled SIMULATED) — not observed in the data
Transaction data contains **no inventory, stockout or lead-time information**. To demonstrate replenishment decisions these are simulated with seeded, documented assumptions (`config/config.yaml → inventory`):

| Field | Assumption |
|---|---|
| Supplier group & lead time | SKU hashed to A (50%, 5±1 days), B (35%, 10±2), C (15%, 21±4) |
| Unit cost | 55% of the SKU-store median selling price |
| Holding cost | 25% of unit cost per year; ordering cost £15 per order |
| Stock on hand (snapshot 2011-12-09) | Multiple of each series' order-up-to level: 20% under-stocked (0–0.5×), 60% normal (0.5–1.3×), 20% over-stocked (1.3–3×), seed 42 |
| Shocks | Promotion: unplanned demand ×1.8 for 7 days from 14-Nov-2011; supplier delay +7 days for orders placed 1–21 Nov 2011 |

Stockout *labels* are never claimed as observed: demand on days with sales is **censored** (we only see what was sold).

## 5 V's of this dataset
| V | Assessment |
|---|---|
| Volume | 1.07 M raw lines → 6.7 M-row daily store-SKU grid; small by industry standards but processed with the same distributed design (partitioned Parquet in HDFS, Spark) that scales to billions of rows. |
| Velocity | Batch (daily); simulated micro-batch stream of daily files. |
| Variety | Structured transactions + reference calendars + free-text descriptions (mined for categories). |
| Veracity | Duplicates, cancellations, non-product codes, missing customers, inconsistent codes and descriptions, extreme bulk orders — all handled and counted. |
| Value | Turns raw sales lines into stock decisions with measurable service/cost impact. |

## Bias and limitations
* **Single retailer, wholesale-heavy**: many customers are resellers → lumpy, bulk demand; results do not transfer directly to supermarkets.
* **UK-dominated** (92% of lines): non-UK channels are sparse; forecasts there are less reliable (see error by store).
* **Censored demand**: when an item was out of stock, lost demand is invisible, so true demand is under-estimated.
* **Period 2009–2011**: consumer behaviour and channel mix have changed; no COVID/online-boom effects.
* **Missing customers (23%)**: customer-level KPIs undercount distinct customers.
* **Derived categories** are rule-based and imperfect (~13% fall to *Other*).
* **Simulated inventory**: costs/risks are illustrative; validate with real stock data before business use.
