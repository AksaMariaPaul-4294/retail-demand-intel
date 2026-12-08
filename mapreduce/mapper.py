#!/usr/bin/env python3
"""Hadoop Streaming MAPPER - raw data profiling (Unit 3: MapReduce).

Input : raw CSV lines of online_retail_II.csv (from HDFS)
Output: <country>|<metric> \t <value>

For every raw row it emits counters that describe data quality per country:
  rows, returns (C-invoices), non_product_code, non_positive_qty,
  non_positive_price, missing_customer, valid_lines, valid_units, valid_revenue_pence
The reducer sums them. Results are later compared with Spark's bronze profile.
"""
import csv
import re
import sys

PRODUCT = re.compile(r"^[0-9]{5}[A-Z]{0,2}$")


def emit(country, metric, value):
    sys.stdout.write(f"{country}|{metric}\t{value}\n")


def main():
    reader = csv.reader(sys.stdin)
    for row in reader:
        if len(row) != 8:
            emit("__BAD__", "malformed_rows", 1)
            continue
        invoice, stock, _desc, qty, _ts, price, customer, country = row
        if invoice == "Invoice":          # header (appears once per input split at most)
            continue
        country = country.strip() or "__UNKNOWN__"
        emit(country, "rows", 1)
        invoice = invoice.strip()
        stock = stock.strip().upper()
        try:
            q = int(float(qty))
            p = float(price)
        except ValueError:
            emit(country, "unparseable", 1)
            continue
        if not customer.strip():
            emit(country, "missing_customer", 1)
        if invoice.startswith("C"):
            emit(country, "returns", 1)
        elif invoice.startswith("A"):
            emit(country, "accounting_adjustment", 1)
        elif not PRODUCT.match(stock):
            emit(country, "non_product_code", 1)
        elif q <= 0:
            emit(country, "non_positive_qty", 1)
        elif p <= 0:
            emit(country, "non_positive_price", 1)
        else:
            emit(country, "valid_lines", 1)
            emit(country, "valid_units", q)
            emit(country, "valid_revenue_pence", int(round(q * p * 100)))


if __name__ == "__main__":
    main()
