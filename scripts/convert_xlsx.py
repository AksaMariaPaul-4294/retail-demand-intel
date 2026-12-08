"""Convert the UCI Online Retail II workbook (2 sheets) into one CSV.

The raw .xlsx is preserved unchanged; the CSV is a lossless format conversion
(both sheets stacked, identical columns), so Spark/HDFS/Pig can read it.

    python scripts/convert_xlsx.py data/raw/online_retail_II.xlsx data/raw/online_retail_II.csv
"""
import sys
import hashlib
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
sheets = pd.read_excel(src, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
frames = []
for name, df in sheets.items():
    print(f"sheet {name!r}: {len(df):,} rows, columns={list(df.columns)}")
    frames.append(df)
out = pd.concat(frames, ignore_index=True)
out.to_csv(dst, index=False)
sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
print(f"wrote {dst}: {len(out):,} rows  sha256={sha[:16]}...")
