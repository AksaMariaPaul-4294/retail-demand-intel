"""Split the last N days of raw transactions into one CSV per day for the simulated stream.

    python scripts/make_stream_files.py --days 14
Writes data/stream/source/day_YYYY-MM-DD.csv (raw format, with header). These files
are then replayed into the landing zone by scripts/stream_replay.sh.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw/online_retail_II.csv")
ap.add_argument("--out", default="data/stream/source")
ap.add_argument("--days", type=int, default=14)
a = ap.parse_args()

df = pd.read_csv(a.raw, dtype=str)
d = pd.to_datetime(df["InvoiceDate"]).dt.date
days = sorted(d.unique())[-a.days:]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for day in days:
    part = df[d == day]
    part.to_csv(out / f"day_{day}.csv", index=False)
    print(f"day_{day}.csv  {len(part):>6} rows")
