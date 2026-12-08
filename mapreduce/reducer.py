#!/usr/bin/env python3
"""Hadoop Streaming REDUCER - sums the counters emitted by mapper.py.

Hadoop's shuffle & sort guarantees all values of one key arrive together and in
sorted key order, so a single running total per key is enough.
Output: <country> \t <metric> \t <total>
"""
import sys


def main():
    current, total = None, 0
    for line in sys.stdin:
        key, _, value = line.rstrip("\n").partition("\t")
        if not value:
            continue
        if key != current:
            if current is not None:
                country, metric = current.split("|", 1)
                sys.stdout.write(f"{country}\t{metric}\t{total}\n")
            current, total = key, 0
        total += int(value)
    if current is not None:
        country, metric = current.split("|", 1)
        sys.stdout.write(f"{country}\t{metric}\t{total}\n")


if __name__ == "__main__":
    main()
