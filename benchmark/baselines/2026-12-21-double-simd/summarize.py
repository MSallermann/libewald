"""Summarize paired run medians without pooling unlike FFT layouts or variants."""
import csv
from pathlib import Path
import statistics

root = Path(__file__).parent
rows = list(csv.DictReader((root / "measurements.csv").open()))
groups = {}
for row in rows:
    key = tuple(row[k] for k in ("precision", "sources", "threads", "transform", "stage", "variant"))
    groups.setdefault(key, {}).setdefault(row["trial"], {})[row["revision"]] = float(row["milliseconds"])
columns = ["precision", "sources", "threads", "transform", "stage", "variant",
           "before_ms", "after_ms", "paired_speedup", "min_speedup", "max_speedup"]
with (root / "summary.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(columns)
    for key, trials in sorted(groups.items()):
        paired = [r["before"] / r["after"] for r in trials.values()]
        writer.writerow((*key, statistics.median(r["before"] for r in trials.values()),
                         statistics.median(r["after"] for r in trials.values()),
                         statistics.median(paired), min(paired), max(paired)))
