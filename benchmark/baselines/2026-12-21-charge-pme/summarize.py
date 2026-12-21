"""Summarize paired scalar/SIMD run medians without pooling unlike workloads."""
import csv
from pathlib import Path
import statistics as stats

root = Path(__file__).parent
rows = list(csv.DictReader((root/'measurements.csv').open()))
keys = ['sources', 'threads', 'transform', 'differentiation', 'stage']
groups = {}
for r in rows:
    key = tuple(r[k] for k in keys)
    groups.setdefault(key, {}).setdefault(r['trial'], {}).setdefault(r['variant'], []).append(float(r['milliseconds']))
with (root/'summary.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow([*keys, 'variant', 'scalar_ms', 'variant_ms', 'paired_speedup',
                     'min_speedup', 'max_speedup'])
    for key, trials in sorted(groups.items()):
        assert len(trials) == 5
        medians = {trial: {v: stats.median(samples) for v, samples in variants.items()}
                   for trial, variants in trials.items()}
        for variant in ['simd_kernel', 'simd']:
            pairs = [r['scalar']/r[variant] for r in medians.values()]
            writer.writerow([*key, variant, stats.median(r['scalar'] for r in medians.values()),
                             stats.median(r[variant] for r in medians.values()),
                             stats.median(pairs), min(pairs), max(pairs)])
