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
                     'min_speedup', 'max_speedup', 'gather_change_speedup', 'min_gather_change_speedup', 'max_gather_change_speedup'])
    for key, trials in sorted(groups.items()):
        assert len(trials) == 5
        medians = {trial: {v: stats.median(samples) for v, samples in variants.items()}
                   for trial, variants in trials.items()}
        for variant in ['simd_kernel', 'simd']:
            pairs = [r['scalar']/r[variant] for r in medians.values()]
            gather_pairs = [r['simd_kernel']/r[variant] for r in medians.values()]
            writer.writerow([*key, variant, stats.median(r['scalar'] for r in medians.values()),
                             stats.median(r[variant] for r in medians.values()),
                             stats.median(pairs), min(pairs), max(pairs),
                             stats.median(gather_pairs), min(gather_pairs), max(gather_pairs)])

# Instrumented runs are a separate dataset: never pool them with end-to-end timings.
profile = root / 'profile.csv'
if profile.exists():
    groups = {}
    phases = ['assignment_ms', 'forward_fft_ms', 'modes_ms', 'inverse_fft_ms', 'gather_ms']
    for r in csv.DictReader(profile.open()):
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, {}).setdefault(r['trial'], {}).setdefault(r['variant'], []).append(r)
    with (root/'profile-summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([*keys, 'phase', 'previous_gather_path_ms', 'new_gather_path_ms', 'paired_speedup'])
        for key, trials in sorted(groups.items()):
            assert len(trials) == 3
            for phase in phases:
                previous = [stats.median(float(r[phase]) for r in variants['simd_kernel'])
                            for variants in trials.values()]
                current = [stats.median(float(r[phase]) for r in variants['simd'])
                           for variants in trials.values()]
                if any(v > 0 for v in current):
                    writer.writerow([*key, phase, stats.median(previous), stats.median(current),
                                     stats.median(a/b for a, b in zip(previous, current))])
