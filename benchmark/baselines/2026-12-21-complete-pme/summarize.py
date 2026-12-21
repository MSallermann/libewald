"""Medians across independent runs; retain the range of paired code speedups."""
import csv
import math
from pathlib import Path
import statistics as stats

root = Path(__file__).parent
rows = list(csv.DictReader((root/'measurements.csv').open()))
groups = {}
for r in rows:
    key = tuple(r[k] for k in ('threads', 'transform', 'cutoff', 'revision', 'neighbors', 'stage'))
    groups.setdefault(key, {}).setdefault(r['trial'], []).append(float(r['milliseconds']))
medians = {k: {trial: stats.median(samples) for trial, samples in trials.items()}
           for k, trials in groups.items()}
with (root/'summary.csv').open('w', newline='') as stream:
    w = csv.writer(stream)
    w.writerow(['threads', 'transform', 'cutoff', 'revision', 'neighbors', 'stage',
                'median_ms', 'min_run_median_ms', 'max_run_median_ms'])
    for key, trials in sorted(medians.items()):
        values = list(trials.values())
        w.writerow([*key, stats.median(values), min(values), max(values)])
with (root/'comparisons.csv').open('w', newline='') as stream:
    w = csv.writer(stream)
    w.writerow(['threads', 'transform', 'cutoff', 'before_all_pairs_ms', 'after_all_pairs_ms',
                'paired_code_speedup', 'min_code_speedup', 'max_code_speedup',
                'verlet_complete_ms', 'neighbor_build_ms', 'neighbor_check_ms',
                'reuse_speedup_vs_after_all_pairs', 'break_even_evaluations',
                'amortized_10_evaluations_ms', 'amortized_20_evaluations_ms'])
    for key in sorted({k[:3] for k in medians}):
        def times(revision, neighbors, stage):
            return medians[(*key, revision, neighbors, stage)]
        def time(revision, neighbors, stage):
            return stats.median(times(revision, neighbors, stage).values())
        before = times('before', 'all_pairs', 'complete')
        after = times('after', 'all_pairs', 'complete')
        ratios = [before[trial]/after[trial] for trial in before]
        b, a = stats.median(before.values()), stats.median(after.values())
        v = time('after', 'verlet', 'complete')
        build = time('after', 'verlet', 'neighbor_build')
        check = time('after', 'verlet', 'neighbor_check')
        saving = a-v-check
        w.writerow([*key, b, a, stats.median(ratios), min(ratios), max(ratios),
                    v, build, check, a/(v+check), math.ceil(build/saving) if saving > 0 else 'never',
                    v+check+build/10, v+check+build/20])
