"""Summarize paired samples, keeping phase instrumentation in its own dataset."""
import csv
from pathlib import Path
import statistics as stats

root = Path(__file__).parent
keys = ['sources', 'threads', 'transform', 'differentiation', 'stage']

def group(path):
    groups = {}
    for r in csv.DictReader(path.open()):
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, {}).setdefault(r['trial'], {}).setdefault(r['variant'], []).append(r)
    return groups

with (root/'summary.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow([*keys, 'variant', 'scalar_ms', 'gather_only_ms', 'variant_ms',
                     'scalar_speedup', 'min_scalar_speedup', 'max_scalar_speedup',
                     'assignment_speedup', 'min_assignment_speedup', 'max_assignment_speedup'])
    for key, trials in sorted(group(root/'measurements.csv').items()):
        assert len(trials) == 5
        medians = [{v: stats.median(float(s['milliseconds']) for s in samples)
                    for v, samples in variants.items()} for variants in trials.values()]
        for variant in ['simd_kernel', 'simd_gather', 'simd']:
            scalar = [r['scalar']/r[variant] for r in medians]
            assignment = [r['simd_gather']/r[variant] for r in medians]
            writer.writerow([*key, variant,
                stats.median(r['scalar'] for r in medians),
                stats.median(r['simd_gather'] for r in medians),
                stats.median(r[variant] for r in medians),
                stats.median(scalar), min(scalar), max(scalar),
                stats.median(assignment), min(assignment), max(assignment)])

profile = root / 'profile.csv'
if profile.exists():
    phases = ['assignment_ms', 'forward_fft_ms', 'modes_ms', 'inverse_fft_ms', 'gather_ms']
    with (root/'profile-summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([*keys, 'phase', 'previous_assignment_ms', 'simd_assignment_ms', 'paired_speedup'])
        for key, trials in sorted(group(profile).items()):
            assert len(trials) == 3
            for phase in phases:
                previous = [stats.median(float(r[phase]) for r in variants['simd_gather'])
                            for variants in trials.values()]
                current = [stats.median(float(r[phase]) for r in variants['simd'])
                           for variants in trials.values()]
                if any(v > 0 for v in current):
                    writer.writerow([*key, phase, stats.median(previous), stats.median(current),
                                     stats.median(a/b for a, b in zip(previous, current))])
