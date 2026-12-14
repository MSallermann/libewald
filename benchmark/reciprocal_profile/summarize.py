"""Summarize paired phase samples; preserve the raw samples in each input CSV."""
import argparse
import csv
from collections import defaultdict
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument('csvs', nargs='+')
args = parser.parse_args()
for filename in args.csvs:
    groups = defaultdict(lambda: defaultdict(list))
    with open(filename) as stream:
        for row in csv.DictReader(stream):
            key = row['precision'], row['experiment'], row['phase']
            groups[key][row['variant']].append(float(row['milliseconds']))
    print(filename)
    print('precision,experiment,phase,scalar_ms,stencil_ms,speedup')
    for key, values in groups.items():
        scalar, stencil = median(values['scalar']), median(values['stencil'])
        print(','.join(key) + f',{scalar:.6f},{stencil:.6f},{scalar/stencil:.4f}')
