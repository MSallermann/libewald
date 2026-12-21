"""Charge-only complete PME; pin CPUs and retain scalar and SIMD samples together."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import time

repo = Path(__file__).resolve().parents[3]
output = Path(__file__).parent
binary = repo / 'build/simd-double/benchmark_charge_pme_simd'
configs = [(4, 'real'), (1, 'real'), (4, 'complex'), (1, 'complex')]
runs = []
with (output / 'measurements.csv').open('w', newline='') as stream:
    writer = None
    for trial in range(5):
        for threads, layout in (configs if trial % 2 == 0 else configs[::-1]):
            cpus = '2' if threads == 1 else '2,3,4,5'
            env = os.environ.copy()
            env.update(OMP_PROC_BIND='true', OMP_PLACES=','.join('{'+c+'}' for c in cpus.split(',')))
            command = ['taskset', '-c', cpus, str(binary), str(threads), layout, str(trial)]
            started = time.time()
            load = os.getloadavg()
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            rows = list(csv.DictReader(io.StringIO(result.stdout)))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            runs.append(dict(trial=trial, command=command, started_unix=started,
                             elapsed_seconds=time.time()-started, load_average=load))
            (output/'runs.json').write_text(json.dumps(runs, indent=2)+'\n')
            print(f'Trial {trial+1}: {threads} threads, {layout}', flush=True)
