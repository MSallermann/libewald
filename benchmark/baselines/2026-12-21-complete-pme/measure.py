"""Alternate matching binaries and retain every complete-PME sample, including setup."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import time

repo = Path(__file__).resolve().parents[3]
output = Path(__file__).parent
binaries = {'before': repo/'build/complete-pme/complete-before',
            'after': repo/'build/simd-double/benchmark_complete_pme_simd'}
configs = [(4, .25, 'complex'), (4, .25, 'real'), (1, .25, 'complex'),
           (4, 2., 'complex'), (4, 2., 'real')]
runs = []
with (output/'measurements.csv').open('w', newline='') as stream:
    writer = None
    for trial in range(3):
        for threads, cutoff, layout in (configs if trial % 2 == 0 else configs[::-1]):
            cpus = '2' if threads == 1 else '2,3,4,5'
            env = os.environ.copy()
            env.update(OMP_PROC_BIND='true', OMP_PLACES=','.join('{'+c+'}' for c in cpus.split(',')))
            for revision in (['before', 'after'] if trial % 2 == 0 else ['after', 'before']):
                command = ['taskset', '-c', cpus, str(binaries[revision]), str(threads),
                           '4096', str(cutoff), layout]
                started = time.time()
                load = os.getloadavg()
                result = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
                data = list(csv.DictReader(io.StringIO(result.stdout)))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=['trial', 'revision', *data[0]])
                    writer.writeheader()
                for row in data:
                    writer.writerow(dict(trial=trial, revision=revision, **row))
                stream.flush()
                runs.append(dict(trial=trial, revision=revision, command=command,
                                 started_unix=started, elapsed_seconds=time.time()-started,
                                 load_average=load))
                (output/'runs.json').write_text(json.dumps(runs, indent=2)+'\n')
                print(f'{trial + 1}: {revision}, {threads} threads, {layout}, cutoff {cutoff}', flush=True)
