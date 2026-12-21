"""Run matching PME binaries serially on pinned physical cores; save every run."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument("--before", type=Path, required=True)
parser.add_argument("--after", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path(__file__).parent)
parser.add_argument("--trials", type=int, default=3)
parser.add_argument("--sources", type=int, default=4096)
parser.add_argument("--one-cpu", default="2")
parser.add_argument("--four-cpus", default="2,3,4,5")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
configs = [(1, "complex"), (4, "complex"), (1, "real"), (4, "real")]
columns = ["trial", "revision", "precision", "sources", "threads", "transform",
           "stage", "variant", "milliseconds", "normalized_error"]
runs = []
with (args.output / "measurements.csv").open("w", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for trial in range(args.trials):
        for threads, transform in (configs if trial % 2 == 0 else configs[::-1]):
            cpus = args.one_cpu if threads == 1 else args.four_cpus
            env = os.environ.copy()
            env.update(OMP_PROC_BIND="true", OMP_PLACES=",".join("{" + c + "}" for c in cpus.split(",")))
            for revision in (["before", "after"] if trial % 2 == 0 else ["after", "before"]):
                binary = getattr(args, revision).resolve()
                command = ["taskset", "-c", cpus, str(binary), str(threads), transform,
                           str(args.sources), "double"]
                start = time.time()
                load = os.getloadavg()
                result = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
                for row in csv.DictReader(io.StringIO(result.stdout)):
                    writer.writerow(dict(trial=trial, revision=revision, **row))
                output.flush()
                runs.append(dict(trial=trial, revision=revision, threads=threads, transform=transform,
                                 command=command, started_unix=start, elapsed_seconds=time.time()-start,
                                 load_average=load))
                (args.output / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
                print(f"trial {trial + 1}: {revision}, {threads} threads, {transform}", flush=True)
