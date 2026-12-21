"""Instrument a private charge benchmark copy, then record reciprocal stage timings.

Uses the same CMake compile/link commands as the production benchmark. The
ordinary benchmark and public headers are not changed by instrumentation.
"""
import csv
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

repo = Path(__file__).resolve().parents[3]
output = Path(__file__).parent
build = repo / 'build/mesh-differentiation-simd/profile'
build.mkdir(parents=True, exist_ok=True)
overlay = build / 'include'
subprocess.run(['python3', str(repo/'benchmark/reciprocal_profile/instrument.py'), str(overlay)], check=True)
source = (repo/'benchmark/benchmark_charge_pme_simd.cpp').read_text()
source = source.replace('                const double ms =', '''                pme_profile::Timings timings{};
                pme_profile::active = &timings;
                const double ms =''')
source = source.replace('                double sum = 0;', '''                pme_profile::active = nullptr;
                double sum = 0;''')
source = source.replace("<< ',' << candidates\n                          << '\\n';", "<< ',' << candidates;\n                for (double seconds : timings) std::cout << ',' << seconds * 1000 / repetitions;\n                std::cout << '\\n';")
assert "for (double seconds : timings)" in source
source = source.replace('milliseconds,max_scaled_error,candidate_images\\n',
    'milliseconds,max_scaled_error,candidate_images,assignment_ms,forward_fft_ms,modes_ms,inverse_fft_ms,gather_ms\\n')
profile_source = build/'profile.cpp'
profile_source.write_text(source)
commands = json.loads((repo/'build/simd-double/compile_commands.json').read_text())
entry = next(c for c in commands if c['file'].endswith('/benchmark_charge_pme_simd.cpp'))
compile_command = shlex.split(entry['command'])
compile_command.insert(1, '-I'+str(overlay))
compile_command[compile_command.index('-o')+1] = str(build/'profile.o')
compile_command[-1] = str(profile_source)
link_command = shlex.split((repo/'build/simd-double/CMakeFiles/benchmark_charge_pme_simd.dir/link.txt').read_text())
link_command = [str(build/'profile.o') if s.endswith('benchmark_charge_pme_simd.cpp.o') else s for s in link_command]
link_command[link_command.index('-o')+1] = str(build/'profile')
(output/'profile-commands.json').write_text(json.dumps(dict(compile=compile_command, link=link_command, cwd=entry['directory']), indent=2)+'\n')
subprocess.run(compile_command, cwd=entry['directory'], check=True)
subprocess.run(link_command, cwd=entry['directory'], check=True)
if '--build-only' not in sys.argv:
    env = os.environ.copy()
    env.update(OMP_PROC_BIND='true', OMP_PLACES='{2},{3},{4},{5}')
    with (output/'profile.csv').open('w', newline='') as stream:
        writer = None
        for trial in range(3):
            run = subprocess.run(['taskset', '-c', '2,3,4,5', str(build/'profile'), '4', 'real', str(trial)], env=env, capture_output=True, text=True, check=True)
            rows = list(csv.DictReader(io.StringIO(run.stdout)))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
