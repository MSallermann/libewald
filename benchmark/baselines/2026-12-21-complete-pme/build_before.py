"""Keep the reciprocal optimizations, reverting only the all-pairs traversal."""
import json
from pathlib import Path
import shlex
import subprocess

repo = Path(__file__).resolve().parents[3]
build = repo / 'build/simd-double'
output = repo / 'build/complete-pme'
header = output / 'before/libewald/ewald/summation/real_space.hpp'
header.parent.mkdir(parents=True, exist_ok=True)
header.write_bytes(subprocess.check_output(
    ['git', 'show', '5fd38e8:include/libewald/ewald/summation/real_space.hpp'], cwd=repo))

entries = json.loads((build / 'compile_commands.json').read_text())
entry = next(e for e in entries if e['file'].endswith('/benchmark_complete_pme_simd.cpp'))
compile_command = shlex.split(entry['command'])
compile_command.insert(1, '-I' + str(output / 'before'))
compile_command[compile_command.index('-o') + 1] = str(output / 'complete-before.o')
for flag, name in (('-MF', 'complete-before.d'), ('-MT', 'complete-before.o')):
    if flag in compile_command:
        compile_command[compile_command.index(flag) + 1] = str(output / name)
subprocess.run(compile_command, cwd=entry['directory'], check=True)

link_command = shlex.split(
    (build / 'CMakeFiles/benchmark_complete_pme_simd.dir/link.txt').read_text())
link_command = [str(output / 'complete-before.o')
                if arg.endswith('benchmark_complete_pme_simd.cpp.o') else arg
                for arg in link_command]
link_command[link_command.index('-o') + 1] = str(output / 'complete-before')
subprocess.run(link_command, cwd=build, check=True)
(output / 'before-commands.json').write_text(json.dumps({
    'compile': compile_command, 'compile_directory': entry['directory'],
    'link': link_command, 'link_directory': str(build)}, indent=2) + '\n')
