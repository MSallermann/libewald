"""Compile baseline numerical headers using the current benchmark's exact CMake flags."""
import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

parser = argparse.ArgumentParser()
parser.add_argument("--build-dir", type=Path, default=Path("build/simd-double"))
parser.add_argument("--revision", default="5fd38e8")
args = parser.parse_args()
build = args.build_dir.resolve()
repo = Path(__file__).resolve().parents[3]
# The compiled FFT backend is shared; reject comparisons that would mix implementations.
changed = subprocess.check_output(
    ["git", "diff", args.revision, "--", "src/backends/fftw.cpp", "src/libewald.cpp"],
    cwd=repo, text=True)
if changed:
    raise SystemExit("The compiled backend changed; build a separate baseline library.")
archive = subprocess.check_output(["git", "archive", args.revision, "include"], cwd=repo)
headers = build / "baseline-headers"
headers.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(archive)) as files:
    files.extractall(headers, filter="data")
entries = json.loads((build / "compile_commands.json").read_text())
entry = next(e for e in entries if e["file"].endswith("benchmark_interpolation_pme_simd.cpp"))
command = shlex.split(entry["command"])
command.insert(1, "-I" + str(headers / "include"))
command[command.index("-o") + 1] = str(build / "pme-baseline-matched.o")
for flag, name in (("-MF", "pme-baseline-matched.d"), ("-MT", "pme-baseline-matched.o")):
    if flag in command:
        command[command.index(flag) + 1] = str(build / name)
subprocess.run(command, cwd=entry["directory"], check=True)
link = shlex.split((build / "CMakeFiles/benchmark_interpolation_pme_simd.dir/link.txt").read_text())
link = [str(build / "pme-baseline-matched.o") if a.endswith("benchmark_interpolation_pme_simd.cpp.o")
        else a for a in link]
link[link.index("-o") + 1] = "pme-baseline-matched"
subprocess.run(link, cwd=build, check=True)
(build / "baseline-commands.json").write_text(json.dumps({
    "compile": command, "compile_directory": entry["directory"],
    "link": link, "link_directory": str(build)}, indent=2) + "\n")
print(build / "pme-baseline-matched")
