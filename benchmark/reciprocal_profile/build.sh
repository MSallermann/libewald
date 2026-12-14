#!/usr/bin/env bash
# Build private profiling binaries, leaving installed/public headers unchanged.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo_root"
profile_root=${PROFILE_ROOT:-/tmp/libewald-reciprocal-profile}
highway_prefix=${HIGHWAY_PREFIX:-/tmp/libewald-highway-install}
fftw_prefix=${FFTW_PREFIX:-/home/moritz/micromamba/envs/common}
archive=${LIBEWALD_ARCHIVE:-build/fusion-tests/libewald.a}
mkdir -p "$profile_root"
for experiment in native narrow no-autovec; do
    width=64
    extra_args=()
    if [[ "$experiment" == narrow ]]; then width=16; fi
    if [[ "$experiment" == no-autovec ]]; then extra_args+=(--no-gather-autovec); fi
    python benchmark/reciprocal_profile/instrument.py "$profile_root/include-$experiment" \
        --interpolation-bytes "$width" "${extra_args[@]}"
    "${CXX:-g++-13}" -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp \
        -DLIBEWALD_HAS_FFTW=1 -I"$profile_root/include-$experiment" -Iinclude \
        -I"$highway_prefix/include" benchmark/reciprocal_profile/profile.cpp \
        "$archive" -L"$highway_prefix/lib" -lhwy -L"$fftw_prefix/lib" \
        -Wl,-rpath,"$fftw_prefix/lib" -lfftw3 -lfftw3f -lfftw3_threads -lfftw3f_threads \
        -o "$profile_root/profile-$experiment"
done
