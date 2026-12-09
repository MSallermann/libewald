"""Benchmark direct and particle-mesh Coulomb Ewald evaluations.

Run from the repository root with ``python benchmark/benchmark_particle_mesh.py``.
Both the direct and particle-mesh rows use prepared evaluators. Plans,
workspaces, translations, and output arrays are created before timing starts.
The script writes both a CSV table and a PNG summary plot.
Each configuration builds a Verlet neighbor list before timing and passes it to
both evaluation paths. The list construction is excluded from timed calls.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Read benchmark dimensions and timing controls."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--particle-counts",
        type=int,
        nargs="+",
        default=[32, 64, 128, 256, 512, 1024],
        help="particle counts to benchmark",
    )
    parser.add_argument(
        "--mesh-multipliers",
        type=float,
        nargs="+",
        default=[2.0, 3.0, 4.0],
        help="multipliers of the per-cell Nyquist-minimum mesh",
    )
    parser.add_argument(
        "--spline-orders",
        type=int,
        nargs="+",
        default=[2, 4, 6],
        help="B-spline interpolation orders",
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed evaluations per case"
    )
    parser.add_argument(
        "--warmups", type=int, default=1, help="untimed evaluations per case"
    )
    parser.add_argument(
        "--seed", type=int, default=2026, help="random configuration seed"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="OpenMP and FFTW threads; zero uses the runtime default",
    )
    parser.add_argument(
        "--cell-length",
        type=float,
        default=6.0,
        help="cell length at the smallest particle count",
    )
    parser.add_argument(
        "--minimum-separation",
        type=float,
        default=0.4,
        help="minimum periodic particle separation",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.7, help="Ewald splitting parameter"
    )
    parser.add_argument(
        "--real-cutoff", type=float, default=5.0, help="real-space truncation radius"
    )
    parser.add_argument(
        "--reciprocal-cutoff",
        type=float,
        default=3.5,
        help="reciprocal-space truncation radius",
    )
    parser.add_argument(
        "--neighbor-skin", type=float, default=0.5, help="Verlet neighbor-list skin"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark/results/particle_mesh.csv"),
        help="CSV output path",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        help="PNG output path (defaults to the CSV path with a .png suffix)",
    )
    args = parser.parse_args()
    import numpy as np

    if any(count < 2 for count in args.particle_counts):
        parser.error("particle counts must be at least 2")
    if any(
        not np.isfinite(multiplier) or multiplier < 1.0
        for multiplier in args.mesh_multipliers
    ):
        parser.error("mesh multipliers must be finite and at least 1")
    if any(order < 1 or order > 8 for order in args.spline_orders):
        parser.error("spline orders must be between 1 and 8")
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups must be nonnegative")
    if args.threads is not None and args.threads < 0:
        parser.error("--threads must be nonnegative")
    for name in (
        "cell_length",
        "minimum_separation",
        "alpha",
        "real_cutoff",
        "reciprocal_cutoff",
        "neighbor_skin",
    ):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    args.particle_counts = sorted(set(args.particle_counts))
    args.mesh_multipliers = sorted(set(args.mesh_multipliers))
    args.spline_orders = sorted(set(args.spline_orders))

    reference_count = min(args.particle_counts)
    largest_cell_length = args.cell_length * (
        max(args.particle_counts) / reference_count
    ) ** (1.0 / 3.0)
    if args.reciprocal_cutoff < 2.0 * np.pi / largest_cell_length:
        parser.error("reciprocal cutoff must include at least the first nonzero mode")
    return args


def make_configuration(
    count: int, seed: int, cell_length: float, minimum_separation: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one deterministic, neutral configuration for a particle count."""
    import numpy as np

    rng = np.random.default_rng(seed + count)
    positions = np.empty((count, 3))
    for index in range(count):
        for _ in range(10000):
            candidate = rng.uniform(0.0, cell_length, size=3)
            displacement = candidate - positions[:index]
            displacement -= cell_length * np.rint(displacement / cell_length)
            if np.all(np.linalg.norm(displacement, axis=1) >= minimum_separation):
                positions[index] = candidate
                break
        else:
            raise ValueError(
                "could not place particles; reduce count or minimum separation"
            )
    charges = rng.normal(size=count)
    charges -= charges.mean()
    charges[-1] -= charges.sum()
    return positions, charges


def time_call(function, warmups: int, repeats: int) -> tuple[float, float]:
    """Warm up one callable and return its median and minimum seconds."""
    import numpy as np

    for _ in range(warmups):
        function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples)), float(np.min(samples))


def scaled_grid(minimum_grid, multiplier: float):
    """Scale each Nyquist-minimum mesh extent for one benchmark case."""
    import math

    return tuple(max(2, math.ceil(multiplier * extent)) for extent in minimum_grid)


def write_plot(rows: list[dict[str, object]], output: Path) -> None:
    """Write runtime and speedup panels grouped by mesh size."""
    import numpy as np

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "plotting requires matplotlib; install the benchmark extra with "
            "`python -m pip install -e '.[benchmark]'`"
        ) from error

    particle_counts = sorted(
        {int(row["particles"]) for row in rows if row["method"] == "direct"}
    )
    mesh_rows = [
        row
        for row in rows
        if row["method"] in {"particle_mesh", "particle_mesh_prepared"}
    ]
    mesh_multipliers = sorted({float(row["mesh_multiplier"]) for row in mesh_rows})
    spline_orders = sorted({int(row["spline_order"]) for row in mesh_rows})
    direct = {
        int(row["particles"]): float(row["median_seconds"])
        for row in rows
        if row["method"] == "direct"
    }
    mesh = {
        (
            row["method"],
            float(row["mesh_multiplier"]),
            int(row["spline_order"]),
            int(row["particles"]),
        ): row
        for row in mesh_rows
    }

    figure, axes = plt.subplots(
        2,
        len(mesh_multipliers),
        squeeze=False,
        figsize=(5.0 * len(mesh_multipliers), 8.0),
        sharex="col",
        constrained_layout=True,
    )
    colors = plt.get_cmap("viridis")(
        np.linspace(0.15, 0.85, max(len(spline_orders), 1))
    )

    for column, mesh_multiplier in enumerate(mesh_multipliers):
        runtime_axis = axes[0, column]
        speedup_axis = axes[1, column]
        direct_values = [direct[count] for count in particle_counts]
        runtime_axis.plot(
            particle_counts,
            direct_values,
            "k--o",
            label="direct",
            linewidth=1.5,
        )
        for color, order in zip(colors, spline_orders):
            for method, linestyle, label in (("particle_mesh", "-", "prepared"),):
                selected = [
                    mesh[(method, mesh_multiplier, order, count)]
                    for count in particle_counts
                ]
                runtime_axis.plot(
                    particle_counts,
                    [float(row["median_seconds"]) for row in selected],
                    marker="o",
                    linestyle=linestyle,
                    color=color,
                    label=f"order {order} ({label})",
                )
                speedup_axis.plot(
                    particle_counts,
                    [float(row["speedup_vs_direct"]) for row in selected],
                    marker="o",
                    linestyle=linestyle,
                    color=color,
                    label=f"order {order} ({label})",
                )

        runtime_axis.set_title(f"{mesh_multiplier:g}× Nyquist-minimum mesh")
        runtime_axis.set_yscale("log")
        runtime_axis.set_ylabel("median runtime [s]")
        runtime_axis.grid(True, which="both", alpha=0.25)
        runtime_axis.legend()
        speedup_axis.axhline(1.0, color="k", linestyle="--", linewidth=1.0)
        speedup_axis.set_xlabel("particles")
        speedup_axis.set_ylabel("speedup vs direct")
        speedup_axis.set_yscale("log")
        speedup_axis.grid(True, which="both", alpha=0.25)
        speedup_axis.legend()
        speedup_axis.set_xticks(particle_counts)

    figure.suptitle("Direct and particle-mesh Ewald benchmark")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    """Run the direct-versus-mesh timing sweep and write CSV rows and a plot."""
    args = parse_arguments()
    import libewald
    import numpy as np

    kernel = libewald.CoulombPotentialKernel(args.alpha)
    rows: list[dict[str, object]] = []
    reference_count = min(args.particle_counts)
    environment_threads = os.environ.get("OMP_NUM_THREADS")
    if args.threads is not None:
        threads = args.threads
        thread_count = str(threads) if threads else "runtime default"
    else:
        thread_count = environment_threads or "runtime default"
        threads = int(environment_threads) if environment_threads is not None else 0
    # FFTW expects a positive plan thread count; zero means one FFTW thread
    # while OpenMPExecutor(0) uses the runtime maximum.
    fft_threads = threads if threads else 1
    executor = libewald.Executor(threads=threads)

    print(
        " method       particles  mesh  order   median [s]    minimum [s]  "
        "speedup vs direct",
        flush=True,
    )
    for count in args.particle_counts:
        cell_length = args.cell_length * (count / reference_count) ** (1.0 / 3.0)
        cell = np.asarray(np.eye(3) * cell_length)
        positions, charges = make_configuration(
            count, args.seed, cell_length, args.minimum_separation
        )
        neighbors = libewald.VerletNeighborList()
        neighbors.rebuild(
            cell,
            positions,
            cutoff=args.real_cutoff,
            skin=args.neighbor_skin,
            executor=executor,
        )

        prepared_direct = libewald.PreparedPlan(
            cell, [kernel], args.real_cutoff, args.reciprocal_cutoff, executor
        )
        prepared_direct_workspace = prepared_direct.make_workspace(executor)
        direct_output = np.empty(count, dtype=np.float64)

        def direct() -> None:
            prepared_direct.evaluate_into(
                positions,
                charges,
                [direct_output],
                prepared_direct_workspace,
                executor,
                contexts=[None],
                neighbors=neighbors,
            )

        direct_median, direct_minimum = time_call(direct, args.warmups, args.repeats)
        direct_row = {
            "method": "direct",
            "particles": count,
            "mesh_size": "",
            "mesh_multiplier": "",
            "spline_order": "",
            "median_seconds": direct_median,
            "minimum_seconds": direct_minimum,
            "speedup_vs_direct": 1.0,
            "cell_length": cell_length,
        }
        rows.append(direct_row)
        print(
            f" direct       {count:9d}     -       -   {direct_median:11.5e}"
            f"  {direct_minimum:11.5e}  {1.0:16.3f}",
            flush=True,
        )

        minimum_grid = libewald.minimum_particle_mesh_grid(cell, args.reciprocal_cutoff)
        for multiplier in args.mesh_multipliers:
            grid = scaled_grid(minimum_grid, multiplier)
            for order in args.spline_orders:

                prepared = libewald.PreparedPlan(
                    cell,
                    [kernel],
                    args.real_cutoff,
                    args.reciprocal_cutoff,
                    executor,
                    grid=grid,
                    spline_order=order,
                    fft_threads=fft_threads,
                )
                prepared_workspace = prepared.make_workspace(executor)
                prepared_output = np.empty(count, dtype=np.float64)

                def particle_mesh() -> None:
                    prepared.evaluate_into(
                        positions,
                        charges,
                        [prepared_output],
                        prepared_workspace,
                        executor,
                        contexts=[None],
                        neighbors=neighbors,
                    )

                median, minimum = time_call(particle_mesh, args.warmups, args.repeats)
                speedup = direct_median / median
                rows.append(
                    {
                        "method": "particle_mesh",
                        "particles": count,
                        "mesh_size": grid[0],
                        "mesh_multiplier": multiplier,
                        "spline_order": order,
                        "median_seconds": median,
                        "minimum_seconds": minimum,
                        "speedup_vs_direct": speedup,
                        "cell_length": cell_length,
                    }
                )
                print(
                    f" particle_mesh {count:9d} {grid[0]:5d} {order:7d}   {median:11.5e}  {minimum:11.5e}  {speedup:16.3f}",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "method",
                "particles",
                "mesh_size",
                "mesh_multiplier",
                "spline_order",
                "median_seconds",
                "minimum_seconds",
                "speedup_vs_direct",
                "seed",
                "cell_length",
                "alpha",
                "real_cutoff",
                "reciprocal_cutoff",
                "neighbor_skin",
                "repeats",
                "warmups",
                "omp_num_threads",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "seed": args.seed,
                    "cell_length": row.get("cell_length", args.cell_length),
                    "alpha": args.alpha,
                    "real_cutoff": args.real_cutoff,
                    "reciprocal_cutoff": args.reciprocal_cutoff,
                    "neighbor_skin": args.neighbor_skin,
                    "repeats": args.repeats,
                    "warmups": args.warmups,
                    "omp_num_threads": thread_count,
                }
            )
    print(f"Wrote {args.output}")

    plot_output = args.plot_output or args.output.with_suffix(".png")
    write_plot(rows, plot_output)
    print(f"Wrote {plot_output}")


if __name__ == "__main__":
    main()
