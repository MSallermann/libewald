"""Plot a particle-mesh benchmark CSV.

The CSV may be produced by the prepared C++ benchmark or by the Python
convenience benchmark. For the C++ benchmark, run for example::

    python benchmark/plot_particle_mesh.py \
        benchmark/results/particle_mesh_cpp.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Read input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="benchmark CSV input path")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG output path (defaults to the input path with a .png suffix)",
    )
    return parser.parse_args()


def write_plot(input_path: Path, output_path: Path) -> None:
    """Read benchmark rows and write runtime and speedup panels."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "plotting requires matplotlib; install it with "
            "`python -m pip install -e '.[benchmark]'`"
        ) from error

    with input_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"benchmark CSV is empty: {input_path}")

    direct_rows = [row for row in rows if row["method"] == "direct"]
    mesh_rows = [
        row
        for row in rows
        if row["method"] in {"particle_mesh", "particle_mesh_prepared"}
    ]
    if not direct_rows or not mesh_rows:
        raise ValueError("benchmark CSV must contain direct and particle_mesh rows")

    particle_counts = sorted({int(row["particles"]) for row in direct_rows})
    has_multipliers = all(
        row.get("mesh_multiplier", "") not in {"", None} for row in mesh_rows
    )
    mesh_keys = sorted(
        {
            float(row["mesh_multiplier"] if has_multipliers else row["mesh_size"])
            for row in mesh_rows
        }
    )
    spline_orders = sorted({int(row["spline_order"]) for row in mesh_rows})
    direct = {
        int(row["particles"]): float(row["median_seconds"]) for row in direct_rows
    }
    mesh = {
        (
            row["method"],
            float(row["mesh_multiplier"] if has_multipliers else row["mesh_size"]),
            int(row["spline_order"]),
            int(row["particles"]),
        ): row
        for row in mesh_rows
    }
    methods = [("particle_mesh", "-", "prepared")]
    if any(row["method"] == "particle_mesh_prepared" for row in mesh_rows):
        methods.append(("particle_mesh_prepared", "--", "prepared"))

    figure, axes = plt.subplots(
        2,
        len(mesh_keys),
        squeeze=False,
        figsize=(5.0 * len(mesh_keys), 8.0),
        sharex="col",
        constrained_layout=True,
    )
    colors = plt.get_cmap("viridis")(
        np.linspace(0.15, 0.85, max(len(spline_orders), 1))
    )

    for column, mesh_key in enumerate(mesh_keys):
        runtime_axis = axes[0, column]
        speedup_axis = axes[1, column]
        runtime_axis.plot(
            particle_counts,
            [direct[count] for count in particle_counts],
            "k--o",
            label="direct",
            linewidth=1.5,
        )
        for color, order in zip(colors, spline_orders):
            for method, linestyle, label in methods:
                selected = [
                    mesh[(method, mesh_key, order, count)] for count in particle_counts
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

        title = (
            f"{mesh_key:g}× Nyquist-minimum mesh"
            if has_multipliers
            else f"{int(mesh_key)}³ mesh"
        )
        runtime_axis.set_title(title)
        runtime_axis.set_yscale("log")
        runtime_axis.set_ylabel("median runtime [s]")
        runtime_axis.grid(True, which="both", alpha=0.25)
        runtime_axis.legend()
        speedup_axis.axhline(1.0, color="k", linestyle="--", linewidth=1.0)
        speedup_axis.set_xlabel("particles")
        speedup_axis.set_ylabel("speedup vs direct")
        speedup_axis.set_yscale("log")
        speedup_axis.set_xticks(particle_counts)
        speedup_axis.grid(True, which="both", alpha=0.25)
        speedup_axis.legend()

    figure.suptitle("Direct and particle-mesh Ewald benchmark")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    """Create a PNG from the benchmark CSV."""
    arguments = parse_arguments()
    output = arguments.output or arguments.input.with_suffix(".png")
    write_plot(arguments.input, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
