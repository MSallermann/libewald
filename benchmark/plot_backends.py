"""Plot CPU/GPU comparisons or GPU PME stages from benchmark_backends CSV output."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def write_plot(input_path: Path, output_path: Path) -> None:
    """Show median and minimum runtimes on separate, linear method axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with input_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Benchmark CSV is empty")
    if "stage" in rows[0]:
        stages = [row for row in rows if row["stage"] != "total_gpu"]
        total = next(row for row in rows if row["stage"] == "total_gpu")
        labels = {
            "clear_mesh": "Clear mesh",
            "spread_particles": "Spread particles",
            "forward_fft": "Forward FFT",
            "reciprocal_modes": "Reciprocal operators",
            "inverse_fft": "Inverse FFT",
            "gather_particles": "Gather particles",
            "real_space": "Real space",
            "self_and_zero": "Self + zero mode",
        }
        means = [1000 * float(row["mean_seconds"]) for row in stages]
        figure, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
        bars = axis.barh(
            [labels[row["stage"]] for row in stages], means,
            color=["#D98116" if row["stage"] == "spread_particles" else "#008477"
                   for row in stages],
        )
        axis.bar_label(bars, labels=[
            f"{value:.3f} ms ({100 * float(row['fraction_of_mean_total']):.1f}%)"
            for row, value in zip(stages, means)
        ], padding=5, fontsize=10)
        axis.invert_yaxis()
        axis.set(xlabel="Mean CUDA stream time [ms]", xlim=(0, max(means) * 1.4))
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.2)
        figure.suptitle(
            f"GPU PME stages — {total['particles']} dipoles, {total['precision']} precision\n"
            f"{total['mesh_size']}³ mesh · order {total['spline_order']} · {total['cuda_device']}",
            fontsize=13,
        )
        gpu_ms = 1000 * float(total["mean_seconds"])
        wall_ms = 1000 * float(total["uninstrumented_wall_median_seconds"])
        axis.set_title(
            f"GPU total: {gpu_ms:.3f} ms mean; normal PME wall time: {wall_ms:.3f} ms median\n"
            f"{total['repeats']} evaluations; no synchronization between stages; setup/transfers excluded",
            fontsize=10, pad=12,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180)
        plt.close(figure)
        return
    keys = [(row["method"], row["backend"], int(row["threads"])) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Expected one row per method/backend/thread-count combination")
    for key in ("particles", "precision", "kernel", "repeats"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Cannot mix different {key} values in one comparison")

    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    colors = {"openmp": "#3565A3", "cuda": "#008477"}
    for axis, method, title in zip(
        axes, ("direct", "particle_mesh"), ("Direct Ewald", "PME")
    ):
        selected = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: (row["backend"] == "cuda", int(row["threads"])),
        )
        if not selected:
            raise ValueError(f"Missing {method} measurements")
        if method == "particle_mesh":
            settings = {(row["mesh_size"], row["spline_order"]) for row in selected}
            if len(settings) != 1:
                raise ValueError("Expected one PME mesh and spline order")
            mesh, order = next(iter(settings))
            title += f" — {mesh}³ mesh, spline order {order}"
        x = list(range(len(selected)))
        medians = [1000 * float(row["median_seconds"]) for row in selected]
        minima = [1000 * float(row["minimum_seconds"]) for row in selected]
        bars = axis.bar(
            x, medians, width=0.65,
            color=[colors[row["backend"]] for row in selected],
        )
        axis.vlines(x, minima, medians, colors="#D98116", linewidth=2)
        axis.scatter(
            x, minima, marker="D", s=28, color="#D98116",
            edgecolors="white", linewidths=0.5, zorder=3,
        )
        axis.bar_label(
            bars, labels=[f"{value:.2f}" for value in medians], padding=5, fontsize=10
        )
        labels = [
            "CUDA" if row["backend"] == "cuda"
            else f"OMP\n{row['threads']} thread" + ("s" if row["threads"] != "1" else "")
            for row in selected
        ]
        axis.set_xticks(x, labels)
        axis.set_ylim(0, max(medians) * 1.18)
        axis.set_ylabel("Time per evaluation [ms]")
        axis.set_title(title, fontsize=12, pad=12)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)

    first = rows[0]
    figure.suptitle(
        f"{first['particles']} dipoles · {first['precision']} precision · prepared evaluation",
        fontsize=16,
    )
    figure.legend(
        handles=[
            Patch(color=colors["openmp"], label="OpenMP median"),
            Patch(color=colors["cuda"], label="CUDA median"),
            Line2D([], [], marker="D", color="#D98116", linestyle="none",
                   label="Minimum (not an error bar)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=3, frameon=False,
    )
    figure.text(
        0.5, 0.035,
        f"{first['repeats']} timed evaluations; setup and transfers excluded; "
        "GPU completion included. Separate y-axis scales.",
        ha="center", fontsize=10,
    )
    figure.text(0.5, 0.005, first["cuda_device"], ha="center", fontsize=10, color="#555555")
    figure.tight_layout(rect=(0, 0.15, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="benchmark_backends CSV")
    parser.add_argument("--output", type=Path, help="PNG path (default: input with .png suffix)")
    args = parser.parse_args()
    output = args.output or args.input.with_suffix(".png")
    write_plot(args.input, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
