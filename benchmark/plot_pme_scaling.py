"""Plot PME source-count scaling and derivative-bundle speedups from a saved CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

COLORS = {"cartesian": "#3565A3", "symmetric": "#008477", "tesseral": "#D98116"}


def write_plots(source: Path, destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No benchmark rows in {source}")
    ranks = sorted({int(row["rank"]) for row in rows})
    backends = sorted(
        {(row["backend"], row["precision"], row["threads"]) for row in rows}
    )
    workloads = [
        ("gradient", "Gradient", "median_seconds", "Median evaluation time [ms]"),
        (
            "derivatives",
            "Potential + gradient + Hessian",
            "median_seconds",
            "Median evaluation time [ms]",
        ),
        (
            "speedup",
            "Derivative bundle speedup",
            "bundle_speedup",
            "Independent / bundle time",
        ),
    ]
    destination.mkdir(parents=True, exist_ok=True)
    for plot_name, title, metric, ylabel in workloads:
        figure, axes = plt.subplots(
            len(backends),
            len(ranks),
            figsize=(3.6 * len(ranks), 3.5 * len(backends)),
            squeeze=False,
            sharey="col",
            constrained_layout=True,
        )
        for row_index, (backend, precision, thread_count) in enumerate(backends):
            for column, rank in enumerate(ranks):
                axis = axes[row_index, column]
                selected = [
                    row
                    for row in rows
                    if row["backend"] == backend
                    and row["precision"] == precision
                    and row["threads"] == thread_count
                    and int(row["rank"]) == rank
                ]
                variants = (
                    ("gradient",)
                    if plot_name == "gradient"
                    else (
                        ("bundle_0_2",)
                        if plot_name == "speedup"
                        else ("bundle_0_2", "independent_0_2")
                    )
                )
                for representation, color in COLORS.items():
                    for workload in variants:
                        series = sorted(
                            (
                                row
                                for row in selected
                                if row["representation"] == representation
                                and row["workload"] == workload
                            ),
                            key=lambda row: int(row["sources"]),
                        )
                        if not series:
                            continue
                        label = representation
                        if plot_name == "derivatives":
                            label += " · " + (
                                "bundle" if workload == "bundle_0_2" else "independent"
                            )
                        axis.plot(
                            [int(row["sources"]) for row in series],
                            [
                                float(row[metric])
                                * (1000 if metric == "median_seconds" else 1)
                                for row in series
                            ],
                            color=color,
                            marker="o",
                            linestyle="--" if workload == "independent_0_2" else "-",
                            label=label,
                        )
                threads = f", {thread_count} threads" if backend == "cpu" else ""
                axis.set_title(f"Rank {rank} · {backend.upper()} {precision}{threads}")
                axis.set_xlabel("Number of sources")
                axis.set_ylabel(ylabel)
                axis.set_xscale("log", base=2)
                if plot_name == "speedup":
                    axis.axhline(1, color="gray", linewidth=0.8)
                else:
                    axis.set_yscale("log")
                axis.grid(alpha=0.25, which="both")
                source_counts = sorted({int(row["sources"]) for row in selected})
                axis.set_xticks(source_counts, [str(count) for count in source_counts])
        figure.suptitle(
            title
            + " · prepared PME\nConstant density and approximately constant mesh spacing"
        )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=3,
            fontsize=9,
        )
        output = destination / f"pme_{plot_name}.png"
        figure.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(figure)
        print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    write_plots(args.input, args.output_dir or args.input.parent)


if __name__ == "__main__":
    main()
