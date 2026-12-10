"""Plot direct and PME timings for the multipole representations benchmark."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPRESENTATIONS = ("cartesian", "symmetric", "tesseral")
REPRESENTATION_LABELS = {
    "cartesian": "Cartesian",
    "symmetric": "Symmetric Cartesian",
    "tesseral": "Tesseral",
}
RANK_LABELS = {
    0: "rank 0",
    1: "rank 1",
    2: "rank 2",
    3: "rank 3",
    4: "rank 4",
}


def write_plot(input_path: Path, output_path: Path) -> None:
    """Read benchmark timings and write a combined OpenMP/CUDA figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with input_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"benchmark CSV is empty: {input_path}")

    methods = ("direct", "particle_mesh")
    ranks = sorted({int(row["rank"]) for row in rows})
    if not ranks:
        raise ValueError("benchmark CSV contains no multipole ranks")
    if set(REPRESENTATIONS) - {row["representation"] for row in rows}:
        raise ValueError("benchmark CSV is missing a multipole representation")

    openmp_threads = sorted(
        {int(row["threads"]) for row in rows if row["backend"] == "openmp"}
    )
    representation_colors = {
        "cartesian": "#3565A3",
        "symmetric": "#008477",
        "tesseral": "#D98116",
    }
    rank_colors = {
        rank: color
        for rank, color in zip(ranks, ("#3565A3", "#008477", "#D98116", "#8E44AD", "#555555"))
    }

    # Allocate one panel for every rank and one additional panel for the CUDA
    # comparison.  The maximum compiled rank is configurable, so this cannot
    # be fixed at the historical rank-0-to-rank-3 layout.
    rank_count = len(ranks)
    cuda_column = rank_count
    figure, axes = plt.subplots(
        2,
        rank_count + 1,
        figsize=(4.0 * (rank_count + 1), 8.5),
        constrained_layout=True,
        squeeze=False,
    )

    for row_index, method in enumerate(methods):
        method_label = "Direct Ewald" if method == "direct" else "Particle-mesh Ewald"
        for column, rank in enumerate(ranks):
            axis = axes[row_index][column]
            for representation in REPRESENTATIONS:
                selected = [
                    item
                    for item in rows
                    if item["method"] == method
                    and item["backend"] == "openmp"
                    and int(item["rank"]) == rank
                    and item["representation"] == representation
                ]
                selected.sort(key=lambda item: int(item["threads"]))
                if not selected:
                    continue
                axis.plot(
                    [int(item["threads"]) for item in selected],
                    [1000.0 * float(item["median_seconds"]) for item in selected],
                    marker="o",
                    linewidth=1.8,
                    color=representation_colors[representation],
                    label=REPRESENTATION_LABELS[representation],
                )
            axis.set_title(f"{method_label} · {RANK_LABELS.get(rank, f'rank {rank}')}")
            axis.set_xlabel("OpenMP threads")
            axis.set_ylabel("Median time [ms]")
            axis.set_xticks(openmp_threads)
            axis.set_yscale("log")
            axis.grid(axis="y", alpha=0.25, which="both")

        axis = axes[row_index][cuda_column]
        width = 0.8 / len(ranks)
        positions = list(range(len(REPRESENTATIONS)))
        for rank_index, rank in enumerate(ranks):
            values = []
            for representation in REPRESENTATIONS:
                selected = [
                    item
                    for item in rows
                    if item["method"] == method
                    and item["backend"] == "cuda"
                    and int(item["rank"]) == rank
                    and item["representation"] == representation
                ]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one CUDA row for {method}, rank {rank}, "
                        f"representation {representation}"
                    )
                values.append(1000.0 * float(selected[0]["median_seconds"]))
            offsets = [position - 0.4 + width / 2 + rank_index * width for position in positions]
            axis.bar(
                offsets,
                values,
                width=width,
                color=rank_colors[rank],
                label=RANK_LABELS.get(rank, f"rank {rank}"),
            )
        axis.set_title(f"{method_label} · CUDA")
        axis.set_xlabel("Representation")
        axis.set_ylabel("Median time [ms]")
        axis.set_xticks(positions, [REPRESENTATION_LABELS[item] for item in REPRESENTATIONS])
        axis.tick_params(axis="x", labelrotation=20)
        axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.25, which="both")

    first = rows[0]
    figure.suptitle(
        f"Multipole representation timings · {first['particles']} particles · "
        f"mesh {first['mesh_size']}³ · spline order {first['spline_order']}",
        fontsize=16,
    )
    figure.legend(
        handles=[
            Line2D([], [], color=representation_colors[item], marker="o", label=label)
            for item, label in REPRESENTATION_LABELS.items()
        ]
        + [
            Patch(color=rank_colors[rank], label=RANK_LABELS.get(rank, f"rank {rank}"))
            for rank in ranks
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=max(len(REPRESENTATIONS), len(ranks)),
        frameon=False,
    )
    figure.text(
        0.5,
        -0.075,
        "Median wall time; logarithmic y axes. OpenMP panels show thread scaling; "
        "CUDA panels show one device timing per rank and representation.",
        ha="center",
        fontsize=10,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="multipole representation benchmark CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG output path (defaults to the input path with a .png suffix)",
    )
    arguments = parser.parse_args()
    output = arguments.output or arguments.input.with_suffix(".png")
    write_plot(arguments.input, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
