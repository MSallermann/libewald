"""Compare matching PME measurements; ratios above one mean the new run is faster."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from plot_pme_scaling import COLORS

KEY = (
    "sources",
    "rank",
    "representation",
    "backend",
    "precision",
    "threads",
    "workload",
)
SETTINGS = (
    "source_components",
    "mesh_size",
    "cell_length",
    "spline_order",
    "alpha",
    "real_cutoff",
    "reciprocal_cutoff",
    "neighbor_skin",
    "warmups",
    "repeats",
    "seed",
)


def read_run(path: Path) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(row[key] for key in KEY): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate cases in {path}")
    return indexed


def compare(before: Path, after: Path, destination: Path) -> None:
    old, new = read_run(before), read_run(after)
    if old.keys() != new.keys():
        raise ValueError("Benchmark case matrices do not match")
    rows = []
    for key, current in new.items():
        previous = old[key]
        if any(previous[name] != current[name] for name in SETTINGS):
            raise ValueError(f"Numerical or timing settings differ for {key}")
        rows.append(
            {
                **{name: current[name] for name in KEY},
                "before_seconds": previous["median_seconds"],
                "after_seconds": current["median_seconds"],
                "before_over_after": float(previous["median_seconds"])
                / float(current["median_seconds"]),
                "before_bundle_speedup": previous["bundle_speedup"],
                "after_bundle_speedup": current["bundle_speedup"],
            }
        )
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backends = sorted({(row["backend"], row["precision"]) for row in rows})
    ranks = sorted({int(row["rank"]) for row in rows})
    figure, axes = plt.subplots(
        len(backends),
        len(ranks),
        squeeze=False,
        figsize=(3.6 * len(ranks), 3.5 * len(backends)),
        constrained_layout=True,
    )
    for i, (backend, precision) in enumerate(backends):
        for j, rank in enumerate(ranks):
            axis = axes[i, j]
            for representation, color in COLORS.items():
                for workload, style, label in [
                    ("bundle_0_2", "-", "bundle"),
                    ("independent_0_2", "--", "independent control"),
                ]:
                    series = sorted(
                        (
                            row
                            for row in rows
                            if row["backend"] == backend
                            and row["precision"] == precision
                            and int(row["rank"]) == rank
                            and row["representation"] == representation
                            and row["workload"] == workload
                        ),
                        key=lambda row: int(row["sources"]),
                    )
                    axis.plot(
                        [int(row["sources"]) for row in series],
                        [row["before_over_after"] for row in series],
                        marker="o",
                        color=color,
                        linestyle=style,
                        label=f"{representation} · {label}",
                    )
            axis.axhline(1, color="gray", linewidth=0.8)
            axis.set_title(f"Rank {rank} · {backend.upper()} {precision}")
            axis.set_xlabel("Number of sources")
            axis.set_ylabel("Before / after evaluation time")
            axis.set_xscale("log", base=2)
            axis.set_yscale("log", base=2)
            counts = sorted({int(row["sources"]) for row in rows})
            axis.set_xticks(counts, [str(n) for n in counts])
            axis.grid(alpha=0.25, which="both")
    figure.suptitle(
        "Fused real-space evaluation · measured timing change\nAbove 1 = faster; dashed lines track unchanged independent evaluations"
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
    figure.savefig(
        destination / "pme_fusion_comparison.png", dpi=160, bbox_inches="tight"
    )
    plt.close(figure)
    print(destination / "comparison.csv")
    print(destination / "pme_fusion_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    compare(args.before, args.after, args.output_dir)


if __name__ == "__main__":
    main()
