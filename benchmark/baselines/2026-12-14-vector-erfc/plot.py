"""Recreate source-count plots from the archived CSV measurements."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def multipoles(threads):
    rows = read(f"multipoles_{threads}_threads.csv")
    for stage in ("traversal", "packed_pairs"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for row, precision in enumerate(("double", "float")):
            for col, representation in enumerate(("cartesian", "symmetric", "tesseral")):
                ax = axes[row, col]
                for rank in range(6):
                    selected = [r for r in rows if r["precision"] == precision
                                and r["representation"] == representation
                                and int(r["rank"]) == rank and r["stage"] == stage]
                    lookup = {(int(r["sources"]), r["method"]): float(r["seconds"]) for r in selected}
                    counts = sorted({n for n, _ in lookup})
                    speedups = [lookup[n, "scalar"] / lookup[n, "batch_simd"] for n in counts]
                    ax.plot(counts, speedups, "o-", label=f"rank {rank}")
                ax.axhline(1, color="gray", ls="--", lw=1)
                ax.set_xscale("log", base=2)
                ax.set_xticks([256, 1024, 4096], ["256", "1,024", "4,096"])
                ax.set_title(f"{representation.capitalize()} · {precision}")
                ax.grid(alpha=.2)
                if row == 1:
                    ax.set_xlabel("Number of sources")
                if col == 0:
                    ax.set_ylabel("Speedup over scalar")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=6)
        stage_label = "Full real-space traversal" if stage == "traversal" else "Packed pair evaluation (serial)"
        fig.suptitle(f"Highway multipoles: {stage_label}\n{threads} traversal thread(s), batch 32, potential (D=0)")
        fig.tight_layout(rect=(0, .05, 1, .93))
        fig.savefig(ROOT / f"multipoles_{stage}_{threads}_threads.png", dpi=170)
        plt.close(fig)


def coulomb():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, precision in zip(axes, ("double", "float")):
        for threads, suffix in ((1, "one_thread"), (4, "four_threads")):
            before = read(f"before_{suffix}.csv")
            after = read(f"after_{suffix}.csv")
            def lookup(rows):
                return {(int(r["sources"]), r["stage"]): float(r["seconds"])
                        for r in rows if r["precision"] == precision
                        and r["batch_size"] == "32" and r["method"] == "batch_simd"}
            old, new = lookup(before), lookup(after)
            counts = [256, 1024, 4096]
            for stage, style in (("traversal", "o-"), ("packed_pairs", "s--")):
                ax.plot(counts, [old[n, stage] / new[n, stage] for n in counts], style,
                        label=f"{stage.replace('_', ' ')}, run {threads}T")
        ax.axhline(1, color="gray", ls="--", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([256, 1024, 4096], ["256", "1,024", "4,096"])
        ax.set_xlabel("Number of sources")
        ax.set_ylabel("Speedup over previous SIMD kernel")
        ax.set_title(precision)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Coulomb: Highway + vector erfc vs experimental SIMD + scalar erfc\nBatch size 32; packed-pair work is always serial")
    fig.tight_layout()
    fig.savefig(ROOT / "coulomb.png", dpi=170)
    plt.close(fig)

if __name__ == "__main__":
    multipoles(1)
    multipoles(4)
    coulomb()
