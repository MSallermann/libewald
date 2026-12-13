"""Choose a particle-mesh grid and spline order from dipole-field convergence.

The script keeps the Ewald splitting and both cutoffs fixed while refining the
mesh. For each spline order it estimates the remaining field error from three
successive particle-mesh evaluations, then selects the least expensive tested
setting whose estimate is below ``--target``. A direct Ewald evaluation is
also reported as a diagnostic; it is not used to make the selection.

Run from the repository root, for example::

    python validation/estimate_particle_mesh_dipole.py --target 1e-4

The selected settings and all convergence measurements are written to CSV and
the estimate/reference comparison is written to PNG.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Read the dipole study parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cell-length", type=float, default=6.0)
    parser.add_argument("--minimum-separation", type=float, default=0.4)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--real-cutoff", type=float, default=5.0)
    parser.add_argument("--reciprocal-cutoff", type=float, default=3.5)
    parser.add_argument("--external-permittivity", type=float, default=1.0)
    parser.add_argument("--target", type=float, default=1.0e-4)
    parser.add_argument(
        "--mesh-sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32]
    )
    parser.add_argument(
        "--spline-orders", type=int, nargs="+", default=list(range(1, 9))
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("validation/results/particle_mesh_dipole_estimate"),
    )
    args = parser.parse_args()
    if args.particles < 2 or args.seed < 0:
        parser.error("--particles must be at least 2 and --seed must be nonnegative")
    if args.target <= 0.0 or not np.isfinite(args.target):
        parser.error("--target must be positive and finite")
    if any(size < 2 for size in args.mesh_sizes):
        parser.error("mesh sizes must be at least 2")
    if any(order < 1 or order > 8 for order in args.spline_orders):
        parser.error("spline orders must be between 1 and 8")
    args.mesh_sizes = sorted(set(args.mesh_sizes))
    args.spline_orders = sorted(set(args.spline_orders))
    nyquist = np.pi * min(args.mesh_sizes) / args.cell_length
    if args.reciprocal_cutoff >= nyquist:
        parser.error(
            f"reciprocal cutoff must be below the smallest grid's Nyquist limit ({nyquist:g})"
        )
    return args


def make_configuration(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Generate separated positions and random Cartesian dipoles."""
    rng = np.random.default_rng(args.seed)
    positions = np.empty((args.particles, 3))
    for index in range(args.particles):
        for _ in range(10000):
            candidate = rng.uniform(0.0, args.cell_length, size=3)
            displacement = candidate - positions[:index]
            displacement -= args.cell_length * np.rint(displacement / args.cell_length)
            if np.all(np.linalg.norm(displacement, axis=1) >= args.minimum_separation):
                positions[index] = candidate
                break
        else:
            raise ValueError(
                "could not place particles; reduce count or minimum separation"
            )
    return positions, rng.normal(size=(args.particles, 3))


def geometric_tail(
    first: np.ndarray, second: np.ndarray, third: np.ndarray
) -> tuple[float, float, float]:
    """Return successive RMS differences, ratio, and the finest tail estimate."""
    first_difference = float(np.sqrt(np.mean((second - first) ** 2)))
    second_difference = float(np.sqrt(np.mean((third - second) ** 2)))
    if first_difference == 0.0:
        return (
            first_difference,
            second_difference,
            0.0 if second_difference == 0.0 else np.inf,
        )
    ratio = second_difference / first_difference
    if not np.isfinite(ratio) or ratio >= 1.0:
        return first_difference, second_difference, np.inf
    return (
        first_difference,
        second_difference,
        second_difference * ratio / (1.0 - ratio),
    )


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    """Evaluate all mesh/order candidates and choose the first converged one."""
    import libewald

    positions, dipoles = make_configuration(args)
    cell = np.asarray(np.eye(3) * args.cell_length)
    kernel = libewald.MultipoleKernel(args.alpha, multipole_order=1, derivative_order=1)
    zero_mode = libewald.MultipoleZeroModeContext(
        total_dipole=dipoles.sum(axis=0),
        volume=abs(np.linalg.det(cell)),
        external_permittivity=args.external_permittivity,
    )
    cutoffs = (args.real_cutoff, args.reciprocal_cutoff)
    direct_plan_executor = libewald.Executor(threads=1)
    direct_plan = libewald.PreparedPlan(
        cell, [kernel], cutoffs[0], cutoffs[1], direct_plan_executor
    )
    direct_plan_workspace = direct_plan.make_workspace(direct_plan_executor)
    direct = np.empty(
        (
            len(positions),
            3,
        )
    )
    direct_plan.evaluate_into(
        positions,
        dipoles,
        [direct],
        direct_plan_workspace,
        direct_plan_executor,
        contexts=[zero_mode],
    )
    direct *= -1  # E = -grad(phi).
    rows: list[dict[str, object]] = []
    selected: dict[int, dict[str, object]] = {}

    for order in args.spline_orders:
        fields = []
        for size in args.mesh_sizes:
            grid = (size, size, size)
            field_plan_executor = libewald.Executor(threads=1)
            field_plan = libewald.PreparedPlan(
                cell,
                [kernel],
                cutoffs[0],
                cutoffs[1],
                field_plan_executor,
                grid=grid,
                spline_order=order,
            )
            field_plan_workspace = field_plan.make_workspace(field_plan_executor)
            field = np.empty(
                (
                    len(positions),
                    3,
                )
            )
            field_plan.evaluate_into(
                positions,
                dipoles,
                [field],
                field_plan_workspace,
                field_plan_executor,
                contexts=[zero_mode],
            )
            field *= -1  # E = -grad(phi).
            fields.append(field)
            rows.append(
                {
                    "spline_order": order,
                    "mesh_size": size,
                    "coarse_to_medium_rms": np.nan,
                    "medium_to_fine_rms": np.nan,
                    "ratio": np.nan,
                    "estimated_fine_error": np.nan,
                    "direct_rms_absolute_error": float(
                        np.sqrt(np.mean((field - direct) ** 2))
                    ),
                    "selected": False,
                }
            )

        for index in range(2, len(fields)):
            first, second, third = fields[index - 2 : index + 1]
            d1, d2, estimate = geometric_tail(first, second, third)
            ratio = d2 / d1 if d1 > 0.0 else (0.0 if d2 == 0.0 else np.inf)
            row = rows[-len(fields) + index]
            row.update(
                {
                    "coarse_to_medium_rms": d1,
                    "medium_to_fine_rms": d2,
                    "ratio": ratio,
                    "estimated_fine_error": estimate,
                }
            )
            if order not in selected and estimate <= args.target:
                row["selected"] = True
                selected[order] = row

    for order in args.spline_orders:
        choice = selected.get(order)
        if choice is None:
            print(f"order {order}: no tested mesh reached target {args.target:.3e}")
        else:
            print(
                f"order {order}: mesh {choice['mesh_size']} "
                f"estimated field error {choice['estimated_fine_error']:.3e} "
                f"(direct check {choice['direct_rms_absolute_error']:.3e})"
            )
    return rows


def save_results(args: argparse.Namespace, rows: list[dict[str, object]]) -> None:
    """Write the candidate table and convergence plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(f"{args.output}.csv")
    png_path = Path(f"{args.output}.png")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    for order in args.spline_orders:
        order_rows = [row for row in rows if row["spline_order"] == order]
        mesh = [row["mesh_size"] for row in order_rows]
        estimated = [row["estimated_fine_error"] for row in order_rows]
        direct = [row["direct_rms_absolute_error"] for row in order_rows]
        axis.plot(mesh, estimated, "o-", label=f"order {order} estimate")
        axis.plot(mesh, direct, "x--", alpha=0.6, label=f"order {order} direct")
    axis.axhline(args.target, color="black", linestyle=":", label="target")
    axis.set(xlabel="Mesh points per axis", ylabel="Field error", yscale="log")
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {png_path} and {csv_path}")


def main() -> None:
    """Run the dipole parameter study."""
    args = parse_arguments()
    save_results(args, run(args))


if __name__ == "__main__":
    main()
