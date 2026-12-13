"""Compare dipole--dipole particle-mesh Ewald with direct Ewald.

Run from the repository root with ``python validation/validate_particle_mesh_dipole.py``.
The script writes one PNG and one CSV under ``validation/results``. The direct
and mesh calculations use the same dipole zero-mode convention, so their
difference isolates the mesh approximation to the retained reciprocal modes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import libewald
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_arguments() -> argparse.Namespace:
    """Read sweep parameters and ensure the reciprocal cutoff fits every grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cell-length", type=float, default=6.0)
    parser.add_argument("--minimum-separation", type=float, default=0.4)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--real-cutoff", type=float, default=5.0)
    parser.add_argument("--reciprocal-cutoff", type=float, default=3.5)
    parser.add_argument("--external-permittivity", type=float, default=1.0)
    parser.add_argument(
        "--mesh-sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32]
    )
    parser.add_argument(
        "--spline-orders", type=int, nargs="+", default=list(range(1, 9))
    )
    parser.add_argument(
        "--shift-fractions",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 0.75, 1.0],
        help="translations along (1, 1, 1), in mesh-spacing units",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("validation/results/particle_mesh_dipole"),
        help="output filename prefix; .png and .csv are appended",
    )
    args = parser.parse_args()
    positive = (
        "cell_length",
        "minimum_separation",
        "alpha",
        "real_cutoff",
        "reciprocal_cutoff",
        "external_permittivity",
    )
    for name in positive:
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.particles < 2 or args.seed < 0:
        parser.error("--particles must be at least 2 and --seed must be nonnegative")
    if any(size < 2 for size in args.mesh_sizes):
        parser.error("mesh sizes must be at least 2")
    if any(order < 1 or order > 8 for order in args.spline_orders):
        parser.error("spline orders must be between 1 and 8")
    if any(not np.isfinite(shift) or shift < 0.0 for shift in args.shift_fractions):
        parser.error("shift fractions must be finite and nonnegative")
    if not any(shift > 0.0 for shift in args.shift_fractions):
        parser.error("provide at least one nonzero translation")
    args.mesh_sizes = sorted(set(args.mesh_sizes))
    args.spline_orders = sorted(set(args.spline_orders))
    args.shift_fractions = sorted({0.0, *args.shift_fractions})

    nyquist = np.pi * min(args.mesh_sizes) / args.cell_length
    if args.reciprocal_cutoff >= nyquist:
        parser.error(
            f"reciprocal cutoff must be below the smallest grid's Nyquist limit ({nyquist:g})"
        )
    if args.reciprocal_cutoff < 2.0 * np.pi / args.cell_length:
        parser.error("reciprocal cutoff must include at least the first nonzero mode")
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
    dipoles = rng.normal(size=(args.particles, 3))
    return positions, dipoles


def measure(
    mesh: np.ndarray,
    direct: np.ndarray,
    dipoles: np.ndarray,
    baseline_error: np.ndarray,
    reference_norm: float,
) -> dict[str, float]:
    """Measure field, interaction-energy, and translation errors."""
    if not np.all(np.isfinite(mesh)) or not np.all(np.isfinite(direct)):
        raise ValueError("Ewald evaluation returned nonfinite fields")
    error = mesh - direct
    energy_error = -0.5 * float(np.sum(dipoles * error))
    return {
        "relative_l2_error": float(np.linalg.norm(error) / reference_norm),
        "rms_absolute_error": float(np.sqrt(np.mean(error**2))),
        "max_absolute_error": float(np.max(np.abs(error))),
        "energy_error": energy_error,
        "absolute_energy_error": abs(energy_error),
        "relative_translation_sensitivity": float(
            np.linalg.norm(error - baseline_error) / reference_norm
        ),
    }


def run_sweep(args: argparse.Namespace) -> list[dict]:
    """Compare direct and mesh dipole fields over grids and spline orders."""
    positions, dipoles = make_configuration(args)
    cell = np.asarray(np.eye(3) * args.cell_length)
    kernel = libewald.MultipoleKernel(args.alpha, multipole_order=1, derivative_order=1)
    zero_mode = libewald.MultipoleZeroModeContext(
        total_dipole=dipoles.sum(axis=0),
        volume=abs(np.linalg.det(cell)),
        external_permittivity=args.external_permittivity,
    )

    direct_plan_executor = libewald.Executor(threads=1)
    direct_plan = libewald.PreparedPlan(
        cell, [kernel], args.real_cutoff, args.reciprocal_cutoff, direct_plan_executor
    )
    direct_plan_workspace = direct_plan.make_workspace(direct_plan_executor)

    def direct_sum(points: np.ndarray) -> np.ndarray:
        values = np.empty(
            (
                len(points),
                3,
            )
        )
        direct_plan.evaluate_into(
            points,
            dipoles,
            [values],
            direct_plan_workspace,
            direct_plan_executor,
            contexts=[zero_mode],
        )
        return -values  # E = -grad(phi).

    reference = direct_sum(positions)
    reference_norm = float(np.linalg.norm(reference))
    if not np.isfinite(reference_norm) or reference_norm == 0.0:
        raise ValueError(
            "reference norm must be finite and nonzero for relative errors"
        )
    metadata = {
        "seed": args.seed,
        "particles": args.particles,
        "cell_length": args.cell_length,
        "minimum_separation": args.minimum_separation,
        "alpha": args.alpha,
        "real_cutoff": args.real_cutoff,
        "reciprocal_cutoff": args.reciprocal_cutoff,
        "external_permittivity": args.external_permittivity,
        "reference_l2_norm": reference_norm,
        "reference_energy": -0.5 * float(np.sum(dipoles * reference)),
    }
    rows = []
    print(
        " mesh order    relative L2      RMS absolute     max absolute     |energy error|    shift sensitivity",
        flush=True,
    )
    for size in args.mesh_sizes:
        grid = (size, size, size)
        spacing = args.cell_length / size
        shifted_positions = [
            positions + fraction * spacing for fraction in args.shift_fractions
        ]
        direct_values = [reference] + [
            direct_sum(points) for points in shifted_positions[1:]
        ]
        for order in args.spline_orders:
            mesh_plan_executor = libewald.Executor(threads=1)
            mesh_plan = libewald.PreparedPlan(
                cell,
                [kernel],
                args.real_cutoff,
                args.reciprocal_cutoff,
                mesh_plan_executor,
                grid=grid,
                spline_order=order,
            )
            mesh_plan_workspace = mesh_plan.make_workspace(mesh_plan_executor)
            samples = []
            baseline_error = None
            for fraction, points, direct in zip(
                args.shift_fractions, shifted_positions, direct_values
            ):
                mesh = np.empty(
                    (
                        len(points),
                        3,
                    )
                )
                mesh_plan.evaluate_into(
                    points,
                    dipoles,
                    [mesh],
                    mesh_plan_workspace,
                    mesh_plan_executor,
                    contexts=[zero_mode],
                )
                mesh *= -1  # E = -grad(phi).
                if baseline_error is None:
                    baseline_error = mesh - direct
                samples.append(
                    {
                        **metadata,
                        "mesh_size": size,
                        "spline_order": order,
                        "shift_fraction": fraction,
                        "shift_x": fraction * spacing,
                        "shift_y": fraction * spacing,
                        "shift_z": fraction * spacing,
                        "direct_translation_relative_l2": float(
                            np.linalg.norm(direct - reference) / reference_norm
                        ),
                        **measure(
                            mesh, direct, dipoles, baseline_error, reference_norm
                        ),
                    }
                )
            rows.extend(samples)
            base = samples[0]
            sensitivity = max(
                row["relative_translation_sensitivity"] for row in samples
            )
            print(
                f" {size:4d} {order:5d}  {base['relative_l2_error']:14.6e}"
                f"  {base['rms_absolute_error']:14.6e}  {base['max_absolute_error']:14.6e}"
                f"  {base['absolute_energy_error']:14.6e}  {sensitivity:14.6e}",
                flush=True,
            )
    drift = max(row["direct_translation_relative_l2"] for row in rows)
    print(f"Maximum relative direct-Ewald translation drift: {drift:.6e}")
    return rows


def save_results(args: argparse.Namespace, rows: list[dict]) -> None:
    """Save translated samples as CSV and convergence panels as PNG."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(f"{args.output}.csv")
    png_path = Path(f"{args.output}.png")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for order in args.spline_orders:
        groups = [
            [
                row
                for row in rows
                if row["mesh_size"] == size and row["spline_order"] == order
            ]
            for size in args.mesh_sizes
        ]
        series = [
            [group[0]["relative_l2_error"] for group in groups],
            [group[0]["absolute_energy_error"] for group in groups],
            [
                max(row["relative_translation_sensitivity"] for row in group)
                for group in groups
            ],
        ]
        for ax, values in zip(axes, series):
            plotted = np.where(np.asarray(values) > 0.0, values, np.nan)
            ax.plot(
                args.mesh_sizes, plotted, "o-", label=f"Order {order}", markersize=4
            )

    titles = [
        "Dipole-field error (unshifted)",
        "Dipole interaction-energy error (unshifted)",
        "Maximum translation sensitivity",
    ]
    labels = [
        r"$\|E_{\rm mesh}-E_{\rm direct}\|_2/\|E_{\rm direct}\|_2$",
        r"$|\Delta U|$, $U=-\frac{1}{2}\sum_i p_i\cdot E_i$",
        r"$\max_\delta\|e(\delta)-e(0)\|_2/\|E_{\rm direct}\|_2$",
    ]
    for ax, title, label in zip(axes, titles, labels):
        ax.set(title=title, xlabel="Mesh points per axis", ylabel=label, yscale="log")
        ax.set_xticks(args.mesh_sizes)
        ax.grid(True, which="both", alpha=0.2)
    axes[0].legend(ncol=2, fontsize=8)
    shifts = ", ".join(f"{fraction:g}" for fraction in args.shift_fractions)
    fig.suptitle(
        f"Dipole particle-mesh vs direct Ewald — N={args.particles}, L={args.cell_length:g}, "
        f"seed={args.seed}\n"
        f"α={args.alpha:g}, real cutoff={args.real_cutoff:g}, reciprocal cutoff={args.reciprocal_cutoff:g}; "
        f"diagonal shifts/h: {shifts}",
        fontsize=11,
    )
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {png_path} and {csv_path}")


def main() -> None:
    """Run the diagnostic sweep without imposing an interpolation tolerance."""
    args = parse_arguments()
    save_results(args, run_sweep(args))


if __name__ == "__main__":
    main()
