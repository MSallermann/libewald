"""Validate analytical particle-mesh field strain derivatives against cell-strain differences.

The comparison keeps particle fractional coordinates fixed while applying each
independent cell strain. This checks the production analytical strain against
the same prepared particle-mesh field path, including mesh assignment and its
reciprocal correction.
"""

from __future__ import annotations

import argparse

import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Read the validation configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("dipole", "quadrupole", "both"), default="both"
    )
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--real-cutoff", type=float, default=2.0)
    parser.add_argument("--reciprocal-cutoff", type=float, default=1.1)
    parser.add_argument("--grid", type=int, default=7)
    parser.add_argument("--spline-order", type=int, default=4)
    parser.add_argument("--strain-step", type=float, default=1.0e-5)
    parser.add_argument("--tolerance", type=float, default=5.0e-7)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("--grid must be at least 2")
    if not 1 <= args.spline_order <= 8:
        parser.error("--spline-order must be between 1 and 8")
    if args.strain_step <= 0.0 or not np.isfinite(args.strain_step):
        parser.error("--strain-step must be positive and finite")
    if args.tolerance <= 0.0 or not np.isfinite(args.tolerance):
        parser.error("--tolerance must be positive and finite")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def make_cell() -> libewald.PeriodicCell:
    """Return a mildly triclinic cell so Cartesian and fractional strain differ."""
    lattice = np.array(
        [
            [2.0 * np.pi, 0.65, 0.30],
            [0.25, 2.0 * np.pi, 0.55],
            [0.15, 0.35, 2.0 * np.pi],
        ]
    )
    return libewald.PeriodicCell(lattice)


def make_sources(case: str) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed fractional positions and source tensors for one case."""
    if case == "dipole":
        fractions = np.array(
            [[0.137, 0.291, 0.419], [0.478, 0.623, 0.752], [0.816, 0.184, 0.935]]
        )
        sources = np.array([[0.8, -0.2, 0.3], [-0.4, 0.5, 0.1], [0.2, 0.3, -0.6]])
    else:
        fractions = np.array([[0.213, 0.347, 0.581], [0.694, 0.782, 0.126]])
        sources = np.empty((2, 3, 3))
        for row in range(3):
            for column in range(3):
                sources[0, row, column] = 0.12 * (row + 1) - 0.035 * (column + 1)
                sources[1, row, column] = -0.08 * (row + 1) + 0.025 * column
    return fractions, sources


def cartesian_positions(
    cell: libewald.PeriodicCell, fractions: np.ndarray
) -> np.ndarray:
    """Convert fractional positions to Cartesian positions."""
    return fractions @ np.asarray(cell.lattice).T


def make_context(
    case: str, cell: libewald.PeriodicCell, sources: np.ndarray
) -> object | None:
    """Build the dipole zero-mode context; higher derivatives have no context term."""
    if case == "quadrupole":
        return None
    return libewald.MultipoleZeroModeContext(
        total_dipole=np.sum(sources, axis=0),
        volume=cell.volume,
        external_permittivity=1.0,
    )


def evaluator(
    cell: libewald.PeriodicCell,
    case: str,
    args: argparse.Namespace,
    *,
    strain: bool = False,
) -> libewald.PreparedParticleMesh:
    """Prepare the requested kernel and mesh plan."""
    kernel = (
        libewald.MultipoleKernel(args.alpha, multipole_order=1, derivative_order=0)
        if case == "dipole"
        else libewald.MultipoleKernel(
            args.alpha,
            multipole_order=2,
            derivative_order=1,
            convention=libewald.MultipoleKernelConvention.raw_derivative,
        )
    )
    return libewald.PreparedParticleMesh(
        cell,
        libewald.StrainDerivativeKernel(kernel) if strain else kernel,
        args.real_cutoff,
        args.reciprocal_cutoff,
        libewald.GridShape(args.grid, args.grid, args.grid),
        spline_order=args.spline_order,
        fft_threads=1,
        threads=args.threads,
    )


def finite_difference_strain(
    cell: libewald.PeriodicCell,
    fractions: np.ndarray,
    sources: np.ndarray,
    case: str,
    args: argparse.Namespace,
) -> np.ndarray:
    """Differentiate every field component under A -> (I + epsilon) A."""
    lattice = np.asarray(cell.lattice)
    result = np.empty((*sources.shape, 3, 3))
    prepared = evaluator(cell, case, args)
    plus, minus = np.empty_like(sources), np.empty_like(sources)
    for row in range(3):
        for column in range(3):
            for sign, output in ((1.0, plus), (-1.0, minus)):
                deformation = np.eye(3)
                deformation[row, column] += sign * args.strain_step
                strained_cell = libewald.PeriodicCell(deformation @ lattice)
                positions = cartesian_positions(strained_cell, fractions)
                prepared.update_cell(strained_cell)
                prepared.evaluate(
                    positions,
                    sources,
                    output,
                    make_context(case, strained_cell, sources),
                )
            result[..., row, column] = (plus - minus) / (2.0 * args.strain_step)
    return result


def run_case(case: str, args: argparse.Namespace) -> float:
    """Run one case and return its maximum analytical/reference difference."""
    cell = make_cell()
    fractions, sources = make_sources(case)
    positions = cartesian_positions(cell, fractions)
    prepared = evaluator(cell, case, args, strain=True)
    analytical = np.empty((*sources.shape, 3, 3))
    prepared.evaluate(positions, sources, analytical, make_context(case, cell, sources))
    reference = finite_difference_strain(cell, fractions, sources, case, args)
    error = float(np.max(np.abs(analytical - reference)))
    print(f"{case:10s} max absolute error: {error:.6e}")
    if error > args.tolerance:
        raise SystemExit(f"{case} particle-mesh strain validation failed")
    return error


def main() -> None:
    """Validate dipole and/or quadrupole analytical particle-mesh field strain derivatives."""
    args = parse_arguments()
    global libewald
    try:
        import _core as libewald
    except ImportError:
        import libewald

    cases = ("dipole", "quadrupole") if args.case == "both" else (args.case,)
    for case in cases:
        run_case(case, args)


if __name__ == "__main__":
    main()
