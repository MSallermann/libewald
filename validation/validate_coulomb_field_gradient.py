"""Validate the periodic Coulomb field gradient by target-position differences."""

from __future__ import annotations

import libewald
import numpy as np


def main() -> None:
    alpha = 0.72
    cell = libewald.PeriodicCell(
        np.array(
            [
                [5.1, 0.3, -0.2],
                [0.0, 4.8, 0.4],
                [0.0, 0.0, 5.4],
            ]
        )
    )
    positions = np.array(
        [
            [0.4, 0.7, 0.2],  # Zero-source probe at which the field is measured.
            [1.3, 0.2, 1.1],
            [2.4, 1.8, 0.6],
        ]
    )
    charges = np.array([0.0, 0.8, -0.2])
    zero_mode = libewald.CoulombFieldZeroModeContext(
        total_dipole=(charges[:, None] * positions).sum(axis=0),
        volume=cell.volume,
    )
    field_kernel = libewald.CoulombFieldKernel(alpha)
    gradient_kernel = libewald.CoulombFieldGradientKernel(alpha)
    real_cutoff = 7.0
    reciprocal_cutoff = 7.0

    gradient = libewald.ewald_sum(
        cell,
        gradient_kernel,
        positions,
        charges,
        real_cutoff,
        reciprocal_cutoff,
    )[0]

    approximations: list[np.ndarray] = []
    for step in (2.0e-3, 1.0e-3, 5.0e-4):
        finite_difference = np.empty((3, 3))
        for derivative_axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[0, derivative_axis] += step
            minus[0, derivative_axis] -= step
            field_plus = libewald.ewald_sum(
                cell,
                field_kernel,
                plus,
                charges,
                real_cutoff,
                reciprocal_cutoff,
                zero_mode,
            )[0]
            field_minus = libewald.ewald_sum(
                cell,
                field_kernel,
                minus,
                charges,
                real_cutoff,
                reciprocal_cutoff,
                zero_mode,
            )[0]
            finite_difference[:, derivative_axis] = (field_plus - field_minus) / (2.0 * step)
        approximations.append(finite_difference)
        error = np.max(np.abs(finite_difference - gradient))
        print(f"h={step:.1e}: max error={error:.6e}")

    richardson = (4.0 * approximations[-1] - approximations[-2]) / 3.0
    final_error = np.max(np.abs(richardson - gradient))
    print(f"Richardson max error={final_error:.6e}")
    if final_error > 2.0e-8:
        raise SystemExit("Coulomb field-gradient validation failed")


if __name__ == "__main__":
    main()
