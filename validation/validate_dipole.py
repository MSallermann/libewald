"""Validate the dipole Ewald sum using finite differences of Coulomb sums.

A pair of opposite charges separated by a small vector represents a point
dipole in the zero-separation limit.  A second centered difference at the
observation point contracts the resulting electric field with a test dipole.
"""

from __future__ import annotations

from _plots import finite_difference_plot, output_prefix

import libewald
import numpy as np


def coulomb_finite_difference(
    cell: np.ndarray,
    alpha: float,
    observation: np.ndarray,
    source_position: np.ndarray,
    test_dipole: np.ndarray,
    source_dipole: np.ndarray,
    step: float,
    real_space_cutoff: float,
    reciprocal_space_cutoff: float,
) -> float:
    """Approximate ``-test_dipole dot electric_field`` with charge pairs."""
    positions = np.stack(
        [
            observation + 0.5 * step * test_dipole,
            observation - 0.5 * step * test_dipole,
            source_position + 0.5 * step * source_dipole,
            source_position - 0.5 * step * source_dipole,
        ]
    )
    charges = np.array([0.0, 0.0, 1.0 / step, -1.0 / step])
    potentials_plan_executor = libewald.Executor(threads=1)
    potentials_plan = libewald.PreparedPlan(
        cell,
        [libewald.CoulombPotentialKernel(alpha)],
        real_space_cutoff,
        reciprocal_space_cutoff,
        potentials_plan_executor,
    )
    potentials_plan_workspace = potentials_plan.make_workspace(potentials_plan_executor)
    potentials = np.empty((len(positions),))
    potentials_plan.evaluate_into(
        positions,
        charges,
        [potentials],
        potentials_plan_workspace,
        potentials_plan_executor,
        contexts=[None],
    )
    # grad(phi) = -E, hence this centered directional derivative tends to
    # -test_dipole dot E as step tends to zero.
    return float((potentials[0] - potentials[1]) / step)


def main() -> None:
    """Compare a dipole Ewald contraction with Coulomb charge-pair limits."""
    output = output_prefix(__doc__, "dipole")
    cell = np.asarray(np.eye(3) * 5.0)
    alpha = 0.8
    real_space_cutoff = 7.0
    reciprocal_space_cutoff = 7.0

    observation = np.array([0.6, 0.8, 1.0])
    source_position = np.array([2.4, 1.7, 3.1])
    test_dipole = np.array([0.7, -0.4, 0.5])
    source_dipole = np.array([-0.3, 0.8, 0.6])

    positions = np.stack([observation, source_position])
    dipoles = np.stack([np.zeros(3), source_dipole])
    zero_mode = libewald.MultipoleZeroModeContext(
        total_dipole=np.sum(dipoles, axis=0), volume=abs(np.linalg.det(cell))
    )
    fields_plan_executor = libewald.Executor(threads=1)
    fields_plan = libewald.PreparedPlan(
        cell,
        [libewald.MultipoleKernel(alpha, multipole_order=1, derivative_order=1)],
        real_space_cutoff,
        reciprocal_space_cutoff,
        fields_plan_executor,
    )
    fields_plan_workspace = fields_plan.make_workspace(fields_plan_executor)
    fields = np.empty(
        (
            len(positions),
            3,
        )
    )
    fields_plan.evaluate_into(
        positions,
        dipoles,
        [fields],
        fields_plan_workspace,
        fields_plan_executor,
        contexts=[zero_mode],
    )
    fields *= -1  # E = -grad(phi).
    dipole_contraction = -float(np.dot(test_dipole, fields[0]))

    steps = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
    differences = [
        coulomb_finite_difference(
            cell,
            alpha,
            observation,
            source_position,
            test_dipole,
            source_dipole,
            step,
            real_space_cutoff,
            reciprocal_space_cutoff,
        )
        for step in steps
    ]

    print(f"Dipole Ewald contraction: {dipole_contraction:.12e}\n")
    print("Centered Coulomb finite differences")
    print("  step          value              absolute error")
    for step, value in zip(steps, differences):
        print(f" {step:6.3f}   {value: .12e}   {abs(value - dipole_contraction):.6e}")

    # Centered differences have O(h^2) error.  Combining successive values
    # removes that term and provides an O(h^4) Richardson estimate.
    richardson = [
        (4.0 * differences[index + 1] - differences[index]) / 3.0
        for index in range(len(differences) - 1)
    ]
    print("\nRichardson extrapolation (step h combines centered values at 2h and h)")
    print("  step          value              absolute error")
    for step, value in zip(steps[1:], richardson):
        print(f" {step:6.3f}   {value: .12e}   {abs(value - dipole_contraction):.6e}")

    finite_difference_plot(
        output,
        "Dipole Ewald validation",
        "Charge-pair differences",
        steps,
        differences,
        richardson,
        dipole_contraction,
    )

    error = abs(richardson[-1] - dipole_contraction)
    if error > 1.0e-8:
        raise SystemExit("dipole validation failed")


if __name__ == "__main__":
    main()
