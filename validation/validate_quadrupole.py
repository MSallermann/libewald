"""Validate the quadrupole Ewald sum using finite differences of dipole sums.

Opposite dipoles separated along a vector converge to a rank-two quadrupole.
A centered difference of their field at two observation points then contracts
the quadrupole field gradient with a second rank-two test tensor.
"""

from __future__ import annotations

from _plots import finite_difference_plot, output_prefix

import libewald
import numpy as np


def dipole_finite_difference(
    cell: np.ndarray,
    alpha: float,
    observation: np.ndarray,
    source_position: np.ndarray,
    test_left: np.ndarray,
    test_right: np.ndarray,
    source_left: np.ndarray,
    source_right: np.ndarray,
    step: float,
    real_space_cutoff: float,
    reciprocal_space_cutoff: float,
) -> float:
    """Approximate a quadrupole contraction using two dipole differences."""
    positions = np.stack(
        [
            observation + 0.5 * step * test_right,
            observation - 0.5 * step * test_right,
            source_position - 0.5 * step * source_right,
            source_position + 0.5 * step * source_right,
        ]
    )
    dipoles = np.stack(
        [
            np.zeros(3),
            np.zeros(3),
            source_left / step,
            -source_left / step,
        ]
    )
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
    field_derivative = (fields[0] - fields[1]) / step
    return float(np.dot(test_left, field_derivative))


def main() -> None:
    """Compare a quadrupole Ewald contraction with dipole-pair limits."""
    output = output_prefix(__doc__, "quadrupole")
    cell = np.asarray(np.eye(3) * 5.0)
    alpha = 0.8
    real_space_cutoff = 7.0
    reciprocal_space_cutoff = 7.0

    observation = np.array([0.6, 0.8, 1.0])
    source_position = np.array([2.4, 1.7, 3.1])
    test_left = np.array([0.7, -0.4, 0.5])
    test_right = np.array([-0.2, 0.6, 0.3])
    source_left = np.array([-0.3, 0.8, 0.6])
    source_right = np.array([0.5, 0.1, -0.7])

    test_quadrupole = np.outer(test_left, test_right)
    source_quadrupole = np.outer(source_left, source_right)
    positions = np.stack([observation, source_position])
    quadrupoles = np.stack([np.zeros((3, 3)), source_quadrupole])
    gradients_plan_executor = libewald.Executor(threads=1)
    gradients_plan = libewald.PreparedPlan(
        cell,
        [
            libewald.MultipoleKernel(
                alpha,
                multipole_order=2,
                derivative_order=2,
                convention="raw_derivative",
            )
        ],
        real_space_cutoff,
        reciprocal_space_cutoff,
        gradients_plan_executor,
    )
    gradients_plan_workspace = gradients_plan.make_workspace(gradients_plan_executor)
    gradients = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    gradients_plan.evaluate_into(
        positions,
        quadrupoles,
        [gradients],
        gradients_plan_workspace,
        gradients_plan_executor,
        contexts=[
            libewald.MultipoleZeroModeContext([0, 0, 0], abs(np.linalg.det(cell)))
        ],
    )
    quadrupole_contraction = float(np.sum(test_quadrupole * gradients[0]))

    steps = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
    differences = [
        dipole_finite_difference(
            cell,
            alpha,
            observation,
            source_position,
            test_left,
            test_right,
            source_left,
            source_right,
            step,
            real_space_cutoff,
            reciprocal_space_cutoff,
        )
        for step in steps
    ]

    print(f"Quadrupole Ewald contraction: {quadrupole_contraction:.12e}\n")
    print("Centered dipole finite differences")
    print("  step          value              absolute error")
    for step, value in zip(steps, differences):
        print(
            f" {step:6.3f}   {value: .12e}   {abs(value - quadrupole_contraction):.6e}"
        )

    richardson = [
        (4.0 * differences[index + 1] - differences[index]) / 3.0
        for index in range(len(differences) - 1)
    ]
    print("\nRichardson extrapolation (step h combines centered values at 2h and h)")
    print("  step          value              absolute error")
    for step, value in zip(steps[1:], richardson):
        print(
            f" {step:6.3f}   {value: .12e}   {abs(value - quadrupole_contraction):.6e}"
        )

    finite_difference_plot(
        output,
        "Quadrupole Ewald validation",
        "Dipole-pair differences",
        steps,
        differences,
        richardson,
        quadrupole_contraction,
    )

    error = abs(richardson[-1] - quadrupole_contraction)
    if error > 2.0e-8:
        raise SystemExit("quadrupole validation failed")


if __name__ == "__main__":
    main()
