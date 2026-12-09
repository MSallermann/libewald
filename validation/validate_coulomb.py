"""Validate the Coulomb Ewald sum using direct screened lattice sums.

For a neutral periodic cell, the Yukawa interaction approaches the Coulomb
interaction as the screening parameter kappa tends to zero.  The finite-kappa
Yukawa lattice sum is absolutely convergent, so it can be evaluated directly
without an Ewald decomposition.
"""

from __future__ import annotations

import itertools
import math

from _plots import coulomb_plot, output_prefix

import libewald
import numpy as np


def direct_yukawa_sum(
    positions: np.ndarray,
    charges: np.ndarray,
    cell_length: float,
    kappa: float,
    image_cutoff: int,
) -> np.ndarray:
    """Return direct Yukawa potentials from a cube of periodic images."""
    image_indices = np.asarray(
        list(itertools.product(range(-image_cutoff, image_cutoff + 1), repeat=3)),
        dtype=float,
    )
    image_shifts = cell_length * image_indices
    result = np.zeros(len(positions))

    for target, target_position in enumerate(positions):
        for source, source_position in enumerate(positions):
            displacements = target_position - source_position + image_shifts
            distances = np.linalg.norm(displacements, axis=1)

            # Omit only the source particle in the central cell.
            nonzero = distances > 0.0
            result[target] += charges[source] * np.sum(
                np.exp(-kappa * distances[nonzero]) / distances[nonzero]
            )

    return result


def extrapolate_at_zero(arguments: np.ndarray, values: list[np.ndarray]) -> np.ndarray:
    """Evaluate the interpolating polynomial through ``values`` at zero."""
    result = np.zeros_like(values[0])
    for index, argument in enumerate(arguments):
        weight = 1.0
        for other_index, other_argument in enumerate(arguments):
            if other_index != index:
                weight *= -other_argument / (argument - other_argument)
        result += weight * values[index]
    return result


def main() -> None:
    """Compare a Coulomb Ewald result with the kappa -> 0 direct limit."""
    output = output_prefix(__doc__, "coulomb")
    cell_length = 3.5
    cell = np.asarray(np.eye(3) * cell_length)
    positions = np.array([[0.2, 0.3, 0.4], [1.1, 1.4, 0.7]])
    charges = np.array([1.0, -1.0])
    alpha = 0.9

    if not math.isclose(float(np.sum(charges)), 0.0, abs_tol=1.0e-14):
        raise ValueError("the Coulomb regulator requires a neutral cell")

    coulomb_plan_executor = libewald.Executor(threads=1)
    coulomb_plan = libewald.PreparedPlan(
        cell, [libewald.CoulombPotentialKernel(alpha)], 6.0, 8.0, coulomb_plan_executor
    )
    coulomb_plan_workspace = coulomb_plan.make_workspace(coulomb_plan_executor)
    coulomb = np.empty((len(positions),))
    coulomb_plan.evaluate_into(
        positions,
        charges,
        [coulomb],
        coulomb_plan_workspace,
        coulomb_plan_executor,
        contexts=[None],
    )
    kappas = np.array([0.4, 0.3, 0.2])
    compensated_sums: list[np.ndarray] = []
    largest_tail_change = 0.0
    tail_changes: list[float] = []
    image_cutoffs: list[int] = []

    print("Direct Yukawa regulator")
    print(" kappa  half-width   max tail change       compensated potentials")
    for kappa in kappas:
        # Twelve screening lengths make the remaining Yukawa tail negligible.
        image_cutoff = max(12, math.ceil(12.0 / (kappa * cell_length)))
        coarse = direct_yukawa_sum(positions, charges, cell_length, kappa, image_cutoff)
        fine = direct_yukawa_sum(
            positions, charges, cell_length, kappa, image_cutoff + 3
        )
        tail_change = float(np.max(np.abs(fine - coarse)))
        largest_tail_change = max(largest_tail_change, tail_change)
        tail_changes.append(tail_change)
        image_cutoffs.append(image_cutoff + 3)

        # Omitting the central self pair leaves a universal +kappa*q_i term
        # relative to the periodic Coulomb potential.  After removing it, the
        # neutral-cell expansion contains only even powers of kappa.
        compensated = fine - kappa * charges
        compensated_sums.append(compensated)
        print(
            f" {kappa:5.2f}  {image_cutoff + 3:10d}"
            f"   {tail_change:15.6e}   {compensated}"
        )

    extrapolated = extrapolate_at_zero(kappas**2, compensated_sums)
    error = float(np.max(np.abs(extrapolated - coulomb)))

    print(f"\nCoulomb Ewald:       {coulomb}")
    print(f"Yukawa extrapolation: {extrapolated}")
    print(f"Maximum difference:   {error:.6e}")

    coulomb_plot(
        output,
        kappas,
        compensated_sums,
        coulomb,
        extrapolated,
        tail_changes,
        image_cutoffs,
    )

    if largest_tail_change > 2.0e-6:
        raise SystemExit("direct Yukawa image sum has not converged")
    if error > 2.0e-5:
        raise SystemExit("Coulomb validation failed")


if __name__ == "__main__":
    main()
