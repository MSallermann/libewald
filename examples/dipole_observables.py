"""Compute energies, forces, and torques for a periodic charge-dipole system."""

from __future__ import annotations

import numpy as np

import libewald


LATTICE = np.eye(3) * (2.0 * np.pi)
CELL = libewald.PeriodicCell(LATTICE)
CELL_VOLUME = CELL.volume
REAL_SPACE_CUTOFF = 2.0
RECIPROCAL_SPACE_CUTOFF = 2.5
ALPHA = 0.8


def contexts(positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray):
    """Build the boundary data needed by the two Coulomb field kernels."""

    charge_dipole = np.sum(charges[:, None] * positions, axis=0)
    dipole_moment = np.sum(dipoles, axis=0)
    return (
        libewald.MultipoleZeroModeContext(
            charge_dipole, CELL_VOLUME, external_permittivity=np.inf
        ),
        libewald.MultipoleZeroModeContext(
            dipole_moment, CELL_VOLUME, external_permittivity=np.inf
        ),
    )


class Fields:
    """Prepare the five fields once and reuse their output buffers."""

    def __init__(self, particle_count: int):
        kernels = (
            libewald.CoulombPotentialKernel(ALPHA),
            libewald.MultipoleKernel(ALPHA, multipole_order=0, derivative_order=0),
            libewald.MultipoleKernel(ALPHA, multipole_order=0, derivative_order=1),
            libewald.MultipoleKernel(ALPHA, multipole_order=1, derivative_order=0),
            libewald.MultipoleKernel(ALPHA, multipole_order=1, derivative_order=1),
        )
        self.plans = [
            libewald.PreparedEwald(
                CELL,
                kernel,
                REAL_SPACE_CUTOFF,
                RECIPROCAL_SPACE_CUTOFF,
                particle_capacity=particle_count,
            )
            for kernel in kernels
        ]
        self.outputs = [
            np.empty((particle_count, *shape))
            for shape in ((), (3,), (3, 3), (3,), (3, 3))
        ]

    def evaluate(self, positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray):
        """Overwrite the retained arrays with the fields at these positions."""
        charge_context, dipole_context = contexts(positions, charges, dipoles)
        sources = (charges, charges, charges, dipoles, dipoles)
        zero_modes = (
            None,
            charge_context,
            charge_context,
            dipole_context,
            dipole_context,
        )
        for plan, source, output, context in zip(
            self.plans, sources, self.outputs, zero_modes
        ):
            plan.evaluate(positions, source, output, zero_mode_context=context)
        return self.outputs


def total_energy(
    evaluation: Fields, positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray
) -> float:
    """Return the mixed charge-dipole Ewald energy."""

    potential, charge_field, _, dipole_field, _ = evaluation.evaluate(
        positions, charges, dipoles
    )
    charge_energies = charges * potential
    charge_dipole_energies = -np.einsum("ni,ni->n", dipoles, charge_field)
    dipole_energies = -np.einsum("ni,ni->n", dipoles, dipole_field)
    return float(
        0.5 * np.sum(charge_energies)
        + np.sum(charge_dipole_energies)
        + 0.5 * np.sum(dipole_energies)
    )


def main() -> None:
    """Run the example and check one force and one torque by finite differences."""

    positions = np.array([[0.25, 0.10, 0.0], [1.75, 2.20, 0.0]])
    charges = np.array([1.0, -0.7])
    dipoles = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]])

    evaluation = Fields(len(charges))
    potential, charge_field, charge_gradient, dipole_field, dipole_gradient = (
        evaluation.evaluate(positions, charges, dipoles)
    )
    electric_field = charge_field + dipole_field
    field_gradient = charge_gradient + dipole_gradient
    charge_energies = charges * potential
    dipole_energies = -np.einsum("ni,ni->n", dipoles, electric_field)
    forces = charges[:, None] * electric_field + np.einsum(
        "ni,nij->nj", dipoles, field_gradient
    )
    torques = np.cross(dipoles, electric_field)
    source_gradients = -electric_field  # dU/dp for U = -p dot E

    step = 1.0e-5
    positions_plus = positions.copy()
    positions_minus = positions.copy()
    positions_plus[0, 0] += step
    positions_minus[0, 0] -= step
    finite_difference_force = -(
        total_energy(evaluation, positions_plus, charges, dipoles)
        - total_energy(evaluation, positions_minus, charges, dipoles)
    ) / (2.0 * step)

    dipoles_plus = dipoles.copy()
    dipoles_minus = dipoles.copy()
    cosine, sine = np.cos(step), np.sin(step)
    x, y = dipoles[0, 0], dipoles[0, 1]
    dipoles_plus[0, 0], dipoles_plus[0, 1] = (
        cosine * x - sine * y,
        sine * x + cosine * y,
    )
    cosine, sine = np.cos(-step), np.sin(-step)
    dipoles_minus[0, 0], dipoles_minus[0, 1] = (
        cosine * x - sine * y,
        sine * x + cosine * y,
    )
    finite_difference_torque = -(
        total_energy(evaluation, positions, charges, dipoles_plus)
        - total_energy(evaluation, positions, charges, dipoles_minus)
    ) / (2.0 * step)

    np.set_printoptions(precision=12, suppress=False)
    print("Mixed charge-dipole Ewald observables")
    for particle in range(len(charges)):
        print(f"particle {particle}:")
        print(f"  charge energy = {charge_energies[particle]:.12e}")
        print(f"  local dipole energy = {dipole_energies[particle]:.12e}")
        print(f"  force = {forces[particle]}")
        print(f"  torque = {torques[particle]}")
        print(f"  dipole source gradient = {source_gradients[particle]}")
    print(
        f"total energy = {total_energy(evaluation, positions, charges, dipoles):.12e}"
    )
    print(
        "particle 0 x force: "
        f"analytic = {forces[0, 0]:.12e}, finite difference = {finite_difference_force:.12e}"
    )
    print(
        "particle 0 z torque: "
        f"analytic = {torques[0, 2]:.12e}, finite difference = {finite_difference_torque:.12e}"
    )


if __name__ == "__main__":
    main()
