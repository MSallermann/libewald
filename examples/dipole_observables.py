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
        libewald.CoulombFieldZeroModeContext(
            charge_dipole, CELL_VOLUME, external_permittivity=np.inf
        ),
        libewald.CoulombFieldZeroModeContext(
            dipole_moment, CELL_VOLUME, external_permittivity=np.inf
        ),
    )


def fields(positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray):
    """Evaluate the potential, electric fields, and field gradients."""

    charge_context, dipole_context = contexts(positions, charges, dipoles)
    charge_potential = libewald.ewald_sum(
        CELL,
        libewald.CoulombPotentialKernel(ALPHA),
        positions,
        charges,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
    )
    charge_field = libewald.ewald_sum(
        CELL,
        libewald.CoulombFieldKernel(ALPHA),
        positions,
        charges,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
        zero_mode_context=charge_context,
    )
    charge_gradient = libewald.ewald_sum(
        CELL,
        libewald.CoulombFieldGradientKernel(ALPHA),
        positions,
        charges,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
    )
    dipole_field = libewald.ewald_sum(
        CELL,
        libewald.DipoleFieldKernel(ALPHA),
        positions,
        dipoles,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
        zero_mode_context=dipole_context,
    )
    dipole_gradient = libewald.ewald_sum(
        CELL,
        libewald.DipoleFieldGradientKernel(ALPHA),
        positions,
        dipoles,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
        zero_mode_context=dipole_context,
    )
    return charge_potential, charge_field, charge_gradient, dipole_field, dipole_gradient


def total_energy(positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray) -> float:
    """Return the mixed charge-dipole Ewald energy."""

    potential, charge_field, _, dipole_field, _ = fields(positions, charges, dipoles)
    charge_energies = libewald.charge_energy(charges, potential)
    charge_dipole_energies = libewald.dipole_energy(dipoles, charge_field)
    dipole_energies = libewald.dipole_energy(dipoles, dipole_field)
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

    potential, charge_field, charge_gradient, dipole_field, dipole_gradient = fields(
        positions, charges, dipoles
    )
    electric_field = charge_field + dipole_field
    field_gradient = charge_gradient + dipole_gradient
    charge_energies = libewald.charge_energy(charges, potential)
    dipole_energies = libewald.dipole_energy(dipoles, electric_field)
    forces = libewald.charge_force(charges, electric_field) + libewald.dipole_force(
        dipoles, field_gradient
    )
    torques = libewald.dipole_torque(dipoles, electric_field)

    step = 1.0e-5
    positions_plus = positions.copy()
    positions_minus = positions.copy()
    positions_plus[0, 0] += step
    positions_minus[0, 0] -= step
    finite_difference_force = -(
        total_energy(positions_plus, charges, dipoles)
        - total_energy(positions_minus, charges, dipoles)
    ) / (2.0 * step)

    dipoles_plus = dipoles.copy()
    dipoles_minus = dipoles.copy()
    cosine, sine = np.cos(step), np.sin(step)
    x, y = dipoles[0, 0], dipoles[0, 1]
    dipoles_plus[0, 0], dipoles_plus[0, 1] = cosine * x - sine * y, sine * x + cosine * y
    cosine, sine = np.cos(-step), np.sin(-step)
    dipoles_minus[0, 0], dipoles_minus[0, 1] = cosine * x - sine * y, sine * x + cosine * y
    finite_difference_torque = -(
        total_energy(positions, charges, dipoles_plus)
        - total_energy(positions, charges, dipoles_minus)
    ) / (2.0 * step)

    np.set_printoptions(precision=12, suppress=False)
    print("Mixed charge-dipole Ewald observables")
    for particle in range(len(charges)):
        print(f"particle {particle}:")
        print(f"  charge energy = {charge_energies[particle]:.12e}")
        print(f"  local dipole energy = {dipole_energies[particle]:.12e}")
        print(f"  force = {forces[particle]}")
        print(f"  torque = {torques[particle]}")
    print(f"total energy = {total_energy(positions, charges, dipoles):.12e}")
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
