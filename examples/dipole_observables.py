"""Compute energy, force, torque, and virial for a neutral charge-dipole system."""

from __future__ import annotations

import numpy as np

import libewald


LATTICE = np.array([[6.1, 0.4, 0.0], [0.0, 6.4, 0.3], [0.0, 0.0, 6.7]])
CELL = libewald.PeriodicCell(LATTICE)
REAL_SPACE_CUTOFF = 2.0
RECIPROCAL_SPACE_CUTOFF = 2.5
ALPHA = 0.8


def contexts(cell, positions, charges, dipoles, external_permittivity):
    """Build the boundary data needed by the two Coulomb field kernels."""

    charge_dipole = np.sum(charges[:, None] * positions, axis=0)
    dipole_moment = np.sum(dipoles, axis=0)
    return (
        libewald.MultipoleZeroModeContext(
            charge_dipole, cell.volume, external_permittivity=external_permittivity
        ),
        libewald.MultipoleZeroModeContext(
            dipole_moment, cell.volume, external_permittivity=external_permittivity
        ),
    )


class Fields:
    """Prepare fields, spatial gradients, and strain responses with reusable buffers."""

    def __init__(self, particle_count: int, method: str = "direct"):
        self.cell = CELL
        self.external_permittivity = np.inf
        kernels = (
            libewald.CoulombPotentialKernel(ALPHA),
            libewald.MultipoleKernel(ALPHA, multipole_order=0, derivative_order=0),
            libewald.MultipoleKernel(ALPHA, multipole_order=0, derivative_order=1),
            libewald.MultipoleKernel(ALPHA, multipole_order=1, derivative_order=0),
            libewald.MultipoleKernel(ALPHA, multipole_order=1, derivative_order=1),
        )
        # Append strain responses of phi^q, E^q, and E^mu, in that order.
        kernels += tuple(libewald.StrainDerivativeKernel(kernels[i]) for i in (0, 1, 3))
        if method == "direct":
            self.plans = [
                libewald.PreparedEwald(
                    CELL,
                    kernel,
                    REAL_SPACE_CUTOFF,
                    RECIPROCAL_SPACE_CUTOFF,
                    particle_capacity=particle_count,
                    threads=2,
                )
                for kernel in kernels
            ]
        else:
            # Python has single-channel plans. The C++ example shares the source
            # FFT between fields and strain responses using a multi-channel plan.
            self.plans = [
                libewald.PreparedParticleMesh(
                    CELL,
                    kernel,
                    REAL_SPACE_CUTOFF,
                    RECIPROCAL_SPACE_CUTOFF,
                    libewald.GridShape(24, 24, 24),
                    spline_order=6,
                    threads=2,
                    fft_threads=1,
                )
                for kernel in kernels
            ]
        self.outputs = [
            np.empty((particle_count, *shape))
            for shape in ((), (3,), (3, 3), (3,), (3, 3), (3, 3), (3, 3, 3), (3, 3, 3))
        ]

    def update_cell(self, cell):
        """Refresh geometry while retaining plans and output buffers."""
        self.cell = cell
        for plan in self.plans:
            plan.update_cell(cell)

    def evaluate(self, positions, charges, dipoles, *, energy_only=False):
        """Overwrite the retained arrays; energy differences need only three fields."""
        charge_context, dipole_context = contexts(
            self.cell, positions, charges, dipoles, self.external_permittivity
        )
        sources = (
            charges,
            charges,
            charges,
            dipoles,
            dipoles,
            charges,
            charges,
            dipoles,
        )
        zero_modes = (
            None,
            charge_context,
            charge_context,
            dipole_context,
            dipole_context,
            None,
            charge_context,
            dipole_context,
        )
        for i in (0, 1, 3) if energy_only else range(len(self.plans)):
            self.plans[i].evaluate(
                positions, sources[i], self.outputs[i], zero_mode_context=zero_modes[i]
            )
        return self.outputs


def surface_coefficient(evaluation):
    """Spherical-boundary energy prefactor; zero for conducting surroundings."""
    return (
        2.0
        * np.pi
        / ((2.0 * evaluation.external_permittivity + 1.0) * evaluation.cell.volume)
    )


def energy_terms(evaluation, positions, charges, dipoles):
    """Return qq, q-mu, and mu-mu energies, counting the cross term once."""
    potential, charge_field, _, dipole_field, *_ = evaluation.evaluate(
        positions, charges, dipoles, energy_only=True
    )
    charge_moment = charges @ positions
    # CoulombPotentialKernel omits the charge surface potential. Supply its
    # energy explicitly; the vector kernels already include their zero modes.
    charge_surface = surface_coefficient(evaluation) * (charge_moment @ charge_moment)
    return np.array(
        [
            0.5 * (charges @ potential) + charge_surface,
            -np.einsum("ni,ni->", dipoles, charge_field),
            -0.5 * np.einsum("ni,ni->", dipoles, dipole_field),
        ]
    )


def virial_terms(evaluation, positions, charges, dipoles):
    """Contract field responses into W_ab = -dU/d epsilon_ab, sector by sector."""
    *_, potential_strain, charge_strain, dipole_strain = evaluation.evaluate(
        positions, charges, dipoles
    )
    charge_moment = charges @ positions
    gamma = surface_coefficient(evaluation)
    # At fixed fractional positions dM^q_c/d epsilon_ab = delta_ca M^q_b.
    charge_surface = gamma * (
        np.eye(3) * (charge_moment @ charge_moment)
        - 2.0 * np.outer(charge_moment, charge_moment)
    )
    return np.array(
        [
            -0.5 * np.einsum("n,nab->ab", charges, potential_strain) + charge_surface,
            np.einsum("nc,ncab->ab", dipoles, charge_strain),
            0.5 * np.einsum("nc,ncab->ab", dipoles, dipole_strain),
        ]
    )


def validate_virials(positions, charges, dipoles):
    """Check all nine components, both boundaries, and agreement of direct and PME."""
    step = 1.0e-5
    direct_results = {}
    for method in ("direct", "PME"):
        evaluation = Fields(len(charges), method)
        conducting_energy = conducting_virial = None
        for boundary, permittivity in (("conducting", np.inf), ("vacuum", 1.0)):
            evaluation.external_permittivity = permittivity
            analytical = virial_terms(evaluation, positions, charges, dipoles)
            energies = energy_terms(evaluation, positions, charges, dipoles)
            reference = np.empty_like(analytical)
            for a in range(3):
                for b in range(3):
                    shifted_energies = []
                    for sign in (1, -1):
                        deformation = np.eye(3)
                        deformation[a, b] += sign * step
                        evaluation.update_cell(
                            libewald.PeriodicCell(deformation @ LATTICE)
                        )
                        # Fractional positions and Cartesian dipoles are fixed.
                        shifted_energies.append(
                            energy_terms(
                                evaluation, positions @ deformation.T, charges, dipoles
                            )
                        )
                    reference[:, a, b] = -(
                        shifted_energies[0] - shifted_energies[1]
                    ) / (2 * step)
            evaluation.update_cell(CELL)
            np.testing.assert_allclose(analytical, reference, rtol=0.0, atol=1.0e-8)
            print(f"{method}, {boundary}: energy [qq, q-mu, mu-mu] = {energies}")
            print(f"  virial (all nine components):\n{analytical.sum(axis=0)}")
            print(
                f"  maximum FD errors [qq, q-mu, mu-mu] = {np.max(np.abs(analytical - reference), axis=(1, 2))}"
            )

            if boundary == "conducting":
                conducting_energy, conducting_virial = (
                    energies.sum(),
                    analytical.sum(axis=0),
                )
            else:
                # Independent check of the complete surface energy, including
                # the charge-dipole cross term. Do not add this again to U or W.
                charge_moment = charges @ positions
                total_moment = charge_moment + dipoles.sum(axis=0)
                gamma = surface_coefficient(evaluation)
                surface_energy = gamma * (total_moment @ total_moment)
                surface_virial = gamma * (
                    np.eye(3) * (total_moment @ total_moment)
                    - 2.0 * np.outer(total_moment, charge_moment)
                )
                np.testing.assert_allclose(
                    energies.sum() - conducting_energy,
                    surface_energy,
                    rtol=0.0,
                    atol=1.0e-12,
                )
                np.testing.assert_allclose(
                    analytical.sum(axis=0) - conducting_virial,
                    surface_virial,
                    rtol=0.0,
                    atol=1.0e-12,
                )

            if method == "direct":
                direct_results[boundary] = (energies, analytical)
            else:
                direct_energy, direct_virial = direct_results[boundary]
                np.testing.assert_allclose(
                    energies, direct_energy, rtol=0.0, atol=2.0e-6
                )
                np.testing.assert_allclose(
                    analytical, direct_virial, rtol=0.0, atol=2.0e-6
                )
                print(
                    f"  max PME/direct energy difference = {np.max(np.abs(energies - direct_energy)):.6e}"
                )
                print(
                    f"  max PME/direct virial difference = {np.max(np.abs(analytical - direct_virial)):.6e}"
                )


def total_energy(
    evaluation: Fields, positions: np.ndarray, charges: np.ndarray, dipoles: np.ndarray
) -> float:
    """Return the mixed charge-dipole Ewald energy."""

    return float(energy_terms(evaluation, positions, charges, dipoles).sum())


def main() -> None:
    """Check force, torque, and the complete mixed virial against energy differences."""

    positions = np.array([[0.25, 0.10, 0.15], [1.35, 1.20, 0.6]])
    charges = np.array([1.0, -1.0])
    dipoles = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]])

    evaluation = Fields(len(charges))
    potential, charge_field, charge_gradient, dipole_field, dipole_gradient = (
        evaluation.evaluate(positions, charges, dipoles)[:5]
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

    np.testing.assert_allclose(
        forces[0, 0], finite_difference_force, rtol=0.0, atol=1.0e-8
    )
    np.testing.assert_allclose(
        torques[0, 2], finite_difference_torque, rtol=0.0, atol=1.0e-8
    )
    validate_virials(positions, charges, dipoles)


if __name__ == "__main__":
    main()
