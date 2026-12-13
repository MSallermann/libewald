"""Compute energy, force, torque, and virial for a neutral charge-dipole system."""

from __future__ import annotations

import numpy as np

import libewald


LATTICE = np.array([[6.1, 0.4, 0.0], [0.0, 6.4, 0.3], [0.0, 0.0, 6.7]])
CELL = LATTICE
REAL_SPACE_CUTOFF = 2.0
RECIPROCAL_SPACE_CUTOFF = 2.5
ALPHA = 0.8


class Fields:
    """Two source lists: charges and dipoles, each sharing reciprocal work."""

    def __init__(self, particle_count: int, method: str = "direct"):
        self.cell = CELL
        self.external_permittivity = np.inf
        self.executor = libewald.Executor(threads=2)
        charge_kernels = [
            libewald.CoulombPotentialKernel(ALPHA),
            libewald.MultipoleKernel(ALPHA, 0, derivative_order=1),
            libewald.MultipoleKernel(ALPHA, 0, 2),
            libewald.CoulombPotentialKernel(ALPHA, strain=True),
            libewald.MultipoleKernel(ALPHA, 0, strain=True, derivative_order=1),
        ]
        dipole_kernels = [
            libewald.MultipoleKernel(ALPHA, 1, derivative_order=1),
            libewald.MultipoleKernel(ALPHA, 1, 2),
            libewald.MultipoleKernel(ALPHA, 1, strain=True, derivative_order=1),
        ]
        options = (
            {} if method == "direct" else {"grid": (24, 24, 24), "spline_order": 6}
        )
        self.plans = [
            libewald.PreparedPlan(
                CELL,
                kernels,
                REAL_SPACE_CUTOFF,
                RECIPROCAL_SPACE_CUTOFF,
                self.executor,
                **options,
            )
            for kernels in (charge_kernels, dipole_kernels)
        ]
        self.workspaces = [plan.make_workspace(self.executor) for plan in self.plans]
        # The public order below is phi_q, E_q, grad E_q, E_mu, grad E_mu,
        # followed by the three strain responses used for the energy.
        self.outputs = [
            np.empty((particle_count, *shape))
            for shape in ((), (3,), (3, 3), (3,), (3, 3), (3, 3), (3, 3, 3), (3, 3, 3))
        ]
        self.charge_outputs = [self.outputs[i] for i in (0, 1, 2, 5, 6)]
        self.dipole_outputs = [self.outputs[i] for i in (3, 4, 7)]
        volume = abs(np.linalg.det(CELL))
        self.charge_context = libewald.MultipoleZeroModeContext([0, 0, 0], volume)
        self.dipole_context = libewald.MultipoleZeroModeContext([0, 0, 0], volume)

    def update_cell(self, cell):
        """Replace geometry and explicitly recreate the invalidated workspaces."""
        self.cell = cell
        for plan in self.plans:
            plan.update_cell(cell, self.executor)
        self.workspaces = [plan.make_workspace(self.executor) for plan in self.plans]

    def evaluate(self, positions, charges, dipoles):
        """Reuse output storage and native scratch; no numerical buffer conversion."""
        volume = abs(np.linalg.det(self.cell))
        qc, mc = self.charge_context, self.dipole_context
        qc.update(charges @ positions, volume, self.external_permittivity)
        mc.update(dipoles.sum(axis=0), volume, self.external_permittivity)
        self.plans[0].evaluate_into(
            positions,
            charges,
            self.charge_outputs,
            self.workspaces[0],
            self.executor,
            contexts=[None, qc, qc, None, qc],
        )
        self.plans[1].evaluate_into(
            positions,
            dipoles,
            self.dipole_outputs,
            self.workspaces[1],
            self.executor,
            contexts=[mc, mc, mc],
        )
        # Multipole derivatives are derivatives of phi; E = -grad(phi).
        for output in (self.charge_outputs[1], self.charge_outputs[2],
                       self.charge_outputs[4], *self.dipole_outputs):
            output *= -1
        return self.outputs


def surface_coefficient(evaluation):
    """Spherical-boundary energy prefactor; zero for conducting surroundings."""
    return (
        2.0
        * np.pi
        / (
            (2.0 * evaluation.external_permittivity + 1.0)
            * abs(np.linalg.det(evaluation.cell))
        )
    )


def energy_terms(evaluation, positions, charges, dipoles):
    """Return qq, q-mu, and mu-mu energies, counting the cross term once."""
    potential, charge_field, _, dipole_field, *_ = evaluation.evaluate(
        positions, charges, dipoles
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
                        evaluation.update_cell(deformation @ LATTICE)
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

    for method in ("direct", "PME"):
        evaluation = Fields(len(charges), method)
        tolerance = 1.0e-8 if method == "direct" else 2.0e-6
        (
            potential,
            charge_field,
            charge_gradient,
            dipole_field,
            dipole_gradient,
        ) = evaluation.evaluate(positions, charges, dipoles)[:5]
        electric_field = charge_field + dipole_field
        field_gradient = charge_gradient + dipole_gradient
        charge_energies = charges * potential
        dipole_energies = -np.einsum("ni,ni->n", dipoles, electric_field)
        forces = charges[:, None] * electric_field + np.einsum(
            "ni,nij->nj", dipoles, field_gradient
        )
        torques = np.cross(dipoles, electric_field)
        source_gradients = (
            -electric_field
        )  # Derivative of the full mixed energy w.r.t. dipoles.
        dipoles_component_plus = dipoles.copy()
        dipoles_component_minus = dipoles.copy()
        dipoles_component_plus[0, 0] += 1.0e-5
        dipoles_component_minus[0, 0] -= 1.0e-5
        source_fd = (
            total_energy(evaluation, positions, charges, dipoles_component_plus)
            - total_energy(evaluation, positions, charges, dipoles_component_minus)
        ) / 2.0e-5
        np.testing.assert_allclose(
            source_gradients[0, 0], source_fd, rtol=0, atol=tolerance
        )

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
        print(f"{method}: mixed charge-dipole Ewald observables")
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

        print(
            "particle 0 x dipole source gradient: "
            f"analytic = {source_gradients[0, 0]:.12e}, finite difference = {source_fd:.12e}"
        )

        np.testing.assert_allclose(
            forces[0, 0], finite_difference_force, rtol=0.0, atol=tolerance
        )
        np.testing.assert_allclose(
            torques[0, 2], finite_difference_torque, rtol=0.0, atol=tolerance
        )
    validate_virials(positions, charges, dipoles)


if __name__ == "__main__":
    main()
