import numpy as np

import libewald


def test_charge_observables():
    charges = np.array([2.0, -4.0])
    potentials = np.array([1.5, -2.0])
    fields = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    np.testing.assert_allclose(libewald.charge_energy(charges, potentials), [3.0, 8.0])
    np.testing.assert_allclose(
        libewald.charge_force(charges, fields), [[2.0, 4.0, 6.0], [-16.0, -20.0, -24.0]]
    )


def test_dipole_observables():
    dipoles = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    fields = np.array([[4.0, -2.0, 1.0], [0.5, 3.0, -1.0]])
    gradients = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            [[-1.0, 0.0, 1.0], [2.0, -2.0, 3.0], [4.0, 5.0, -3.0]],
        ]
    )

    np.testing.assert_allclose(libewald.dipole_energy(dipoles, fields), [-3.0, 1.0])
    np.testing.assert_allclose(
        libewald.dipole_force(dipoles, gradients),
        [dipoles[0] @ gradients[0], dipoles[1] @ gradients[1]],
    )
    np.testing.assert_allclose(
        libewald.dipole_torque(dipoles, fields), np.cross(dipoles, fields)
    )
