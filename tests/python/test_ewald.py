from array import array
import math

import libewald
import numpy as np
import pytest


def test_hello(capfd):
    assert libewald.hello() == 42
    assert capfd.readouterr().out == "hello from libewald\n"


def test_periodic_cell_accepts_buffer_protocol_inputs():
    lattice = memoryview(array("d", [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0])).cast(
        "B"
    ).cast("d", shape=(3, 3))
    cell = libewald.PeriodicCell(lattice)

    np.testing.assert_allclose(cell.lattice, np.diag([2.0, 3.0, 4.0]))
    np.testing.assert_allclose(
        cell.fractional_to_cartesian(array("d", [0.5, 1.0, -0.5])), [1.0, 3.0, -2.0]
    )
    np.testing.assert_allclose(
        cell.cartesian_to_fractional(array("d", [1.0, 3.0, -2.0])), [0.5, 1.0, -0.5]
    )
    assert cell.volume == pytest.approx(24.0)


def test_coulomb_ewald_sum_accepts_buffer_protocol_and_strides():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.CoulombChargeKernel(0.7)

    positions_buffer = memoryview(
        array("d", [0.0, 0.0, 0.0, 0.5 * np.pi, 0.0, 0.0])
    ).cast("B").cast("d", shape=(2, 3))
    charges_buffer = array("d", [1.0, -1.0])
    buffer_result = libewald.ewald_sum(
        cell,
        kernel,
        positions_buffer,
        charges_buffer,
        real_space_cutoff=2.0,
        reciprocal_space_cutoff=1.01,
    )

    position_storage = np.zeros((2, 4))
    position_storage[1, 0] = 0.5 * np.pi
    positions = position_storage[:, :3]
    charge_storage = np.array([1.0, 99.0, -1.0, 99.0])
    charges = charge_storage[::2]

    strided_result = libewald.ewald_sum(
        cell,
        kernel,
        positions,
        charges,
        real_space_cutoff=2.0,
        reciprocal_space_cutoff=1.01,
    )

    separation = 0.5 * np.pi
    real_pair = math.erfc(kernel.alpha * separation) / separation
    reciprocal_value = 4.0 * np.pi * np.exp(-1.0 / (4.0 * kernel.alpha**2))
    self_value = 2.0 * kernel.alpha / np.sqrt(np.pi)
    expected = -real_pair + 2.0 * reciprocal_value / cell.volume - self_value
    np.testing.assert_allclose(buffer_result, [expected, -expected])
    np.testing.assert_allclose(strided_result, [expected, -expected])


def test_dipole_ewald_sum_includes_vacuum_zero_mode():
    alpha = 0.8
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.DipoleDipoleKernel(alpha)
    positions = np.array([[0.3, -0.2, 0.4]])
    dipoles = np.array([[1.0, 2.0, -1.0]])
    context = libewald.DipoleZeroModeContext(
        total_dipole=memoryview(dipoles.sum(axis=0)),
        volume=cell.volume,
        external_permittivity=1.0,
    )

    result = libewald.ewald_sum(
        cell,
        kernel,
        memoryview(positions),
        memoryview(dipoles),
        real_space_cutoff=0.5,
        reciprocal_space_cutoff=0.5,
        zero_mode_context=context,
    )

    prefactor = 4.0 * alpha**3 / (3.0 * np.sqrt(np.pi)) - 4.0 * np.pi / (3.0 * cell.volume)
    np.testing.assert_allclose(result, prefactor * dipoles)


def test_dipole_field_gradient_binding_returns_rank_two_field():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.DipoleFieldGradientKernel(0.8)
    positions = np.array([[0.3, -0.2, 0.4]])
    dipoles = np.array([[1.0, 2.0, -1.0]])

    result = libewald.ewald_sum(
        cell,
        kernel,
        positions,
        dipoles,
        real_space_cutoff=0.5,
        reciprocal_space_cutoff=0.5,
    )

    assert result.shape == (1, 3, 3)
    np.testing.assert_array_equal(result, 0.0)


def test_yukawa_ewald_sum_includes_finite_zero_mode():
    alpha = 0.8
    kappa = 1.3
    charge = 2.0
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.YukawaChargeKernel(alpha, kappa)
    context = libewald.YukawaZeroModeContext(total_charge=charge, volume=cell.volume)

    result = libewald.ewald_sum(
        cell,
        kernel,
        memoryview(np.array([[0.3, -0.2, 0.4]])),
        array("d", [charge]),
        real_space_cutoff=0.5,
        reciprocal_space_cutoff=0.5,
        zero_mode_context=context,
    )

    shift = kappa / (2.0 * alpha)
    self_value = (
        2.0 * alpha / np.sqrt(np.pi) * np.exp(-(shift**2)) - kappa * math.erfc(shift)
    )
    zero_value = (
        4.0
        * np.pi
        * np.exp(-(kappa**2) / (4.0 * alpha**2))
        * charge
        / (kappa**2 * cell.volume)
    )
    np.testing.assert_allclose(result, [-self_value * charge + zero_value])


def test_quadrupole_ewald_sum_accepts_rank_two_sources():
    alpha = 0.8
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.QuadrupoleQuadrupoleKernel(alpha)
    positions = np.array([[0.3, -0.2, 0.4]])
    quadrupole_storage = np.zeros((1, 3, 4))
    quadrupoles = quadrupole_storage[:, :, :3]
    quadrupoles[0] = [[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 0.7]]

    result = libewald.ewald_sum(
        cell,
        kernel,
        positions,
        quadrupoles,
        real_space_cutoff=0.5,
        reciprocal_space_cutoff=0.5,
    )

    coefficient = 8.0 * alpha**5 / (5.0 * np.sqrt(np.pi))
    source = quadrupoles[0]
    expected = -coefficient * (np.eye(3) * np.trace(source) + source + source.T)
    np.testing.assert_allclose(result[0], expected)
