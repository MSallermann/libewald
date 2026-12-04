from array import array
import math

import libewald
import numpy as np
import pytest


def test_periodic_cell_accepts_buffer_protocol_inputs():
    lattice = (
        memoryview(array("d", [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]))
        .cast("B")
        .cast("d", shape=(3, 3))
    )
    cell = libewald.PeriodicCell(lattice)

    np.testing.assert_allclose(cell.lattice, np.diag([2.0, 3.0, 4.0]))
    np.testing.assert_allclose(
        cell.fractional_to_cartesian(array("d", [0.5, 1.0, -0.5])), [1.0, 3.0, -2.0]
    )
    np.testing.assert_allclose(
        cell.cartesian_to_fractional(array("d", [1.0, 3.0, -2.0])), [0.5, 1.0, -0.5]
    )
    assert cell.volume == pytest.approx(24.0)


def test_verlet_neighbor_list_is_parallel_and_usable_by_ewald():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    charges = np.array([1.0, -1.0])
    neighbors = libewald.VerletNeighborList()

    neighbors.rebuild(cell, positions, cutoff=2.0, skin=0.5, threads=2)

    assert neighbors.particle_count == positions.shape[0]
    assert neighbors.skin == pytest.approx(0.5)
    assert not neighbors.needs_rebuild(cell, positions, cutoff=2.0, threads=1)

    reference_plan = libewald.PreparedEwald(
        cell,
        libewald.CoulombPotentialKernel(0.7),
        2.0,
        1.01,
        particle_capacity=len(positions),
    )
    reference = np.empty((len(positions),))
    reference_plan.evaluate(positions, charges, reference)
    filtered_plan = libewald.PreparedEwald(
        cell,
        libewald.CoulombPotentialKernel(0.7),
        2.0,
        1.01,
        particle_capacity=len(positions),
    )
    filtered = np.empty((len(positions),))
    filtered_plan.evaluate(positions, charges, filtered, neighbor_list=neighbors)
    np.testing.assert_allclose(filtered, reference)

    moved = positions.copy()
    moved[0, 0] += 0.3
    assert neighbors.needs_rebuild(cell, moved, cutoff=2.0, threads=2)


def test_prepared_ewald_reuses_caller_owned_output():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.CoulombPotentialKernel(0.7)
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    charges = np.array([1.0, -1.0])
    output_storage = np.full((2, 2), np.nan)
    output = output_storage[:, 0]
    evaluator = libewald.PreparedEwald(
        cell,
        kernel,
        real_space_cutoff=2.0,
        reciprocal_space_cutoff=1.01,
        particle_capacity=2,
        threads=2,
    )

    evaluator.evaluate(positions, charges, output)
    reference_plan = libewald.PreparedEwald(
        cell, kernel, 2.0, 1.01, particle_capacity=len(positions)
    )
    reference = np.empty((len(positions),))
    reference_plan.evaluate(positions, charges, reference)
    np.testing.assert_allclose(output, reference)
    assert np.isnan(output_storage[:, 1]).all()


def test_coulomb_ewald_sum_accepts_buffer_protocol_and_strides():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.CoulombPotentialKernel(0.7)

    positions_buffer = (
        memoryview(array("d", [0.0, 0.0, 0.0, 0.5 * np.pi, 0.0, 0.0]))
        .cast("B")
        .cast("d", shape=(2, 3))
    )
    charges_buffer = array("d", [1.0, -1.0])
    buffer_result_plan = libewald.PreparedEwald(
        cell, kernel, 2.0, 1.01, particle_capacity=len(positions_buffer)
    )
    buffer_result = np.empty((len(positions_buffer),))
    buffer_result_plan.evaluate(positions_buffer, charges_buffer, buffer_result)
    position_storage = np.zeros((2, 4))
    position_storage[1, 0] = 0.5 * np.pi
    positions = position_storage[:, :3]
    charge_storage = np.array([1.0, 99.0, -1.0, 99.0])
    charges = charge_storage[::2]

    strided_result_plan = libewald.PreparedEwald(
        cell, kernel, 2.0, 1.01, particle_capacity=len(positions)
    )
    strided_result = np.empty((len(positions),))
    strided_result_plan.evaluate(positions, charges, strided_result)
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
    kernel = libewald.MultipoleKernel(alpha, multipole_order=1, derivative_order=0)
    positions = np.array([[0.3, -0.2, 0.4]])
    dipoles = np.array([[1.0, 2.0, -1.0]])
    context = libewald.MultipoleZeroModeContext(
        total_dipole=memoryview(dipoles.sum(axis=0)),
        volume=cell.volume,
        external_permittivity=1.0,
    )

    result_plan = libewald.PreparedEwald(
        cell, kernel, 0.5, 0.5, particle_capacity=len(memoryview(positions))
    )
    result = np.empty(
        (
            len(memoryview(positions)),
            3,
        )
    )
    result_plan.evaluate(
        memoryview(positions), memoryview(dipoles), result, zero_mode_context=context
    )
    prefactor = 4.0 * alpha**3 / (3.0 * np.sqrt(np.pi)) - 4.0 * np.pi / (
        3.0 * cell.volume
    )
    np.testing.assert_allclose(result, prefactor * dipoles)


def test_coulomb_field_gradient_binding_returns_rank_two_field():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.MultipoleKernel(0.8, multipole_order=0, derivative_order=1)
    positions = np.array([[0.3, -0.2, 0.4]])
    charges = np.array([1.0])

    result_plan = libewald.PreparedEwald(
        cell, kernel, 0.5, 0.5, particle_capacity=len(positions)
    )
    result = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    result_plan.evaluate(positions, charges, result)
    assert result.shape == (1, 3, 3)
    assert np.all(np.isfinite(result))


def test_coulomb_field_binding_returns_vector_field():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.MultipoleKernel(0.8, multipole_order=0, derivative_order=0)
    positions = np.array([[0.3, -0.2, 0.4]])
    charges = np.array([1.0])
    context = libewald.MultipoleZeroModeContext(
        total_dipole=np.array([0.3, -0.2, 0.4]),
        volume=cell.volume,
        external_permittivity=1.0,
    )

    result_plan = libewald.PreparedEwald(
        cell, kernel, 0.5, 0.5, particle_capacity=len(positions)
    )
    result = np.empty(
        (
            len(positions),
            3,
        )
    )
    result_plan.evaluate(positions, charges, result, zero_mode_context=context)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))


def test_yukawa_ewald_sum_includes_finite_zero_mode():
    alpha = 0.8
    kappa = 1.3
    charge = 2.0
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.YukawaChargeKernel(alpha, kappa)
    context = libewald.YukawaZeroModeContext(total_charge=charge, volume=cell.volume)

    result_plan = libewald.PreparedEwald(
        cell,
        kernel,
        0.5,
        0.5,
        particle_capacity=len(memoryview(np.array([[0.3, -0.2, 0.4]]))),
    )
    result = np.empty((len(memoryview(np.array([[0.3, -0.2, 0.4]]))),))
    result_plan.evaluate(
        memoryview(np.array([[0.3, -0.2, 0.4]])),
        array("d", [charge]),
        result,
        zero_mode_context=context,
    )
    shift = kappa / (2.0 * alpha)
    self_value = 2.0 * alpha / np.sqrt(np.pi) * np.exp(-(shift**2)) - kappa * math.erfc(
        shift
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
    kernel = libewald.MultipoleKernel(
        alpha,
        multipole_order=2,
        derivative_order=1,
        convention=libewald.MultipoleKernelConvention.raw_derivative,
    )
    positions = np.array([[0.3, -0.2, 0.4]])
    quadrupole_storage = np.zeros((1, 3, 4))
    quadrupoles = quadrupole_storage[:, :, :3]
    quadrupoles[0] = [[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 0.7]]

    result_plan = libewald.PreparedEwald(
        cell, kernel, 0.5, 0.5, particle_capacity=len(positions)
    )
    result = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    result_plan.evaluate(positions, quadrupoles, result)
    coefficient = 8.0 * alpha**5 / (5.0 * np.sqrt(np.pi))
    source = quadrupoles[0]
    expected = -coefficient * (np.eye(3) * np.trace(source) + source + source.T)
    np.testing.assert_allclose(result[0], expected)


def test_particle_mesh_ewald_sum_supports_spline_order_sweeps_and_strides():
    alpha = 0.7
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.CoulombPotentialKernel(alpha)
    position_storage = np.zeros((2, 4))
    position_storage[1, 0] = 2.0 * np.pi / 5.0
    positions = position_storage[:, :3]
    charge_storage = np.array([1.0, 99.0, -1.0, 99.0])
    charges = charge_storage[::2]
    grid = libewald.GridShape(5, 5, 5)

    results = {}
    for spline_order in range(1, 9):
        plan = libewald.PreparedParticleMesh(
            cell, kernel, 2.0, 1.01, grid, spline_order=spline_order
        )
        values = np.empty((len(positions),))
        plan.evaluate(positions, charges, values)
        results[spline_order] = values
        assert results[spline_order].shape == (2,)
        assert np.all(np.isfinite(results[spline_order]))

    separation = 2.0 * np.pi / 5.0
    real_pair = math.erfc(alpha * separation) / separation
    reciprocal_operator = 4.0 * np.pi * np.exp(-1.0 / (4.0 * alpha**2))
    direct_reciprocal = (
        2.0 * reciprocal_operator * (1.0 - np.cos(separation)) / cell.volume
    )
    self_value = 2.0 * alpha / np.sqrt(np.pi)
    sinc = np.sin(np.pi / 5.0) / (np.pi / 5.0)

    order_two_ratio = 1.0 / sinc**4
    cubic_discrete_window = 2.0 / 3.0 + np.cos(2.0 * np.pi / 5.0) / 3.0
    order_four_ratio = cubic_discrete_window**2 / sinc**8
    for spline_order, ratio in ((2, order_two_ratio), (4, order_four_ratio)):
        expected = -real_pair + ratio * direct_reciprocal - self_value
        np.testing.assert_allclose(results[spline_order], [expected, -expected])

    with pytest.raises(ValueError, match="spline_order"):
        libewald.PreparedParticleMesh(cell, kernel, 2.0, 1.01, grid, spline_order=9)


def test_minimum_particle_mesh_grid_covers_reciprocal_cutoff():
    lattice = np.diag([2.0 * np.pi, 4.0 * np.pi, 6.0 * np.pi])
    cell = libewald.PeriodicCell(lattice)

    grid = libewald.minimum_particle_mesh_grid(cell, 1.01)
    assert (grid.x, grid.y, grid.z) == (3, 5, 7)

    with pytest.raises(ValueError):
        libewald.minimum_particle_mesh_grid(cell, 0.0)


def test_prepared_particle_mesh_reuses_output_and_updates_cell():
    alpha = 0.7
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    kernel = libewald.CoulombPotentialKernel(alpha)
    positions = np.array([[0.0, 0.0, 0.0], [2.0 * np.pi / 5.0, 0.0, 0.0]])
    charges = np.array([1.0, -1.0])
    grid = libewald.GridShape(5, 5, 5)
    evaluator = libewald.PreparedParticleMesh(
        cell,
        kernel,
        real_space_cutoff=2.0,
        reciprocal_space_cutoff=1.01,
        grid=grid,
        spline_order=2,
        fft_threads=1,
        threads=2,
    )

    output_storage = np.full((2, 2), np.nan)
    output = output_storage[:, 0]
    evaluator.evaluate(positions, charges, output)
    reference_plan = libewald.PreparedParticleMesh(
        cell, kernel, 2.0, 1.01, grid, spline_order=2
    )
    reference = np.empty((len(positions),))
    reference_plan.evaluate(positions, charges, reference)
    np.testing.assert_allclose(output, reference)
    assert np.isnan(output_storage[:, 1]).all()

    updated_cell = libewald.PeriodicCell(np.eye(3) * (2.2 * np.pi))
    evaluator.update_cell(updated_cell)
    evaluator.evaluate(positions, charges, output)
    updated_reference_plan = libewald.PreparedParticleMesh(
        updated_cell, kernel, 2.0, 1.01, grid, spline_order=2
    )
    updated_reference = np.empty((len(positions),))
    updated_reference_plan.evaluate(positions, charges, updated_reference)
    np.testing.assert_allclose(output, updated_reference)

    gradient_kernel = libewald.MultipoleKernel(
        alpha, multipole_order=0, derivative_order=1
    )
    gradient_evaluator = libewald.PreparedParticleMesh(
        updated_cell,
        gradient_kernel,
        real_space_cutoff=2.0,
        reciprocal_space_cutoff=1.01,
        grid=grid,
        spline_order=2,
    )
    gradient_output = np.empty((2, 3, 3))
    gradient_evaluator.evaluate(positions, charges, gradient_output)
    gradient_reference_plan = libewald.PreparedParticleMesh(
        updated_cell, gradient_kernel, 2.0, 1.01, grid, spline_order=2
    )
    gradient_reference = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    gradient_reference_plan.evaluate(positions, charges, gradient_reference)
    np.testing.assert_allclose(gradient_output, gradient_reference)


def test_particle_mesh_python_bindings_cover_tensor_kernels_and_zero_modes():
    cell = libewald.PeriodicCell(np.eye(3) * (2.0 * np.pi))
    grid = libewald.GridShape(3, 3, 3)
    positions = np.array([[0.3, -0.2, 0.4]])
    dipoles = np.array([[1.0, 2.0, -1.0]])
    dipole_context = libewald.MultipoleZeroModeContext(
        total_dipole=dipoles.sum(axis=0),
        volume=cell.volume,
        external_permittivity=1.0,
    )
    dipole_kernel = libewald.MultipoleKernel(0.8, multipole_order=1, derivative_order=0)

    dipole_result_plan = libewald.PreparedParticleMesh(
        cell, dipole_kernel, 0.5, 0.5, grid, spline_order=3, fft_threads=2
    )
    dipole_result = np.empty(
        (
            len(positions),
            3,
        )
    )
    dipole_result_plan.evaluate(
        positions, dipoles, dipole_result, zero_mode_context=dipole_context
    )
    dipole_reference_plan = libewald.PreparedEwald(
        cell, dipole_kernel, 0.5, 0.5, particle_capacity=len(positions)
    )
    dipole_reference = np.empty(
        (
            len(positions),
            3,
        )
    )
    dipole_reference_plan.evaluate(
        positions, dipoles, dipole_reference, zero_mode_context=dipole_context
    )
    np.testing.assert_allclose(dipole_result, dipole_reference)

    field_gradient_kernel = libewald.MultipoleKernel(
        0.8, multipole_order=0, derivative_order=1
    )
    charges = np.array([1.0])
    field_gradient_plan = libewald.PreparedParticleMesh(
        cell, field_gradient_kernel, 0.5, 0.5, grid, spline_order=5
    )
    field_gradient = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    field_gradient_plan.evaluate(positions, charges, field_gradient)
    assert field_gradient.shape == (1, 3, 3)

    quadrupoles = np.array([[[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 0.7]]])
    quadrupole_result_plan = libewald.PreparedParticleMesh(
        cell,
        libewald.MultipoleKernel(
            0.8,
            multipole_order=2,
            derivative_order=1,
            convention=libewald.MultipoleKernelConvention.raw_derivative,
        ),
        0.5,
        0.5,
        grid,
        spline_order=6,
    )
    quadrupole_result = np.empty(
        (
            len(positions),
            3,
            3,
        )
    )
    quadrupole_result_plan.evaluate(positions, quadrupoles, quadrupole_result)
    assert quadrupole_result.shape == (1, 3, 3)

    charge = np.array([2.0])
    yukawa_kernel = libewald.YukawaChargeKernel(0.8, 1.3)
    yukawa_context = libewald.YukawaZeroModeContext(
        total_charge=charge.sum(), volume=cell.volume
    )
    yukawa_result_plan = libewald.PreparedParticleMesh(
        cell, yukawa_kernel, 0.5, 0.5, grid, spline_order=7
    )
    yukawa_result = np.empty((len(positions),))
    yukawa_result_plan.evaluate(
        positions, charge, yukawa_result, zero_mode_context=yukawa_context
    )
    yukawa_reference_plan = libewald.PreparedEwald(
        cell, yukawa_kernel, 0.5, 0.5, particle_capacity=len(positions)
    )
    yukawa_reference = np.empty((len(positions),))
    yukawa_reference_plan.evaluate(
        positions, charge, yukawa_reference, zero_mode_context=yukawa_context
    )
    np.testing.assert_allclose(yukawa_result, yukawa_reference)


@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize(
    "kind", ["coulomb", "charge_field", "dipole", "quadrupole", "yukawa"]
)
def test_strain_adapter_differentiates_fields_in_prepared_plans(kind, mesh):
    lattice = np.array([[6.1, 0.4, 0.0], [0.0, 6.4, 0.3], [0.2, 0.0, 6.7]])
    cell = libewald.PeriodicCell(lattice)
    positions = np.array([[0.4, 0.7, 0.2], [1.2, 0.1, 0.8]])
    if kind == "coulomb":
        kernel = libewald.CoulombPotentialKernel(0.7)
        sources = np.array([0.8, -0.8])
        shape = (2,)
    elif kind == "yukawa":
        kernel = libewald.YukawaChargeKernel(0.7, 0.6)
        sources = np.array([0.8, -0.3])
        shape = (2,)
    else:
        order = {"charge_field": 0, "dipole": 1, "quadrupole": 2}[kind]
        kwargs = dict(multipole_order=order, derivative_order=int(order == 2))
        if order == 2:
            kwargs["convention"] = libewald.MultipoleKernelConvention.raw_derivative
        kernel = libewald.MultipoleKernel(0.7, **kwargs)
        source_shape = (2,) + (3,) * order
        sources = np.linspace(-0.4, 0.8, np.prod(source_shape)).reshape(source_shape)
        if order == 0:
            sources[1] = -sources[0]
        shape = (2,) + (3,) * (1 + int(order == 2))

    def context(current_cell, current_positions):
        if kind == "yukawa":
            return libewald.YukawaZeroModeContext(sources.sum(), current_cell.volume)
        if kind in ("coulomb", "quadrupole"):
            return None
        moment = (
            (sources[:, None] * current_positions).sum(axis=0)
            if kind == "charge_field"
            else sources.sum(axis=0)
        )
        return libewald.MultipoleZeroModeContext(moment, current_cell.volume, 1.0)

    def prepare(value):
        if mesh:
            return libewald.PreparedParticleMesh(
                cell, value, 7.2, 1.3, libewald.GridShape(7, 7, 7), threads=2
            )
        return libewald.PreparedEwald(
            cell, value, 7.2, 1.3, particle_capacity=2, threads=2
        )

    derivative = prepare(libewald.StrainDerivativeKernel(kernel))
    original = prepare(kernel)
    storage = np.full((*shape, 3, 6), np.nan)
    result = storage[..., ::2]
    derivative.evaluate(positions, sources, result, context(cell, positions))
    assert np.isnan(storage[..., 1::2]).all()
    plus, minus = np.empty(shape), np.empty(shape)
    step = 2.0e-6
    for a in range(3):
        for b in range(3):
            for sign, output in ((1.0, plus), (-1.0, minus)):
                deformation = np.eye(3)
                deformation[a, b] += sign * step
                strained_cell = libewald.PeriodicCell(deformation @ lattice)
                strained_positions = positions @ deformation.T
                original.update_cell(strained_cell)
                original.evaluate(
                    strained_positions,
                    sources,
                    output,
                    context(strained_cell, strained_positions),
                )
            np.testing.assert_allclose(
                result[..., a, b], (plus - minus) / (2 * step), atol=3.0e-7
            )
    # Repeated evaluation uses the retained plan/workspace and overwrites output.
    derivative.evaluate(positions, sources, result, context(cell, positions))
    assert np.isfinite(result).all()
