"""Focused ownership, staging, and buffer tests for the Python API."""

from array import array
import os

import numpy as np
import pytest
import libewald as ew

from features import TEST_DTYPE, TEST_REPRESENTATION


MAX_MULTIPOLE_ORDER = int(os.environ.get("LIBEWALD_TEST_MAX_MULTIPOLE_ORDER", "4"))

pytestmark = pytest.mark.skipif(
    TEST_REPRESENTATION is None,
    reason="no multipole representation is enabled",
)


@pytest.fixture
def system():
    dtype = TEST_DTYPE
    cell = np.array(
        [[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]],
        dtype=dtype,
    )
    positions = np.array([[0.25, 0.10, 0.15], [1.35, 1.20, 0.6]], dtype=dtype)
    sources = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]], dtype=dtype)
    return dtype, cell, positions, sources


def multipole(order=1, derivative_order=0, **kwargs):
    order = kwargs.pop("multipole_order", order)
    return ew.MultipoleKernel(
        0.8,
        order,
        derivative_order=derivative_order,
        representation=TEST_REPRESENTATION,
        dtype=TEST_DTYPE,
        **kwargs,
    )


def prepared(system, mesh=False):
    dtype, cell, positions, sources = system
    executor = ew.Executor(threads=2)
    kernels = [multipole(derivative_order=d) for d in (0, 1)]
    kernels.append(multipole(derivative_order=1, strain=True))
    options = dict(grid=(24, 24, 24), spline_order=6) if mesh else {}
    plan = ew.PreparedPlan(cell, kernels, 2.0, 2.5, executor, **options)
    scratch = plan.make_workspace(executor)
    context = ew.MultipoleZeroModeContext(
        sources.sum(axis=0), np.linalg.det(cell), dtype=dtype
    )
    outputs = [
        np.empty((len(positions), *shape), dtype=dtype) for shape in plan.result_shapes
    ]
    return executor, plan, scratch, context, outputs


def test_runtime_list_stages_and_reuse(system):
    dtype, _, positions, sources = system
    executor, plan, scratch, context, outputs = prepared(system)
    assert plan.source_shape == (3,)
    assert plan.result_shapes == ((), (3,), (3, 3, 3))
    plan.evaluate_into(
        positions, sources, outputs, scratch, executor, contexts=[context] * 3
    )
    expected = [value.copy() for value in outputs]
    for index, stage in enumerate(
        (
            ew.Stage.real_space,
            ew.Stage.reciprocal_space,
            ew.Stage.self_correction,
            ew.Stage.zero_mode,
        )
    ):
        plan.evaluate_into(
            positions,
            sources,
            outputs,
            scratch,
            executor,
            contexts=[context] * 3,
            stage=stage,
            write=ew.WriteMode.overwrite if index == 0 else ew.WriteMode.add,
        )
    tolerance = 3e-5 if dtype == np.float32 else 1e-13
    for result, reference in zip(outputs, expected):
        np.testing.assert_allclose(result, reference, rtol=tolerance, atol=tolerance)
    sources *= 2
    context.update(sources.sum(axis=0), np.linalg.det(system[1]))
    plan.evaluate_into(
        positions, sources, outputs, scratch, executor, contexts=[context] * 3
    )
    for result, reference in zip(outputs, expected):
        np.testing.assert_allclose(result, 2 * reference, rtol=tolerance, atol=tolerance)


def test_pme_matches_direct(system):
    results = []
    for mesh in (False, True):
        executor, plan, work, context, output = prepared(system, mesh)
        plan.evaluate_into(
            system[2],
            system[3],
            output,
            work,
            executor,
            contexts=[context] * 3,
        )
        results.append(output)
    for direct, mesh in zip(*results):
        np.testing.assert_allclose(mesh, direct, rtol=0, atol=3e-5)


@pytest.mark.parametrize("order", [1, 8])
def test_spline_orders(order):
    executor = ew.Executor(threads=1)
    kernel = ew.CoulombPotentialKernel(0.8, dtype=TEST_DTYPE)
    plan = ew.PreparedPlan(
        np.eye(3, dtype=TEST_DTYPE) * 6,
        [kernel],
        2,
        2.5,
        executor,
        grid=(24,) * 3,
        spline_order=order,
    )
    work = plan.make_workspace(executor)
    output = np.empty(2, dtype=TEST_DTYPE)
    plan.evaluate_into(
        np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]], dtype=TEST_DTYPE),
        np.array([1.0, -1.0], dtype=TEST_DTYPE),
        [output],
        work,
        executor,
    )
    assert np.isfinite(output).all()


def test_spatial_derivative_bundle_uses_layout_helpers():
    kernel = multipole(multipole_order=0, derivative_order=1)
    bundle = kernel.spatial_derivative_bundle()
    assert kernel.source_shape == ()
    expected_shape = (3, 4) if TEST_REPRESENTATION == "cartesian" else (9,)
    assert bundle.result_shape == expected_shape
    assert ew.spatial_derivative_channel_count(1) == 4
    assert ew.spatial_derivative_channel(1, (0, 0, 0)) == 0
    assert ew.spatial_derivative_channel(1, (1, 0, 0)) == 1


def test_arbitrary_buffers_and_strides():
    executor = ew.Executor(threads=1)
    kernel = ew.CoulombPotentialKernel(0.8, dtype=TEST_DTYPE)
    plan = ew.PreparedPlan(
        np.eye(3, dtype=TEST_DTYPE) * 6, [kernel], 2.0, 2.5, executor
    )
    work = plan.make_workspace(executor)
    positions = np.array(
        [[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]], dtype=TEST_DTYPE
    )
    if TEST_DTYPE == np.float32:
        charges = array("f", [1.0, -1.0])
        result = array("f", [0.0, 0.0])
    else:
        charges = array("d", [1.0, -1.0])
        result = array("d", [0.0, 0.0])
    plan.evaluate_into(memoryview(positions), charges, [result], work, executor)
    strided = np.full((2, 2), 123.0, dtype=TEST_DTYPE)
    plan.evaluate_into(
        positions[::-1], memoryview(charges)[::-1], [strided[::-1, 1]], work, executor
    )
    np.testing.assert_allclose(strided[:, 1], result)
    np.testing.assert_array_equal(strided[:, 0], 123.0)


def test_reject_invalid_buffers_before_writing(system):
    dtype, _, positions, sources = system
    executor, plan, work, context, output = prepared(system)
    for value in output:
        value.fill(123.0)
    with pytest.raises((TypeError, ValueError)):
        plan.evaluate_into(
            positions.astype(np.int64), sources, output, work, executor,
            contexts=[context] * 3,
        )
    with pytest.raises(ValueError):
        plan.evaluate_into(positions, sources, output, work, executor)
    wrong = [output[0], np.empty((2, 2, 2), dtype=dtype), output[2]]
    with pytest.raises(ValueError):
        plan.evaluate_into(
            positions, sources, wrong, work, executor, contexts=[context] * 3
        )
    for value in output:
        np.testing.assert_array_equal(value, 123.0)
    output[0].flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        plan.evaluate_into(
            positions, sources, output, work, executor, contexts=[context] * 3
        )


def test_context_type_and_workspace_invalidation(system):
    dtype, cell, positions, sources = system
    executor, plan, work, context, output = prepared(system)
    wrong = ew.YukawaZeroModeContext(0.0, np.linalg.det(cell), dtype=dtype)
    with pytest.raises(ValueError):
        plan.evaluate_into(
            positions, sources, output, work, executor, contexts=[wrong] * 3
        )
    plan.update_cell(cell * 1.01, executor)
    context.update(sources.sum(axis=0), np.linalg.det(cell * 1.01))
    with pytest.raises(ValueError):
        plan.evaluate_into(
            positions, sources, output, work, executor, contexts=[context] * 3
        )


def test_supplied_csr_and_neighbors(system):
    dtype, cell, positions, sources = system
    executor, plan, work, context, output = prepared(system)
    plan.evaluate_into(
        positions, sources, output, work, executor, contexts=[context] * 3
    )
    expected = [value.copy() for value in output]
    neighbors = ew.VerletNeighborList(dtype=dtype)
    assert neighbors.needs_rebuild(cell, positions, 2.0, executor)
    neighbors.rebuild(cell, positions, 2.0, 0.5, executor)
    assert not neighbors.needs_rebuild(cell, positions, 2.0, executor)
    plan.evaluate_into(
        positions,
        sources,
        output,
        work,
        executor,
        contexts=[context] * 3,
        neighbors=neighbors,
    )
    for value, reference in zip(output, expected):
        np.testing.assert_array_equal(value, reference)
    assert ew.minimum_particle_mesh_grid(np.eye(3) * 2 * np.pi, 1.01) == (3, 3, 3)


def test_builtin_strain_finite_difference():
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]], dtype=TEST_DTYPE)
    positions = np.array([[0.25, 0.1, 0.15], [1.35, 1.2, 0.6]], dtype=TEST_DTYPE)
    sources = np.array([1.0, -1.0], dtype=TEST_DTYPE)
    executor = ew.Executor(threads=1)
    factory = lambda strain: ew.CoulombPotentialKernel(
        0.8, dtype=TEST_DTYPE, strain=strain
    )
    plan = ew.PreparedPlan(
        cell,
        [factory(False), factory(True)],
        2,
        2.5,
        executor,
        grid=(24,) * 3,
        spline_order=6,
    )

    def evaluate(lattice, points):
        plan.update_cell(lattice, executor)
        output = [
            np.empty((2, *shape), dtype=TEST_DTYPE) for shape in plan.result_shapes
        ]
        plan.evaluate_into(
            points, sources, output, plan.make_workspace(executor), executor
        )
        return output

    _, strain = evaluate(cell, positions)
    h = 2e-4 if TEST_DTYPE == np.float32 else 1e-5
    tolerance = 4e-4 if TEST_DTYPE == np.float32 else 2e-8
    for axis, component in ((0, 0), (0, 1), (1, 0)):
        deformation = np.eye(3, dtype=TEST_DTYPE)
        deformation[axis, component] += h
        plus = evaluate(deformation @ cell, positions @ deformation.T)[0]
        deformation[axis, component] -= 2 * h
        minus = evaluate(deformation @ cell, positions @ deformation.T)[0]
        np.testing.assert_allclose(
            strain[..., axis, component], (plus - minus) / (2 * h),
            rtol=0,
            atol=tolerance,
        )


def test_raw_convention_and_bad_parameters():
    executor = ew.Executor(threads=1)
    kernels = [
        multipole(
            multipole_order=0,
            derivative_order=1,
            convention=convention,
        )
        for convention in ("physical_potential", "raw_derivative")
    ]
    plan = ew.PreparedPlan(np.eye(3) * 6, kernels, 2, 2.5, executor)
    context = ew.MultipoleZeroModeContext([0, 0, 0], 216, dtype=TEST_DTYPE)
    output = [np.empty((2, 3), dtype=TEST_DTYPE) for _ in kernels]
    plan.evaluate_into(
        np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]], dtype=TEST_DTYPE),
        np.array([1.0, -1.0], dtype=TEST_DTYPE),
        output,
        plan.make_workspace(executor),
        executor,
        contexts=[context, context],
    )
    np.testing.assert_array_equal(output[0], output[1])
    with pytest.raises(ValueError):
        ew.YukawaChargeKernel(0.8, -0.1)
    with pytest.raises(NotImplementedError):
        multipole(multipole_order=65535, derivative_order=1)
    with pytest.raises(ValueError):
        ew.PreparedPlan(np.eye(3) * 6, kernels, 2, 2.5, executor, grid=(0, 0, 0))
