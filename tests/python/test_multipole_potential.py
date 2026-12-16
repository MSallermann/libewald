"""Small regression tests for the Python multipole API."""

import numpy as np
import pytest
import libewald as ew

from features import TEST_DTYPE, TEST_REPRESENTATION


pytestmark = pytest.mark.skipif(
    TEST_REPRESENTATION is None,
    reason="no multipole representation is enabled",
)


@pytest.mark.parametrize("mesh", [False, True])
def test_potential_derivative_and_boundary(mesh):
    executor = ew.Executor(threads=1)
    cell = np.eye(3) * 7
    positions = np.array([[0.2, 0.3, 0.4], [1.4, 1.0, 0.9]], dtype=TEST_DTYPE)
    sources = np.array([[0.0, 0.0, 0.0], [0.3, -0.5, 0.7]], dtype=TEST_DTYPE)
    kernels = [
        ew.MultipoleKernel(
            0.8,
            1,
            derivative_order=d,
            representation=TEST_REPRESENTATION,
            dtype=TEST_DTYPE,
        )
        for d in (0, 1)
    ]
    assert kernels[0].result_shape == ()
    assert kernels[1].result_shape == (3,)
    assert kernels[0].spatial_derivative_bundle(order=1).result_shape == (4,)
    options = dict(grid=(32, 32, 32), spline_order=8) if mesh else {}
    plan = ew.PreparedPlan(cell, kernels, 3.0, 3.0, executor, **options)
    work = plan.make_workspace(executor)
    context = ew.MultipoleZeroModeContext(
        np.array([0.3, -0.5, 0.7], dtype=TEST_DTYPE),
        np.linalg.det(cell),
        external_permittivity=1.0,
        dtype=TEST_DTYPE,
    )

    def evaluate(points):
        output = [np.empty((2, *shape), dtype=TEST_DTYPE) for shape in plan.result_shapes]
        plan.evaluate_into(points, sources, output, work, executor, contexts=[context] * 2)
        return output

    potential, gradient = evaluate(positions)
    h = 1e-4 if TEST_DTYPE == np.float32 else 1e-5
    tolerance = 2e-5 if TEST_DTYPE == np.float32 else (2e-7 if mesh else 2e-10)
    for axis in range(3):
        plus, minus = positions.copy(), positions.copy()
        plus[0, axis] += h
        minus[0, axis] -= h
        finite_difference = (evaluate(plus)[0][0] - evaluate(minus)[0][0]) / (2 * h)
        assert gradient[0, axis] == pytest.approx(finite_difference, abs=tolerance)


def test_runtime_electric_field_sign():
    """The electric-field convention negates every prepared stage."""
    executor = ew.Executor(threads=1)
    cell = np.eye(3, dtype=TEST_DTYPE) * 7
    positions = np.array([[0.2, 0.3, 0.4], [1.4, 1.0, 0.9]], dtype=TEST_DTYPE)
    common = dict(
        multipole_order=1,
        derivative_order=1,
        representation=TEST_REPRESENTATION,
        dtype=TEST_DTYPE,
    )
    gradient = ew.MultipoleKernel(0.8, **common)
    field = ew.MultipoleKernel(0.8, **common, result_convention="electric_field")
    gradient_strain = ew.MultipoleKernel(0.8, **common, strain=True)
    strain = ew.MultipoleKernel(
        0.8, **common, strain=True, result_convention="electric_field"
    )
    kernels = [
        gradient,
        field,
        gradient_strain,
        strain,
        gradient.spatial_derivative_bundle(order=1),
        field.spatial_derivative_bundle(order=1),
    ]
    sources = np.arange(2 * np.prod(gradient.source_shape), dtype=TEST_DTYPE).reshape(
        2, *gradient.source_shape
    ) * 0.1 + 0.2
    plan = ew.PreparedPlan(
        cell,
        kernels,
        3.0,
        3.0,
        executor,
        grid=(12, 12, 12),
        spline_order=6,
    )
    output = [np.empty((2, *shape), dtype=TEST_DTYPE) for shape in plan.result_shapes]
    context = ew.MultipoleZeroModeContext(
        np.array([0.3, -0.5, 0.7], dtype=TEST_DTYPE),
        np.linalg.det(cell),
        external_permittivity=1.0,
        dtype=TEST_DTYPE,
    )
    work = plan.make_workspace(executor)
    tolerance = 2e-5 if TEST_DTYPE == np.float32 else 2e-13
    for stage in (
        ew.Stage.real_space,
        ew.Stage.reciprocal_space,
        ew.Stage.self_correction,
        ew.Stage.zero_mode,
    ):
        plan.evaluate_into(
            positions,
            sources,
            output,
            work,
            executor,
            stage=stage,
            contexts=[context] * len(kernels),
        )
        for positive, negative in ((0, 1), (2, 3), (4, 5)):
            np.testing.assert_allclose(output[negative], -output[positive], atol=tolerance)


def test_invalid_runtime_result_convention():
    with pytest.raises((ValueError, RuntimeError), match="order"):
        ew.MultipoleKernel(
            0.8,
            1,
            representation=TEST_REPRESENTATION,
            dtype=TEST_DTYPE,
            result_convention="electric_field",
        )
    with pytest.raises(ValueError, match="result convention"):
        ew.MultipoleKernel(
            0.8,
            1,
            1,
            representation=TEST_REPRESENTATION,
            dtype=TEST_DTYPE,
            result_convention="unknown",
        )
