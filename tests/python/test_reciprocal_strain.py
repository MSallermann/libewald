"""Core regression tests for global reciprocal-space contractions."""

import numpy as np
import pytest
import libewald as ew

from features import CPU_DTYPES, TEST_DTYPE, TEST_REPRESENTATION


pytestmark = pytest.mark.skipif(
    not CPU_DTYPES,
    reason="no CPU kernel precision is enabled",
)


@pytest.mark.parametrize("transform", [ew.FftTransform.complex, ew.FftTransform.real])
def test_reciprocal_strain_matches_interpolated_fields(transform):
    executor = ew.Executor(threads=2)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]], dtype=TEST_DTYPE)
    positions = np.array([[0.25, 0.10, 0.15], [1.35, 1.20, 0.6]], dtype=TEST_DTYPE)
    sources = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]], dtype=TEST_DTYPE)
    targets = np.array([[0.3, -0.4, 0.1], [0.2, 0.7, -0.6]], dtype=TEST_DTYPE)
    weights = np.array([0.7, 9.0, -0.2, 9.0, 1.3, 9.0], dtype=TEST_DTYPE)[::2]
    common = dict(
        multipole_order=1,
        representation=TEST_REPRESENTATION,
        dtype=TEST_DTYPE,
        derivative_order=1,
    )
    kernel = ew.MultipoleKernel(0.8, **common)
    strain = ew.MultipoleKernel(0.8, **common, strain=True)
    options = dict(grid=(12, 14, 16), spline_order=6, transform=transform)
    plan = ew.PreparedPlan(cell, [kernel, strain], 2.0, 2.5, executor, **options)
    source_work = plan.make_workspace(executor)
    target = ew.PreparedPlan(
        cell,
        [ew.MultipoleKernel(0.8, **common)],
        2.0,
        2.5,
        executor,
        **options,
    )
    target_work = target.make_workspace(executor)
    reduction = ew.PreparedReciprocalStrain(
        cell, kernel, 2.5, executor, weights=weights, **options
    )
    reduction_work = reduction.make_workspace(executor)
    output = np.empty((3, 3), dtype=TEST_DTYPE)
    with pytest.raises(ValueError, match="spectrum"):
        reduction.evaluate_into(
            plan, source_work, target, target_work, output, reduction_work, executor
        )

    fields = [np.empty((2, *shape), dtype=TEST_DTYPE) for shape in plan.result_shapes]
    plan.evaluate_into(
        positions,
        sources,
        fields,
        source_work,
        executor,
        stage=ew.Stage.reciprocal_space,
    )
    target.assign_source_spectrum(positions, targets, target_work, executor)
    reduction.evaluate_into(
        plan, source_work, target, target_work, output, reduction_work, executor
    )
    expected = np.einsum("nc,c,ncab->ab", targets, weights, fields[1])
    tolerance = 5e-5 if TEST_DTYPE == np.float32 else 2e-13
    np.testing.assert_allclose(output, expected, rtol=tolerance, atol=tolerance)

    plan.update_cell(cell * 1.01, executor)
    with pytest.raises(ValueError, match="spectrum"):
        reduction.evaluate_into(
            plan, source_work, target, target_work, output, reduction_work, executor
        )


@pytest.mark.parametrize("transform", [ew.FftTransform.complex, ew.FftTransform.real])
def test_scalar_reciprocal_strain_energy_finite_difference(transform):
    executor = ew.Executor(threads=1)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]], dtype=TEST_DTYPE)
    fractional = np.array([[0.15, 0.2, 0.3], [0.7, 0.4, 0.5]], dtype=TEST_DTYPE)
    charges = np.array([1.0, -1.0], dtype=TEST_DTYPE)
    kernel = ew.CoulombPotentialKernel(0.8, dtype=TEST_DTYPE)
    options = dict(grid=(16, 16, 16), spline_order=6, transform=transform)

    def prepare(lattice):
        plan = ew.PreparedPlan(lattice, [kernel], 2.0, 2.5, executor, **options)
        work = plan.make_workspace(executor)
        values = np.empty(2, dtype=TEST_DTYPE)
        plan.evaluate_into(
            fractional @ lattice.T,
            charges,
            [values],
            work,
            executor,
            stage=ew.Stage.reciprocal_space,
        )
        return plan, work, 0.5 * charges @ values

    plan, work, _ = prepare(cell)
    reduction = ew.PreparedReciprocalStrain(cell, kernel, 2.5, executor, **options)
    output = np.empty((3, 3), dtype=TEST_DTYPE)
    reduction.evaluate_into(
        plan, work, plan, work, output, reduction.make_workspace(executor), executor
    )
    h = 2e-4 if TEST_DTYPE == np.float32 else 1e-5
    tolerance = 3e-4 if TEST_DTYPE == np.float32 else 2e-10
    for axis, component in ((0, 0), (0, 1), (1, 0)):
        deformation = np.zeros((3, 3), dtype=TEST_DTYPE)
        deformation[axis, component] = h
        plus = prepare((np.eye(3, dtype=TEST_DTYPE) + deformation) @ cell)[2]
        minus = prepare((np.eye(3, dtype=TEST_DTYPE) - deformation) @ cell)[2]
        assert 0.5 * output[axis, component] == pytest.approx(
            (plus - minus) / (2 * h), abs=tolerance
        )


def test_reciprocal_strain_rejects_changed_cell():
    executor = ew.Executor(threads=1)
    cell = np.eye(3, dtype=TEST_DTYPE) * 6
    kernel = ew.CoulombPotentialKernel(0.8, dtype=TEST_DTYPE)
    options = dict(grid=(12, 12, 12), spline_order=4)
    reduction = ew.PreparedReciprocalStrain(cell, kernel, 2.5, executor, **options)
    plan = ew.PreparedPlan(
        cell * 1.01,
        [ew.CoulombPotentialKernel(0.8, dtype=TEST_DTYPE)],
        2,
        2.5,
        executor,
        **options,
    )
    work = plan.make_workspace(executor)
    plan.assign_source_spectrum(
        np.array([[0.2, 0.3, 0.4]], dtype=TEST_DTYPE),
        np.array([1.0], dtype=TEST_DTYPE),
        work,
        executor,
    )
    output = np.full((3, 3), 123.0, dtype=TEST_DTYPE)
    with pytest.raises(ValueError, match="[Ss]pectrum"):
        reduction.evaluate_into(
            plan, work, plan, work, output, reduction.make_workspace(executor), executor
        )
    np.testing.assert_array_equal(output, 123.0)


def test_reciprocal_strain_weights_validation():
    executor = ew.Executor(threads=1)
    kernel = ew.MultipoleKernel(
        0.8,
        1,
        derivative_order=1,
        representation=TEST_REPRESENTATION,
        dtype=TEST_DTYPE,
    )
    with pytest.raises(NotImplementedError):
        ew.PreparedReciprocalStrain(
            np.eye(3) * 6,
            ew.MultipoleKernel(
                0.8,
                1,
                derivative_order=1,
                representation=TEST_REPRESENTATION,
                dtype=TEST_DTYPE,
                strain=True,
            ),
            2.5,
            executor,
            grid=(12, 12, 12),
        )
    for weights in (np.ones(2), np.full(3, np.nan)):
        with pytest.raises(ValueError):
            ew.PreparedReciprocalStrain(
                np.eye(3) * 6,
                kernel,
                2.5,
                executor,
                grid=(12, 12, 12),
                weights=weights,
            )
