"""FFT storage and differential channel metadata survive the extension boundary."""

import numpy as np
import pytest
import libewald as ew

from features import CPU_DTYPES, REPRESENTATIONS, supports_multipole


@pytest.mark.parametrize("dtype", CPU_DTYPES)
@pytest.mark.parametrize("representation", REPRESENTATIONS)
@pytest.mark.parametrize("last_extent", [19, 20])
@pytest.mark.parametrize("differentiation", [ew.MeshDifferentiation.spectral,
                                            ew.MeshDifferentiation.mesh_weights])
def test_real_fft_matches_complex_fields(dtype, representation, last_extent, differentiation):
    if not supports_multipole(representation=representation, dtype=dtype, derivative_order=2):
        pytest.skip("second derivatives unavailable")
    executor = ew.Executor(threads=1)
    cell = np.array([[6.1, .4, 0], [0, 6.4, .3], [0, 0, 6.7]], dtype=dtype)
    positions = np.array([[.25, .1, .15], [1.35, 1.2, .6]], dtype=dtype)
    sources = np.array([[1., .2, -.4], [-.3, .8, .5]], dtype=dtype)
    kernels = [ew.MultipoleKernel(.8, 1, derivative_order=d, representation=representation,
                                  dtype=dtype) for d in (0, 1, 2)]

    def evaluate(**options):
        plan = ew.PreparedPlan(cell, kernels, 2., 2.5, executor, **options)
        work = plan.make_workspace(executor)
        fields = [np.empty((2, *shape), dtype=dtype) for shape in plan.result_shapes]
        plan.evaluate_into(positions, sources, fields, work, executor,
                           stage=ew.Stage.reciprocal_space)
        return fields

    options = dict(grid=(16, 18, last_extent), spline_order=7,
                   differentiation=differentiation)
    complex_fields = evaluate(transform=ew.FftTransform.complex, **options)
    real_fields = evaluate(transform=ew.FftTransform.real, **options)
    direct_fields = evaluate()
    tolerance = 3e-5 if dtype == np.float32 else 2e-12
    for real, complex_, direct in zip(real_fields, complex_fields, direct_fields):
        np.testing.assert_allclose(real, complex_, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(real, direct, rtol=3e-3, atol=3e-5)


@pytest.mark.parametrize("dtype", CPU_DTYPES)
@pytest.mark.parametrize("transform", [ew.FftTransform.complex, ew.FftTransform.real])
def test_mesh_weight_gradient_is_the_mesh_energy_derivative(dtype, transform):
    representation = next((r for r in REPRESENTATIONS
                           if supports_multipole(representation=r, dtype=dtype,
                                                 derivative_order=1)), None)
    if representation is None:
        pytest.skip("multipole derivatives unavailable")
    executor = ew.Executor(threads=1)
    cell = np.array([[6.1, .4, 0], [0, 6.4, .3], [0, 0, 6.7]], dtype=dtype)
    positions = np.array([[.25, .1, .15], [1.35, 1.2, .6]], dtype=dtype)
    charges = np.array([1., -1.], dtype=dtype)
    kernels = [ew.MultipoleKernel(.8, 0, derivative_order=d, representation=representation,
                                  dtype=dtype) for d in (0, 1)]
    plan = ew.PreparedPlan(cell, kernels, 2., 2.5, executor, grid=(16, 18, 19),
                           spline_order=7, transform=transform,
                           differentiation=ew.MeshDifferentiation.mesh_weights)
    work = plan.make_workspace(executor)
    potential = np.empty(2, dtype=dtype)
    gradient = np.empty((2, 3), dtype=dtype)

    def energy():
        plan.evaluate_into(positions, charges, [potential, gradient], work, executor,
                           stage=ew.Stage.reciprocal_space)
        return .5 * charges @ potential

    energy()
    reference = charges[:, None] * gradient.copy()
    h = 2e-3 if dtype == np.float32 else 2e-5
    tolerance = 3e-5 if dtype == np.float32 else 2e-9
    for particle in range(2):
        for axis in range(3):
            original = positions[particle, axis]
            positions[particle, axis] = original + h
            plus = energy()
            positions[particle, axis] = original - h
            minus = energy()
            positions[particle, axis] = original
            assert (plus - minus) / (2 * h) == pytest.approx(reference[particle, axis],
                                                          abs=tolerance)
