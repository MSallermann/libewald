"""Global Fourier contractions agree with the particle strain-field API."""

import numpy as np
import pytest

import libewald as ew


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("representation", ["cartesian", "symmetric", "tesseral"])
@pytest.mark.parametrize("order", [2, 6, 8])
@pytest.mark.parametrize("source_rank", [0, 1])
def test_reciprocal_strain_matches_interpolated_fields(dtype, representation, order, source_rank):
    e = ew.Executor(threads=2)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    positions = np.array([[0.25, 0.10, 0.15], [1.35, 1.20, 0.6]], dtype=dtype)
    sources = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]], dtype=dtype)
    if source_rank == 0:
        sources = sources[:, 0].copy()
    targets = np.array([[0.3, -0.4, 0.1], [0.2, 0.7, -0.6]], dtype=dtype)
    # Nonuniform, strided weights exercise the host metadata conversion.
    weights = np.array([0.7, 9.0, -0.2, 9.0, 1.3, 9.0], dtype=dtype)[::2]
    k = ew.MultipoleKernel(0.8, source_rank, representation=representation, dtype=dtype, derivative_order=1)
    strain = ew.MultipoleKernel(
        0.8, source_rank, representation=representation, dtype=dtype, strain=True,
        derivative_order=1,
    )
    options = dict(grid=(12, 14, 16), spline_order=order)
    plan = ew.PreparedPlan(cell, [k, strain], 2.0, 2.5, e, **options)
    sw = plan.make_workspace(e)
    # Target coefficients live in Cartesian result space, even for tesseral sources.
    target = ew.PreparedPlan(
        cell, [ew.MultipoleKernel(0.8, 1, dtype=dtype, derivative_order=1)], 2.0, 2.5, e, **options
    )
    tw = target.make_workspace(e)
    reduction = ew.PreparedReciprocalStrain(cell, k, 2.5, e, weights=weights, **options)
    work = reduction.make_workspace(e)
    output = np.empty((3, 3), dtype=dtype)
    with pytest.raises(ValueError, match="spectrum"):
        reduction.evaluate_into(plan, sw, target, tw, output, work, e)
    fields = [np.empty((2, *shape), dtype=dtype) for shape in plan.result_shapes]
    plan.evaluate_into(positions, sources, fields, sw, e, stage=ew.Stage.reciprocal_space)
    target.assign_source_spectrum(positions, targets, tw, e)
    reduction.evaluate_into(plan, sw, target, tw, output, work, e)
    expected = np.einsum("nc,c,ncab->ab", targets, weights, fields[1])
    tol = 3e-6 if dtype == np.float32 else 2e-13
    np.testing.assert_allclose(output, expected, rtol=tol, atol=tol)
    # Assignment-only must give the same answer and must replace old coefficients.
    plan.assign_source_spectrum(positions, sources * 2, sw, e)
    reduction.evaluate_into(plan, sw, target, tw, output, work, e)
    np.testing.assert_allclose(output, 2 * expected, rtol=tol, atol=tol)
    other = ew.PreparedReciprocalStrain(cell, k, 2.5, e, **options)
    with pytest.raises(ValueError, match="another preparation"):
        reduction.evaluate_into(plan, sw, target, tw, output, other.make_workspace(e), e)
    with pytest.raises(ValueError, match="contiguous"):
        reduction.evaluate_into(plan, sw, target, tw, output.T, work, e)
    plan.update_cell(cell * 1.01, e)
    with pytest.raises(ValueError, match="spectrum"):
        reduction.evaluate_into(plan, sw, target, tw, output, work, e)


def test_scalar_reciprocal_strain_energy_finite_difference():
    e = ew.Executor(threads=1)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    fractional = np.array([[0.15, 0.2, 0.3], [0.7, 0.4, 0.5]])
    charges = np.array([1.0, -1.0])
    k = ew.CoulombPotentialKernel(0.8)
    options = dict(grid=(16, 16, 16), spline_order=6)

    def prepare(lattice):
        plan = ew.PreparedPlan(lattice, [k], 2.0, 2.5, e, **options)
        work = plan.make_workspace(e)
        values = np.empty(2)
        plan.evaluate_into(
            fractional @ lattice.T, charges, [values], work, e,
            stage=ew.Stage.reciprocal_space,
        )
        return plan, work, 0.5 * charges @ values

    plan, work, _ = prepare(cell)
    reduction = ew.PreparedReciprocalStrain(cell, k, 2.5, e, **options)
    output = np.empty((3, 3))
    reduction.evaluate_into(plan, work, plan, work, output, reduction.make_workspace(e), e)
    h = 1e-5
    for a in range(3):
        for b in range(3):
            deformation = np.zeros((3, 3))
            deformation[a, b] = h
            plus = prepare((np.eye(3) + deformation) @ cell)[2]
            minus = prepare((np.eye(3) - deformation) @ cell)[2]
            assert 0.5 * output[a, b] == pytest.approx((plus - minus) / (2 * h), abs=2e-10)


@pytest.mark.parametrize("mismatch", ["cell", "grid", "spline_order", "dtype"])
def test_reciprocal_strain_rejects_incompatible_spectra(mismatch):
    e = ew.Executor(threads=1)
    cell = np.eye(3) * 6
    k = ew.CoulombPotentialKernel(0.8)
    options = dict(grid=(12, 12, 12), spline_order=4)
    reduction = ew.PreparedReciprocalStrain(cell, k, 2.5, e, **options)
    if mismatch == "cell":
        cell = cell * 1.01
    elif mismatch == "grid":
        options["grid"] = (14, 12, 12)
    elif mismatch == "spline_order":
        options["spline_order"] = 6
    dtype = np.float32 if mismatch == "dtype" else np.float64
    plan = ew.PreparedPlan(
        cell, [ew.CoulombPotentialKernel(0.8, dtype=dtype)], 2, 2.5, e, **options
    )
    work = plan.make_workspace(e)
    plan.assign_source_spectrum(
        np.array([[0.2, 0.3, 0.4]], dtype=dtype), np.array([1.0], dtype=dtype), work, e
    )
    output = np.full((3, 3), 123.0)
    with pytest.raises(ValueError, match="[Ss]pectrum"):
        reduction.evaluate_into(plan, work, plan, work, output, reduction.make_workspace(e), e)
    np.testing.assert_array_equal(output, 123.0)


def test_reciprocal_strain_weights_validation():
    e = ew.Executor(threads=1)
    k = ew.MultipoleKernel(0.8, 1, derivative_order=1)
    with pytest.raises(NotImplementedError):
        ew.PreparedReciprocalStrain(
            np.eye(3) * 6, ew.MultipoleKernel(0.8, 1, strain=True, derivative_order=1),
            2.5, e, grid=(12, 12, 12),
        )
    for weights in (np.ones(2), np.ones(3, dtype=np.float32), np.full(3, np.nan)):
        with pytest.raises(ValueError):
            ew.PreparedReciprocalStrain(
                np.eye(3) * 6, k, 2.5, e, grid=(12, 12, 12), weights=weights
            )


@pytest.mark.parametrize("kind", [0, 1])
def test_high_rank_packed_reciprocal_strain(kind):
    import ctypes
    import os
    from pathlib import Path

    path = Path(os.environ.get(
        "LIBEWALD_RECIPROCAL_KERNELS", "build/libtest_reciprocal_kernels.so"
    ))
    if not path.exists():
        pytest.skip("build test_reciprocal_kernels for high-rank ABI coverage")
    module = ctypes.CDLL(str(path.resolve()))
    module.test_reciprocal_kernel.argtypes = [
        ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
    ]

    def kernel(which, strain=False):
        pointer = ctypes.c_void_p()
        assert module.test_reciprocal_kernel(which, strain, ctypes.byref(pointer)) == 0
        return ew.Kernel.from_address(pointer.value, owner=module)

    k, strain, target_kernel = kernel(kind), kernel(kind, True), kernel(2)
    e = ew.Executor(threads=2)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    options = dict(grid=(12, 14, 16), spline_order=8)
    plan = ew.PreparedPlan(cell, [k, strain], 2, 2.5, e, **options)
    target = ew.PreparedPlan(cell, [target_kernel], 2, 2.5, e, **options)
    sw, tw = plan.make_workspace(e), target.make_workspace(e)
    positions = np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]])
    rng = np.random.default_rng(42)
    sources = rng.normal(size=(2, *k.source_shape))
    targets = rng.normal(size=(2, 6))
    weights = np.array([1., 2., 2., 1., 2., 1.])
    fields = [np.empty((2, *shape)) for shape in plan.result_shapes]
    plan.evaluate_into(positions, sources, fields, sw, e, stage=ew.Stage.reciprocal_space)
    target.assign_source_spectrum(positions, targets, tw, e)
    reduction = ew.PreparedReciprocalStrain(cell, k, 2.5, e, weights=weights, **options)
    output = np.empty((3, 3))
    reduction.evaluate_into(plan, sw, target, tw, output, reduction.make_workspace(e), e)
    np.testing.assert_allclose(
        output, np.einsum("nc,c,ncab->ab", targets, weights, fields[1]),
        atol=2e-12, rtol=2e-12,
    )
    h = 1e-5
    for a, b in ((0, 0), (0, 1), (2, 0), (2, 2)):
        energies = []
        for sign in (-1, 1):
            deformation = np.eye(3)
            deformation[a, b] += sign * h
            deformed = ew.PreparedPlan(deformation @ cell, [k], 2, 2.5, e, **options)
            values = np.empty_like(fields[0])
            deformed.evaluate_into(
                positions @ deformation.T, sources, [values], deformed.make_workspace(e), e,
                stage=ew.Stage.reciprocal_space,
            )
            energies.append(np.einsum("nc,c,nc->", targets, weights, values))
        assert output[a, b] == pytest.approx((energies[1] - energies[0]) / (2 * h), abs=3e-9)


def test_cuda_reciprocal_strain_buffers():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    with cp.cuda.Stream(non_blocking=True) as stream:
        e = ew.Executor(backend="cuda", stream=stream.ptr)
        k = ew.CoulombPotentialKernel(0.8, backend="cuda")
        strain = ew.CoulombPotentialKernel(0.8, backend="cuda", strain=True)
        cell = np.eye(3) * 6
        options = dict(grid=(12, 12, 12), spline_order=6)
        plan = ew.PreparedPlan(cell, [strain], 2, 2.5, e, **options)
        work = plan.make_workspace(e)
        positions = cp.asarray([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]])
        charges = cp.asarray([1.0, -1.0])
        field = cp.empty((2, 3, 3))
        plan.evaluate_into(positions, charges, [field], work, e, stage=ew.Stage.reciprocal_space)
        reduction = ew.PreparedReciprocalStrain(
            cell, k, 2.5, e, weights=np.array(0.5), **options
        )
        output = cp.empty((3, 3))
        scratch = reduction.make_workspace(e)
        reduction.evaluate_into(plan, work, plan, work, output, scratch, e)
        cp.testing.assert_allclose(output, 0.5 * (field[0] - field[1]), rtol=2e-12, atol=2e-12)
        plan.assign_source_spectrum(positions, charges, work, e)
        reduction.evaluate_into(plan, work, plan, work, output, scratch, e)
        cp.testing.assert_allclose(output, 0.5 * (field[0] - field[1]), rtol=2e-12, atol=2e-12)
