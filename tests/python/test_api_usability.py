"""Capability discovery, cell-update reuse, and public API boundary cases."""

import math

import numpy as np
import pytest
import libewald as ew

from features import CPU_DTYPES, REPRESENTATIONS, supports_multipole, supports_scalar


def test_derivative_channel_arithmetic_boundaries():
    limit = np.iinfo(np.uintp).max
    low, high = 0, limit
    while low + 1 < high:
        middle = (low + high) // 2
        if math.comb(middle + 3, 3) <= limit:
            low = middle
        else:
            high = middle
    for order in (0, 1, 2, 10, low, high, limit):
        expected = math.comb(order + 3, 3)
        assert ew.spatial_derivative_channel_count(order) == (expected if expected <= limit else 0)
    # A huge maximum order is harmless when the requested index is small.
    assert ew.spatial_derivative_channel(limit, (0, 0, 0)) == 0
    assert ew.spatial_derivative_channel(low + 1, (low + 1, 0, 0)) == math.comb(low + 3, 3)
    for index in ((0, limit, 0), (limit, 0, 0), (limit, 1, 0), (0, 0, limit)):
        with pytest.raises(ValueError, match="overflow"):
            ew.spatial_derivative_channel(limit, index)
    for order in range(8):
        channel = math.comb(order + 2, 3)
        for x in range(order, -1, -1):
            for y in range(order - x, -1, -1):
                assert ew.spatial_derivative_channel(order, (x, y, order - x - y)) == channel
                channel += 1


@pytest.mark.parametrize("dtype", CPU_DTYPES)
@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_kernel_capabilities(dtype, representation):
    if not supports_multipole(representation=representation, dtype=dtype, derivative_order=2):
        pytest.skip("second derivatives unavailable")
    kernel = ew.MultipoleKernel(.7, 1, derivative_order=2,
                                representation=representation, dtype=dtype)
    caps = kernel.capabilities
    assert isinstance(caps, ew.KernelCapabilities)
    assert caps.differentiation_modes == (ew.MeshDifferentiation.spectral,
                                          ew.MeshDifferentiation.mesh_weights)
    assert caps.minimum_mesh_weight_spline_order == 4
    assert caps.maximum_spline_order == 8
    assert isinstance(caps.spatial_derivative_bundles, bool)
    assert isinstance(caps.reciprocal_strain, bool)
    if supports_scalar(dtype=dtype):
        scalar = ew.CoulombPotentialKernel(.7, dtype=dtype).capabilities
        assert scalar.differentiation_modes == (ew.MeshDifferentiation.spectral,)
        assert scalar.minimum_mesh_weight_spline_order == 0
        assert not scalar.spatial_derivative_bundles


@pytest.mark.parametrize("dtype", [d for d in CPU_DTYPES if supports_scalar(dtype=d)])
@pytest.mark.parametrize("mode", ["direct", "complex", "real"])
def test_cell_update_reuses_workspace_and_rejects_stale_ones(dtype, mode):
    executor = ew.Executor(threads=1)
    cell = np.eye(3, dtype=dtype) * 6
    kernel = ew.CoulombPotentialKernel(.7, dtype=dtype)
    options = {} if mode == "direct" else dict(grid=(12, 12, 13),
                                               transform=getattr(ew.FftTransform, mode))

    def prepare(lattice):
        return ew.PreparedPlan(lattice, [kernel], 2., 2.5, executor, **options)

    plan = prepare(cell)
    work, stale = plan.make_workspace(executor), plan.make_workspace(executor)
    other = prepare(cell)
    foreign = other.make_workspace(executor)
    positions = np.array([[.2, .4, .6], [1., 1.2, 1.4]], dtype=dtype)
    charges = np.array([1., -1.], dtype=dtype)
    expected, actual = np.empty(2, dtype=dtype), np.empty(2, dtype=dtype)

    def evaluate(p, w, out):
        p.evaluate_into(positions, charges, [out], w, executor)

    evaluate(plan, work, expected)
    with pytest.raises(ValueError, match="workspace"):
        plan.update_cell(cell * 1.1, executor, workspace=foreign)
    evaluate(plan, work, actual)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        plan.update_cell(np.zeros((3, 3), dtype=dtype), executor, workspace=work)
    evaluate(plan, work, actual)
    np.testing.assert_array_equal(actual, expected)
    plan.update_cell(cell * 1.1, executor, workspace=work)
    evaluate(plan, work, actual)
    fresh = prepare(cell * 1.1)
    evaluate(fresh, fresh.make_workspace(executor), expected)
    np.testing.assert_allclose(actual, expected, rtol=2e-6 if dtype == np.float32 else 1e-12)
    with pytest.raises(ValueError, match="[Ww]orkspace"):
        evaluate(plan, stale, expected)
    with pytest.raises(ValueError, match="workspace"):
        plan.update_cell(cell, executor, workspace=stale)
    evaluate(plan, work, actual)
    plan.update_cell(cell, executor)
    with pytest.raises(ValueError, match="[Ww]orkspace"):
        evaluate(plan, work, actual)


@pytest.mark.parametrize("dtype", [d for d in CPU_DTYPES if supports_scalar(dtype=d)])
@pytest.mark.parametrize("mode", ["direct", "complex", "real"])
def test_empty_verlet_and_explicit_csr(dtype, mode):
    executor = ew.Executor(threads=1)
    cell = np.eye(3, dtype=dtype) * 6
    kernel = ew.CoulombPotentialKernel(.7, dtype=dtype)
    options = {} if mode == "direct" else dict(grid=(12, 12, 13),
                                               transform=getattr(ew.FftTransform, mode))
    plan = ew.PreparedPlan(cell, [kernel], 2., 2.5, executor, **options)
    work = plan.make_workspace(executor)
    positions = np.empty((0, 3), dtype=dtype)
    charges, result = np.empty(0, dtype=dtype), np.empty(0, dtype=dtype)
    neighbors = ew.VerletNeighborList(dtype=dtype)
    neighbors.rebuild(cell, positions, 2., .2, executor)
    assert not neighbors.needs_rebuild(cell, positions, 2., executor)
    explicit = (np.array([0], dtype=np.uintp), np.empty((0, 2), dtype=np.uintp),
                np.empty((0, 3), dtype=dtype))
    for rows in (None, neighbors, explicit):
        plan.evaluate_into(positions, charges, [result], work, executor, neighbors=rows)
