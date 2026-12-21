"""Image reuse and explicit CSR storage at the Python/C boundary."""

import numpy as np
import pytest
import libewald as ew

from features import CPU_DTYPES, supports_scalar


@pytest.fixture(params=[dtype for dtype in CPU_DTYPES if supports_scalar(dtype=dtype)])
def scalar_system(request):
    dtype = request.param
    executor = ew.Executor(threads=1)
    cell = np.eye(3, dtype=dtype) * 2
    kernel = ew.CoulombPotentialKernel(.3, dtype=dtype)
    plan = ew.PreparedPlan(cell, [kernel], 1.2, 3., executor)
    return dtype, executor, cell, plan, plan.make_workspace(executor)


@pytest.mark.parametrize("wrapped", [False, True])
def test_verlet_images_survive_half_cell_crossing(scalar_system, wrapped):
    dtype, executor, cell, plan, work = scalar_system
    positions = np.array([[.99, 0., 0.], [0., 0., 0.]], dtype=dtype)
    charges = np.array([1., -1.], dtype=dtype)
    neighbors = ew.VerletNeighborList(dtype=dtype)
    neighbors.rebuild(cell, positions, 1.2, .2, executor)
    positions[0, 0] = 1.01
    if wrapped:
        positions[0, 0] -= 2.
    assert not neighbors.needs_rebuild(cell, positions, 1.2, executor)
    expected, actual = np.empty(2, dtype=dtype), np.empty(2, dtype=dtype)
    plan.evaluate_into(positions, charges, [expected], work, executor,
                       stage=ew.Stage.real_space)
    plan.evaluate_into(positions, charges, [actual], work, executor,
                       neighbors=neighbors, stage=ew.Stage.real_space)
    np.testing.assert_allclose(actual, expected, rtol=2e-6 if dtype == np.float32 else 1e-12)


@pytest.mark.parametrize("layout", ["sliced", "reversed", "fortran"])
def test_csr_requires_packed_translation_rows(scalar_system, layout):
    dtype, executor, _, plan, work = scalar_system
    positions = np.array([[0., 0., 0.], [.5, 0., 0.]], dtype=dtype)
    charges = np.array([1., -1.], dtype=dtype)
    offsets = np.array([0, 1, 2], dtype=np.uintp)
    images = np.array([[1, 0], [0, 0]], dtype=np.uintp)
    translations = np.array([[0., 0., 0.], [2., 0., 0.]], dtype=dtype)
    if layout == "sliced":
        storage = np.zeros((2, 6), dtype=dtype)
        storage[:, ::2] = translations
        translations = storage[:, ::2]
    elif layout == "reversed":
        translations = translations[::-1]
    else:
        translations = np.asfortranarray(translations)
    result = np.full(2, 123., dtype=dtype)
    with pytest.raises(ValueError, match="contiguous packed xyz"):
        plan.evaluate_into(positions, charges, [result], work, executor,
                           neighbors=(offsets, images, translations), stage=ew.Stage.real_space)
    np.testing.assert_array_equal(result, 123.)
    plan.evaluate_into(positions, charges, [result], work, executor,
                       neighbors=(offsets, images, np.ascontiguousarray(translations)),
                       stage=ew.Stage.real_space)
    assert np.isfinite(result).all()
