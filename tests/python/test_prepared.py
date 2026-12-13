"""Exercise Python ownership and buffer conversion through the C API."""

from array import array
import ctypes
import gc
import os
from pathlib import Path

import numpy as np
import pytest

import libewald as ew


# Match LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER for deliberately reduced test builds.
MAX_MULTIPOLE_ORDER = int(os.environ.get("LIBEWALD_TEST_MAX_MULTIPOLE_ORDER", "4"))


@pytest.fixture(params=[np.float32, np.float64])
def system(request):
    dtype = request.param
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    positions = np.array([[0.25, 0.10, 0.15], [1.35, 1.20, 0.6]], dtype=dtype)
    sources = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]], dtype=dtype)
    return dtype, cell, positions, sources


def prepared(system, mesh=False):
    dtype, cell, positions, sources = system
    executor = ew.Executor(threads=2)
    kernels = [ew.MultipoleKernel(0.8, 1, d + 1, dtype=dtype) for d in (0, 1)]
    kernels += [ew.MultipoleKernel(0.8, 1, dtype=dtype, strain=True, derivative_order=1)]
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


@pytest.mark.parametrize("mesh", [False, True])
def test_runtime_list_stages_and_reuse(system, mesh):
    dtype, _, positions, sources = system
    executor, plan, scratch, context, outputs = prepared(system, mesh)
    assert plan.source_shape == (3,)
    assert plan.result_shapes == ((3,), (3, 3), (3, 3, 3))
    plan.evaluate_into(
        positions, sources, outputs, scratch, executor, contexts=[context] * 3
    )
    expected = [v.copy() for v in outputs]
    for i, stage in enumerate(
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
            write=ew.WriteMode.overwrite if i == 0 else ew.WriteMode.add,
        )
    for result, reference in zip(outputs, expected):
        np.testing.assert_allclose(
            result,
            reference,
            rtol=2e-6 if dtype == np.float32 else 1e-13,
            atol=1e-7 if dtype == np.float32 else 1e-14,
        )
    sources *= 2
    context.update(sources.sum(axis=0), np.linalg.det(system[1]))
    plan.evaluate_into(
        positions, sources, outputs, scratch, executor, contexts=[context] * 3
    )
    for result, reference in zip(outputs, expected):
        np.testing.assert_allclose(result, 2 * reference, rtol=1e-6, atol=1e-7)


def test_pme_matches_direct(system):
    results = []
    for mesh in (False, True):
        e, p, w, c, out = prepared(system, mesh)
        p.evaluate_into(system[2], system[3], out, w, e, contexts=[c] * 3)
        results.append(out)
    for direct, mesh in zip(*results):
        np.testing.assert_allclose(mesh, direct, rtol=0, atol=2e-6)


@pytest.mark.parametrize("order", [1, 2, 4, 6, 8])
def test_spline_orders(order):
    executor = ew.Executor(threads=1)
    plan = ew.PreparedPlan(
        np.eye(3) * 6,
        [ew.CoulombPotentialKernel(0.8)],
        2,
        2.5,
        executor,
        grid=(24,) * 3,
        spline_order=order,
    )
    w = plan.make_workspace(executor)
    out = np.empty(2)
    plan.evaluate_into(
        np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]]),
        np.array([1.0, -1.0]),
        [out],
        w,
        executor,
    )
    assert np.isfinite(out).all()


@pytest.mark.parametrize(
    ("representation", "expected_shape"),
    [
        ("symmetric", (15,)),
        ("tesseral", (9,)),
    ],
)
def test_compressed_multipole_factories_support_rank_four(representation, expected_shape):
    if MAX_MULTIPOLE_ORDER < 4:
        pytest.skip("rank four disabled in this test build")
    kernel = ew.MultipoleKernel(
        0.8, multipole_order=4, representation=representation,
        derivative_order=1,
    )
    assert kernel.source_shape == expected_shape
    assert kernel.result_shape == (3,)


def test_spatial_derivative_bundle_uses_layout_helpers():
    kernel = ew.MultipoleKernel(0.8, multipole_order=0, derivative_order=1).spatial_derivative_bundle()
    assert kernel.source_shape == ()
    assert kernel.result_shape == (3, 4)
    assert ew.spatial_derivative_channel_count(1) == 4
    assert ew.spatial_derivative_channel(1, (0, 0, 0)) == 0
    assert ew.spatial_derivative_channel(1, (1, 0, 0)) == 1


@pytest.mark.parametrize("representation", ["symmetric", "tesseral"])
def test_compressed_field_and_bundle_shapes(representation):
    kernel = ew.MultipoleKernel(0.8, multipole_order=0, representation=representation, derivative_order=1)
    assert kernel.spatial_derivative_bundle(order=1).result_shape == (9,)
    derivative = ew.MultipoleKernel(
        0.8, multipole_order=0, derivative_order=2, representation=representation
    )
    assert derivative.result_shape == (6,)
    assert derivative.spatial_derivative_bundle(order=1).result_shape == (16,)
    strain = ew.MultipoleKernel(
        0.8,
        multipole_order=0,
        derivative_order=2,
        representation=representation,
        strain=True,
    )
    assert strain.result_shape == (6, 3, 3)


def test_arbitrary_buffers_and_strides():
    e = ew.Executor(threads=1)
    p = ew.PreparedPlan(np.eye(3) * 6, [ew.CoulombPotentialKernel(0.8)], 2.0, 2.5, e)
    w = p.make_workspace(e)
    positions = np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]])
    charges = array("d", [1.0, -1.0])
    result = array("d", [0.0, 0.0])
    p.evaluate_into(memoryview(positions), charges, [result], w, e)
    strided = np.full((2, 2), 123.0)
    p.evaluate_into(
        positions[::-1], memoryview(charges)[::-1], [strided[::-1, 1]], w, e
    )
    np.testing.assert_allclose(strided[:, 1], result)
    np.testing.assert_array_equal(strided[:, 0], 123.0)


def test_reject_invalid_buffers_before_writing(system):
    dtype, _, positions, sources = system
    e, p, w, c, out = prepared(system)
    for a in out:
        a.fill(123.0)
    with pytest.raises((TypeError, ValueError)):
        p.evaluate_into(
            positions.astype(np.int64), sources, out, w, e, contexts=[c] * 3
        )
    with pytest.raises(ValueError):
        p.evaluate_into(positions, sources, out, w, e)  # Missing required context.
    wrong = [out[0], np.empty((2, 2, 2), dtype=dtype), out[2]]
    with pytest.raises(ValueError):
        p.evaluate_into(positions, sources, wrong, w, e, contexts=[c] * 3)
    for a in out:
        np.testing.assert_array_equal(a, 123.0)
    out[0].flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        p.evaluate_into(positions, sources, out, w, e, contexts=[c] * 3)


def test_context_type_and_precision(system):
    dtype, cell, positions, sources = system
    e, p, w, c, out = prepared(system)
    wrong = ew.YukawaZeroModeContext(0.0, np.linalg.det(cell), dtype=dtype)
    with pytest.raises(ValueError):
        p.evaluate_into(positions, sources, out, w, e, contexts=[wrong] * 3)
    wrong = ew.MultipoleZeroModeContext(
        [0, 0, 0],
        np.linalg.det(cell),
        dtype=np.float64 if dtype == np.float32 else np.float32,
    )
    with pytest.raises(ValueError):
        p.evaluate_into(positions, sources, out, w, e, contexts=[wrong] * 3)


def test_update_invalidates_workspace(system):
    _, cell, positions, sources = system
    e, p, w, c, out = prepared(system)
    p.update_cell(cell * 1.01, e)
    c.update(sources.sum(axis=0), np.linalg.det(cell * 1.01))
    with pytest.raises(ValueError):
        p.evaluate_into(positions, sources, out, w, e, contexts=[c] * 3)
    w = p.make_workspace(e)
    p.evaluate_into(positions, sources, out, w, e, contexts=[c] * 3)
    other = prepared(system)[1]
    with pytest.raises(ValueError):
        other.evaluate_into(positions, sources, out, w, e, contexts=[c] * 3)


def test_supplied_csr(system):
    e, p, w, c, out = prepared(system)
    p.evaluate_into(system[2], system[3], out, w, e, contexts=[c] * 3)
    expected = [a.copy() for a in out]
    csr = (
        np.array([0, 2, 4], dtype=np.uintp),
        np.array([[0, 0], [1, 0], [0, 0], [1, 0]], dtype=np.uintp),
        np.zeros((1, 3), dtype=system[0]),
    )
    p.evaluate_into(system[2], system[3], out, w, e, contexts=[c] * 3, neighbors=csr)
    for a, b in zip(out, expected):
        np.testing.assert_array_equal(a, b)
    csr[1][0, 0] = 2
    with pytest.raises(ValueError):
        p.evaluate_into(
            system[2], system[3], out, w, e, contexts=[c] * 3, neighbors=csr
        )


@pytest.mark.parametrize(
    "kind", ["coulomb", "yukawa", "charge", "dipole", "quadrupole"]
)
@pytest.mark.parametrize("mesh", [False, True])
def test_builtin_strain_finite_difference(kind, mesh):
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    positions = np.array([[0.25, 0.1, 0.15], [1.35, 1.2, 0.6]])
    e = ew.Executor(threads=1)
    if kind == "coulomb":
        factory = lambda strain: ew.CoulombPotentialKernel(0.8, strain=strain)
        sources = np.array([1.0, -1.0])
    elif kind == "yukawa":
        factory = lambda strain: ew.YukawaChargeKernel(0.8, 0.6, strain=strain)
        sources = np.array([1.0, 0.5])
    else:
        order = {"charge": 0, "dipole": 1, "quadrupole": 2}[kind]
        if order > MAX_MULTIPOLE_ORDER:
            pytest.skip("multipole rank disabled in this test build")
        factory = lambda strain: ew.MultipoleKernel(0.8, order, strain=strain, derivative_order=1)
        sources = (
            np.arange(2 * 3**order, dtype=float).reshape((2,) + (3,) * order) / 7
        )
        if order == 0:
            sources = np.array([1.0, -1.0])
    p = ew.PreparedPlan(
        cell,
        [factory(False), factory(True)],
        2,
        2.5,
        e,
        **(dict(grid=(24,) * 3, spline_order=6) if mesh else {})
    )

    def evaluate(lattice, points):
        p.update_cell(lattice, e)
        w = p.make_workspace(e)
        if kind == "coulomb":
            c = None
        elif kind == "yukawa":
            c = ew.YukawaZeroModeContext(sources.sum(), np.linalg.det(lattice))
        else:
            moment = (
                sources @ points
                if order == 0
                else sources.sum(axis=0)
                if order == 1
                else np.zeros(3)
            )
            c = ew.MultipoleZeroModeContext(moment, np.linalg.det(lattice), 1.0)
        out = [np.empty((2, *shape)) for shape in p.result_shapes]
        p.evaluate_into(points, sources, out, w, e, contexts=[c, c])
        return out

    _, strain = evaluate(cell, positions)
    h = 1e-5
    for a, b in [(0, 0), (0, 1), (1, 0)]:
        deformation = np.eye(3)
        deformation[a, b] += h
        plus = evaluate(deformation @ cell, positions @ deformation.T)[0]
        deformation[a, b] -= 2 * h
        minus = evaluate(deformation @ cell, positions @ deformation.T)[0]
        np.testing.assert_allclose(
            strain[..., a, b], (plus - minus) / (2 * h), rtol=0, atol=2e-8
        )


def test_custom_compiled_factory():
    path = Path(
        os.environ.get("LIBEWALD_CUSTOM_KERNEL", "build/libexample_custom_kernel.so")
    )
    if not path.exists():
        pytest.skip("build example_custom_kernel to test external factory loading")
    module = ctypes.CDLL(str(path.resolve()))
    module.example_yukawa_kernel.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    module.example_yukawa_context.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    kernels = []
    for derivative in (0, 1, 2):
        pointer = ctypes.c_void_p()
        assert (
            module.example_yukawa_kernel(0.8, 0.6, derivative, ctypes.byref(pointer))
            == 0
        )
        kernels.append(ew.Kernel.from_address(pointer.value, owner=module))
    pointer = ctypes.c_void_p()
    assert (
        module.example_yukawa_context(
            (ctypes.c_double * 2)(0.0, 0.0), 216.0, ctypes.byref(pointer)
        )
        == 0
    )
    context = ew.Context.from_address(pointer.value, owner=module)
    e = ew.Executor(threads=1)
    p = ew.PreparedPlan(np.eye(3) * 6, kernels, 2, 2.5, e)
    w = p.make_workspace(e)
    del kernels, module
    gc.collect()
    outputs = [np.empty((2, *shape)) for shape in p.result_shapes]
    p.evaluate_into(
        np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]]),
        np.array([[1.0, 0.2], [-1.0, -0.2]]),
        outputs,
        w,
        e,
        contexts=[context] * 3,
    )
    assert all(np.isfinite(a).all() for a in outputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("representation", ["scalar", "cartesian", "symmetric", "tesseral"])
@pytest.mark.parametrize("derivative_order,result_convention", [
    (0, "potential_derivative"), (1, "potential_derivative"), (1, "electric_field")])
def test_cuda_arrays(dtype, representation, derivative_order, result_convention):
    """Use actual CUDA allocations without requiring CuPy as a test dependency."""
    import ctypes.util

    name = ctypes.util.find_library("cudart")
    if name is None:
        candidates = list(Path("/usr/local").glob("cuda*/lib64/libcudart.so*"))
        if not candidates:
            pytest.skip("CUDA runtime unavailable")
        name = str(candidates[0])
    runtime = ctypes.CDLL(name)
    runtime.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    count = ctypes.c_int()
    if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value == 0:
        pytest.skip("CUDA device unavailable")
    runtime.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    runtime.cudaFree.argtypes = [ctypes.c_void_p]
    runtime.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    runtime.cudaSetDevice.argtypes = [ctypes.c_int]
    assert runtime.cudaSetDevice(0) == 0
    try:
        executor = ew.Executor("cuda", device=0)
    except NotImplementedError:
        pytest.skip("C API built without CUDA")

    class DeviceArray:
        def __init__(self, value):
            self.host = np.ascontiguousarray(value)
            self.pointer = ctypes.c_void_p()
            assert runtime.cudaMalloc(ctypes.byref(self.pointer), self.host.nbytes) == 0
            assert (
                runtime.cudaMemcpy(
                    self.pointer, self.host.ctypes.data, self.host.nbytes, 1
                )
                == 0
            )

        @property
        def __cuda_array_interface__(self):
            return dict(
                version=3,
                shape=self.host.shape,
                typestr=self.host.dtype.str,
                strides=None,
                data=(self.pointer.value, False),
                stream=1,
            )

        def __dlpack_device__(self):
            return (2, 0)

        def download(self):
            assert (
                runtime.cudaMemcpy(
                    self.host.ctypes.data, self.pointer, self.host.nbytes, 2
                )
                == 0
            )
            return self.host

        def __del__(self):
            runtime.cudaFree(self.pointer)

    positions = np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]], dtype=dtype)
    sources = np.array([1.0, -1.0], dtype=dtype)
    contexts = None
    if representation != "scalar":
        sources = np.array([[0.7, 0.2, -0.3], [-0.4, 0.8, 0.1]], dtype=dtype)
        contexts = [ew.MultipoleZeroModeContext([0.3, 1.0, -0.2], 216, 1, dtype=dtype)] * 2

    def kernel(backend, strain):
        if representation == "scalar":
            return ew.CoulombPotentialKernel(0.8, dtype=dtype, backend=backend, strain=strain)
        return ew.MultipoleKernel(
            0.8, 1, representation=representation, dtype=dtype, backend=backend, strain=strain,
            derivative_order=derivative_order, result_convention=result_convention,
        )

    for grid in (None, (24,) * 3):
        cpu = ew.Executor(threads=1)
        cpu_kernels = [kernel("openmp", strain) for strain in (False, True)]
        gpu_kernels = [kernel("cuda", strain) for strain in (False, True)]
        reference = ew.PreparedPlan(np.eye(3) * 6, cpu_kernels, 2, 2.5, cpu, grid=grid)
        expected = [
            np.empty((2, *shape), dtype=dtype) for shape in reference.result_shapes
        ]
        reference.evaluate_into(
            positions, sources, expected, reference.make_workspace(cpu), cpu, contexts=contexts
        )
        plan = ew.PreparedPlan(np.eye(3) * 6, gpu_kernels, 2, 2.5, executor, grid=grid)
        workspace = plan.make_workspace(executor)
        a, b = DeviceArray(positions), DeviceArray(sources)
        outputs = [DeviceArray(np.zeros_like(value)) for value in expected]
        neighbors = ew.VerletNeighborList(dtype=dtype, backend="cuda")
        neighbors.rebuild(np.eye(3) * 6, a, 2.0, 0.5, executor)
        assert not neighbors.needs_rebuild(np.eye(3) * 6, a, 2.0, executor)
        plan.evaluate_into(
            a, b, outputs, workspace, executor, neighbors=neighbors, contexts=contexts
        )
        for output, value in zip(outputs, expected):
            np.testing.assert_allclose(
                output.download(),
                value,
                rtol=0,
                atol=1e-6 if dtype == np.float32 else 1e-12,
            )
        if grid is not None:
            # Exercise the Fourier reduction with real device buffers even when
            # CuPy is unavailable. The interpolated strain field gives an independent
            # reference for the source-weighted global sum.
            reference.evaluate_into(
                positions, sources, expected, reference.make_workspace(cpu), cpu,
                stage=ew.Stage.reciprocal_space,
            )
            reduction = ew.PreparedReciprocalStrain(
                np.eye(3) * 6, gpu_kernels[0], 2.5, executor, grid=grid,
                weights=np.full(reference.result_shapes[0], 0.5, dtype=dtype),
            )
            result = DeviceArray(np.zeros((3, 3), dtype=dtype))
            scratch = reduction.make_workspace(executor)
            target_plan, target_work, targets = plan, workspace, sources
            if derivative_order == 0 and representation != "scalar":
                targets = np.array([0.3, -0.8], dtype=dtype)
                device_targets = DeviceArray(targets)
                target_plan = ew.PreparedPlan(
                    np.eye(3) * 6,
                    [ew.CoulombPotentialKernel(0.8, dtype=dtype, backend="cuda")],
                    2, 2.5, executor, grid=grid,
                )
                target_work = target_plan.make_workspace(executor)
                target_plan.assign_source_spectrum(a, device_targets, target_work, executor)
            for assign_only in (False, True):
                if assign_only:
                    plan.assign_source_spectrum(a, b, workspace, executor)
                reduction.evaluate_into(
                    plan, workspace, target_plan, target_work, result, scratch, executor
                )
                np.testing.assert_allclose(
                    result.download(),
                    0.5 * np.tensordot(targets, expected[1], axes=targets.ndim),
                    rtol=0, atol=1e-6 if dtype == np.float32 else 1e-12,
                )


def test_builtin_neighbors_and_minimum_grid(system):
    dtype, cell, positions, sources = system
    e, p, w, c, out = prepared(system)
    neighbors = ew.VerletNeighborList(dtype=dtype)
    assert neighbors.needs_rebuild(cell, positions, 2.0, e)
    neighbors.rebuild(cell, positions, 2.0, 0.5, e)
    assert not neighbors.needs_rebuild(cell, positions, 2.0, e)
    moved = positions.copy()
    moved[0, 0] += 0.3
    assert neighbors.needs_rebuild(cell, moved, 2.0, e)
    assert neighbors.needs_rebuild(cell * 1.01, positions, 2.0, e)
    p.evaluate_into(positions, sources, out, w, e, contexts=[c] * 3)
    expected = [v.copy() for v in out]
    p.evaluate_into(
        positions, sources, out, w, e, contexts=[c] * 3, neighbors=neighbors
    )
    for value, reference in zip(out, expected):
        np.testing.assert_array_equal(value, reference)
    assert ew.minimum_particle_mesh_grid(np.eye(3) * 2 * np.pi, 1.01) == (3, 3, 3)


def test_raw_convention_and_bad_parameters():
    e = ew.Executor(threads=1)
    kernels = [
        ew.MultipoleKernel(0.8, 0, convention=convention, derivative_order=1)
        for convention in ("physical_potential", "raw_derivative")
    ]
    p = ew.PreparedPlan(np.eye(3) * 6, kernels, 2, 2.5, e)
    c = ew.MultipoleZeroModeContext([0, 0, 0], 216)
    outputs = [np.empty((2, 3)) for _ in kernels]
    p.evaluate_into(
        np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]]),
        np.array([1.0, -1.0]),
        outputs,
        p.make_workspace(e),
        e,
        contexts=[c, c],
    )
    # Rank-zero sources have the same sign in both conventions.
    np.testing.assert_array_equal(outputs[0], outputs[1])
    with pytest.raises(ValueError):
        ew.YukawaChargeKernel(0.8, -0.1)
    with pytest.raises(NotImplementedError):
        ew.MultipoleKernel(0.8, 65535, derivative_order=1)
    with pytest.raises(ValueError):
        ew.PreparedPlan(np.eye(3) * 6, kernels, 2, 2.5, e, grid=(0, 0, 0))
