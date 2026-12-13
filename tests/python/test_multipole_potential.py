"""Potential-relative orders, boundary potentials, and scalar Fourier reductions."""

import numpy as np
import pytest
import libewald as ew


@pytest.mark.parametrize("representation", ["cartesian", "symmetric", "tesseral"])
@pytest.mark.parametrize("mesh", [False, True])
def test_potential_derivative_and_boundary(representation, mesh):
    e = ew.Executor(threads=1)
    cell = np.eye(3) * 7
    positions = np.array([[0.2, 0.3, 0.4], [1.4, 1.0, 0.9]])
    # Only the second particle is a source; moving the first differentiates
    # the target coordinate without simultaneously moving a source.
    sources = np.array([[0., 0., 0.], [0.3, -0.5, 0.7]])
    kernels = [ew.MultipoleKernel(0.8, 1, d, representation=representation) for d in (0, 1)]
    assert kernels[0].result_shape == ()
    assert kernels[1].result_shape == (3,)
    if representation != "cartesian":
        assert kernels[0].spatial_derivative_bundle(order=1).result_shape == (4,)
    options = dict(grid=(32, 32, 32), spline_order=8) if mesh else {}
    plan = ew.PreparedPlan(cell, kernels, 3.0, 3.0, e, **options)
    work = plan.make_workspace(e)
    context = ew.MultipoleZeroModeContext(np.array([0.3, -0.5, 0.7]), np.linalg.det(cell), external_permittivity=1.)
    def evaluate(points):
        out = [np.empty((2, *shape)) for shape in plan.result_shapes]
        plan.evaluate_into(points, sources, out, work, e, contexts=[context] * 2)
        return out
    potential, gradient = evaluate(positions)
    h = 1e-5
    for a in range(3):
        plus, minus = positions.copy(), positions.copy()
        plus[0, a] += h
        minus[0, a] -= h
        fd = (evaluate(plus)[0][0] - evaluate(minus)[0][0]) / (2 * h)
        # PME interpolates spectral derivatives; at finite mesh spacing these
        # approximate, rather than equal, derivatives of the interpolant.
        assert gradient[0, a] == pytest.approx(fd, abs=2e-7 if mesh else 2e-10)


@pytest.mark.parametrize("representation", ["cartesian", "symmetric", "tesseral"])
def test_scalar_multipole_fourier_reduction(representation):
    e = ew.Executor(threads=1)
    cell = np.eye(3) * 7
    positions = np.array([[0.2, 0.3, 0.4], [1.4, 1.0, 0.9]])
    sources = np.array([[0.1, 0.4, -0.2], [0.3, -0.5, 0.7]])
    targets = np.array([0.8, -0.6])
    kernel = ew.MultipoleKernel(0.8, 1, representation=representation)
    strain = ew.MultipoleKernel(0.8, 1, representation=representation, strain=True)
    options = dict(grid=(16, 16, 16), spline_order=6)
    plan = ew.PreparedPlan(cell, [kernel, strain], 3., 3., e, **options)
    work = plan.make_workspace(e)
    fields = [np.empty((2, *shape)) for shape in plan.result_shapes]
    plan.evaluate_into(positions, sources, fields, work, e, stage=ew.Stage.reciprocal_space)
    target = ew.PreparedPlan(cell, [ew.CoulombPotentialKernel(0.8)], 3., 3., e, **options)
    tw = target.make_workspace(e)
    target.assign_source_spectrum(positions, targets, tw, e)
    reduction = ew.PreparedReciprocalStrain(cell, kernel, 3., e, **options)
    result = np.empty((3, 3))
    reduction.evaluate_into(plan, work, target, tw, result, reduction.make_workspace(e), e)
    np.testing.assert_allclose(result, np.einsum('n,nab->ab', targets, fields[1]), atol=2e-13)


@pytest.mark.parametrize("representation", ["cartesian", "symmetric", "tesseral"])
@pytest.mark.parametrize("source_rank", [0, 1])
@pytest.mark.parametrize("mesh", [False, True])
def test_potential_strain_and_bundle(representation, source_rank, mesh):
    e = ew.Executor(threads=1)
    cell = np.array([[6.1, 0.4, 0], [0, 6.4, 0.3], [0, 0, 6.7]])
    fractional = np.array([[0.15, 0.2, 0.3], [0.35, 0.3, 0.4]])
    sources = (np.array([1., -1.]) if source_rank == 0 else
               np.array([[0.1, 0.4, -0.2], [0.3, -0.5, 0.7]]))
    kernels = [ew.MultipoleKernel(0.8, source_rank, d, representation=representation)
               for d in (0, 1, 2)]
    kernels += [kernels[0].spatial_derivative_bundle(order=2),
                ew.MultipoleKernel(0.8, source_rank, representation=representation, strain=True)]
    options = dict(grid=(16, 16, 16), spline_order=6) if mesh else {}

    def evaluate(lattice):
        positions = fractional @ lattice.T
        moment = sources @ positions if source_rank == 0 else sources.sum(axis=0)
        if source_rank == 1 and representation == "tesseral":
            moment = moment[[1, 2, 0]]  # Tesseral rank one is z,x,y.
        context = ew.MultipoleZeroModeContext(moment, np.linalg.det(lattice), 1.)
        plan = ew.PreparedPlan(lattice, kernels, 3., 3., e, **options)
        out = [np.empty((2, *shape)) for shape in plan.result_shapes]
        plan.evaluate_into(positions, sources, out, plan.make_workspace(e), e,
                           contexts=[context] * len(kernels))
        return out

    potential, gradient, hessian, bundle, strain = evaluate(cell)
    assert bundle.shape == (2, 10)
    np.testing.assert_allclose(bundle[:, 0], potential, atol=1e-13)
    np.testing.assert_allclose(bundle[:, 1:4], gradient, atol=1e-13)
    packed_hessian = hessian[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)] if representation == "cartesian" else hessian
    np.testing.assert_allclose(bundle[:, 4:], packed_hessian, atol=1e-13)
    h = 1e-5
    for a in range(3):
        for b in range(3):
            deformation = np.zeros((3, 3))
            deformation[a, b] = h
            plus = evaluate((np.eye(3) + deformation) @ cell)[0]
            minus = evaluate((np.eye(3) - deformation) @ cell)[0]
            np.testing.assert_allclose(strain[:, a, b], (plus - minus) / (2 * h), atol=3e-9)


@pytest.mark.parametrize("representation", ["cartesian", "symmetric", "tesseral"])
@pytest.mark.parametrize("source_rank", [0, 1])
@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("convention", ["physical_potential", "raw_derivative"])
def test_runtime_electric_field(representation, source_rank, mesh, convention):
    """The sign survives prepared stages, bundles and Fourier strain reduction."""
    e = ew.Executor(threads=1)
    cell = np.eye(3) * 7
    positions = np.array([[0.2, 0.3, 0.4], [1.4, 1.0, 0.9]])
    common = dict(representation=representation, convention=convention)
    gradient = ew.MultipoleKernel(.8, source_rank, 1, **common)
    field = ew.MultipoleKernel(.8, source_rank, 1,
                              result_convention="electric_field", **common)
    strain = ew.MultipoleKernel(.8, source_rank, 1, strain=True,
                               result_convention="electric_field", **common)
    gradient_strain = ew.MultipoleKernel(.8, source_rank, 1, strain=True, **common)
    sources = np.arange(2 * np.prod(gradient.source_shape, dtype=int), dtype=float).reshape(
        2, *gradient.source_shape) * .1 + .2
    kernels = [gradient, field, gradient_strain, strain,
               gradient.spatial_derivative_bundle(order=1), field.spatial_derivative_bundle(order=1)]
    options = dict(grid=(12, 12, 12), spline_order=6) if mesh else {}
    plan = ew.PreparedPlan(cell, kernels, 3., 3., e, **options)
    work = plan.make_workspace(e)
    context = ew.MultipoleZeroModeContext(np.array([.3, -.5, .7]), np.linalg.det(cell),
                                         external_permittivity=1.)
    out = [np.empty((2, *shape)) for shape in plan.result_shapes]
    for stage in (ew.Stage.real_space, ew.Stage.reciprocal_space, ew.Stage.self_correction,
                  ew.Stage.zero_mode):
        plan.evaluate_into(positions, sources, out, work, e, stage=stage, contexts=[context] * len(kernels))
        for a, b in ((0, 1), (2, 3), (4, 5)):
            np.testing.assert_allclose(out[b], -out[a], atol=2e-13, rtol=2e-13)
    if not mesh:
        return
    # Use the same signed kernel in the optimized global reciprocal reduction.
    plan.evaluate_into(positions, sources, out, work, e, stage=ew.Stage.reciprocal_space)
    target = ew.PreparedPlan(cell, [ew.MultipoleKernel(.8, 1)], 3., 3., e, **options)
    tw = target.make_workspace(e)
    targets = np.array([[.2, .4, -.1], [-.3, .5, .6]])
    target.assign_source_spectrum(positions, targets, tw, e)
    reduction = ew.PreparedReciprocalStrain(cell, field, 3., e, **options)
    result = np.empty((3, 3))
    reduction.evaluate_into(plan, work, target, tw, result, reduction.make_workspace(e), e)
    np.testing.assert_allclose(result, np.einsum('nc,ncab->ab', targets, out[3]), atol=2e-13)


def test_invalid_runtime_result_convention():
    with pytest.raises((ValueError, RuntimeError), match="order"):
        ew.MultipoleKernel(.8, 1, 0, result_convention="electric_field")
    with pytest.raises(ValueError, match="result convention"):
        ew.MultipoleKernel(.8, 1, 1, result_convention="unknown")
