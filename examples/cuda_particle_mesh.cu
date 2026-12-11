#include <array>
#include <iostream>
#include <libewald/backends/cufft.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/execution/cuda.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <vector>

int main()
{
    try
    {
        using Real = float;
        using Kernel =
            libewald::CartesianMultipoleKernel<1,
                                               0,
                                               libewald::MultipoleKernelConvention::physical_field,
                                               Real>;
        libewald::Tensor<Real, 3, 3> lattice;
        for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = Real{4};
        libewald::CudaHostBuffer<Real>     host_positions(6), host_dipoles(6), host_field(6);
        libewald::TensorFieldView<Real, 3> positions(host_positions.data(), 2);
        libewald::TensorFieldView<Real, 3> dipoles(host_dipoles.data(), 2);
        libewald::TensorFieldView<Real, 3> field(host_field.data(), 2);
        positions(1, 0) = Real{1};
        dipoles(0, 0)   = Real{1};
        dipoles(1, 1)   = Real{1};

        const libewald::CudaExecutor       executor(0);
        const libewald::PeriodicCell<Real> cell(lattice);
        using Interpolation = libewald::DynamicBSplineInterpolation<Real>;
        using FieldKernel   = libewald::FieldKernel<Real, libewald::CudaExecutor, Interpolation>;
        const std::vector<FieldKernel> kernels{FieldKernel(Kernel(Real{0.7}))};
        libewald::PreparedPlan         plan(
            cell,
            libewald::ParticleMeshParameters<Real>{{32, 32, 32}, Real{6}, Real{5}},
            kernels,
            libewald::CufftBackend<Real>{},
            Interpolation{4},
            executor);
        auto workspace = plan.make_workspace(executor);
        // Boundary information is host data supplied explicitly by the caller.
        // A finite exterior permittivity also exercises the uniform boundary field.
        Kernel::zero_mode_context_type context;
        context.volume                = cell.volume();
        context.external_permittivity = Real{1};
        for (std::size_t p = 0; p < dipoles.size(); ++p)
            for (std::size_t axis = 0; axis < 3; ++axis)
                context.total_dipole(axis) += dipoles(p, axis);
        libewald::CudaBuffer<Real> device_positions(6, executor), device_dipoles(6, executor),
            device_field(6, executor);
        device_positions.upload_async({positions.data(), 6}, executor);
        device_dipoles.upload_async({dipoles.data(), 6}, executor);
        const libewald::TensorFieldView<const Real, 3> positions_view(device_positions.data(), 2);
        const libewald::TensorFieldView<const Real, 3> dipoles_view(device_dipoles.data(), 2);
        const libewald::TensorFieldView<Real, 3>       field_view(device_field.data(), 2);

        libewald::VerletNeighborList<Real, libewald::CudaExecutor> neighbors;
        neighbors.rebuild(cell, positions_view, Real{5}, Real{0.5}, executor);

        // Reuse the plan and buffers for subsequent steps. This call only enqueues
        // device work. The download is also queued; synchronize before reading on the host.
        const libewald::EvaluationNeighbors evaluation_neighbors{neighbors.view()};
        const std::array outputs{libewald::FieldOutput<Real>{field_view, context}};
        plan.evaluate_into(libewald::FieldView<const Real>(positions_view),
                           libewald::FieldView<const Real>(dipoles_view),
                           outputs,
                           workspace,
                           evaluation_neighbors,
                           executor);
        device_field.download_async({field.data(), 6}, executor);
        executor.synchronize();
        for (std::size_t particle = 0; particle < field.size(); ++particle)
            std::cout << "PME dipole field " << particle << ": " << field(particle, 0) << ' '
                      << field(particle, 1) << ' ' << field(particle, 2) << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
#include <vector>
