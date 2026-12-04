#include <iostream>
#include <libewald/backends/cuda.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/real_space.hpp>

int main()
{
    try
    {
        using Real   = float;
        using Kernel = libewald::
            MultipoleKernel<1, 0, libewald::MultipoleKernelConvention::physical_field, Real>;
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
        libewald::RealSpacePlan            plan(cell, Kernel(Real{0.7}), Real{5}, executor);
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
        plan.evaluate_into(positions_view, dipoles_view, field_view, neighbors.view(), executor);
        device_field.download_async({field.data(), 6}, executor);
        executor.synchronize();
        for (std::size_t particle = 0; particle < field.size(); ++particle)
            std::cout << "Real-space dipole field " << particle << ": " << field(particle, 0) << ' '
                      << field(particle, 1) << ' ' << field(particle, 2) << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
