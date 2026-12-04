#include <iostream>
#include <libewald/cuda/real_space.hpp>
#include <libewald/kernels/multipole.hpp>

int main()
{
    try
    {
        using Real   = float;
        using Kernel = libewald::
            MultipoleKernel<1, 0, libewald::MultipoleKernelConvention::physical_field, Real>;
        libewald::Tensor<Real, 3, 3> lattice;
        for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = Real{4};
        libewald::TensorField<Real, 3> positions(2), dipoles(2), field(2);
        positions(1, 0) = Real{1};
        dipoles(0, 0)   = Real{1};
        dipoles(1, 1)   = Real{1};

        const libewald::CudaExecutor       executor;
        const libewald::PeriodicCell<Real> cell(lattice);
        libewald::CudaRealSpacePlan        plan(cell, Kernel(Real{0.7}), Real{5}, executor);
        libewald::CudaBuffer<Real>         device_positions(6), device_dipoles(6), device_field(6);
        device_positions.upload({positions.data(), 6}, executor);
        device_dipoles.upload({dipoles.data(), 6}, executor);
        const libewald::TensorFieldView<const Real, 3> positions_view(device_positions.data(), 2);
        const libewald::TensorFieldView<const Real, 3> dipoles_view(device_dipoles.data(), 2);
        const libewald::TensorFieldView<Real, 3>       field_view(device_field.data(), 2);

        // Reuse the plan and buffers for subsequent steps. This call only enqueues
        // device work; download orders the transfer after it and waits for completion.
        plan.evaluate_into(positions_view, dipoles_view, field_view);
        device_field.download({field.data(), 6}, executor);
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
