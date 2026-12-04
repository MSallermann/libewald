#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <iostream>
#include <libewald/backends/cuda.hpp>
#include <libewald/direct.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/real_space.hpp>
#include <libewald/reciprocal_space.hpp>
#include <libewald/strain.hpp>
#include <thread>
#include <vector>

#include "../common/real_space_reference.hpp"
#include "../common/reciprocal_reference.hpp"

namespace
{
struct DefaultInitializedValue
{
    int number = 7;
};

// An internal two-component Yukawa interaction, deliberately unrelated to
// Cartesian multipoles. A packed radial operator exercises custom contraction.
template <class Real>
struct CoupledYukawa
{
    using coordinate_type = libewald::Tensor<Real, 3>;
    using source_type     = libewald::Tensor<Real, 2>;
    using result_type     = source_type;
    struct Operator
    {
        Real radial;
    };
    using real_space_operator_type       = Operator;
    using reciprocal_space_operator_type = libewald::SplitComplexOperator<Operator>;
    using self_operator_type             = Operator;
    struct zero_mode_context_type
    {
        source_type total;
        Real        volume;
    };
    libewald::YukawaChargeKernel<Real> radial{Real{0.7}, Real{0.4}};

    LIBEWALD_HOST_DEVICE Operator real_space(const coordinate_type& r) const noexcept
    {
        return {radial.real_space(r)()};
    }
    LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space(const coordinate_type& k) const noexcept
    {
        const Real value = radial.reciprocal_space(k)();
        return {Operator{value}, Operator{Real{0.3} * k(0) * value}};
    }
    Operator    self() const noexcept { return {radial.self()()}; }
    result_type zero_mode(const zero_mode_context_type& c) const noexcept
    {
        return contract(Operator{radial.zero_mode({Real{1}, c.volume})()}, c.total);
    }

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type contract(Operator op, const Source& source) const noexcept
    {
        result_type result;
        result(0) = op.radial * (Real{2} * source(0) + Real{0.4} * source(1));
        result(1) = op.radial * (Real{0.4} * source(0) + source(1));
        return result;
    }
};

// SoA storage with a reversed particle axis. Device and host views share the
// exact layout; CPU reference inputs remain independent contiguous fields.
template <class Tensor>
auto strided_view(typename Tensor::value_type* data, std::size_t count)
{
    using View = libewald::detail::field_view_for_tensor_t<Tensor>;
    std::array<std::ptrdiff_t, Tensor::rank + 1> strides{};
    strides[0]                = -1;
    const auto tensor_strides = Tensor::strides();
    for (std::size_t axis = 0; axis != Tensor::rank; ++axis)
        strides[axis + 1] = static_cast<std::ptrdiff_t>(count) * tensor_strides[axis];
    return View(count == 0 ? data : data + count - 1, count, strides);
}

// Zero-mode context is supplied on the host even when particle fields live on
// the device. Exercise finite Yukawa modes and both vacuum/conducting boundaries.
template <class Kernel, class Positions, class Sources, class Cell>
auto boundary_context(const Positions& positions,
                      const Sources&   sources,
                      const Cell&      cell,
                      bool             conducting)
{
    using Real = libewald::detail::kernel_scalar_t<Kernel>;
    typename Kernel::zero_mode_context_type context{};
    if constexpr (requires { context.volume; }) context.volume = cell.volume();
    if constexpr (requires { context.external_permittivity; })
        context.external_permittivity =
            conducting ? std::numeric_limits<Real>::infinity() : Real{1};
    for (std::size_t p = 0; p < sources.size(); ++p)
    {
        if constexpr (requires { context.total_charge; }) context.total_charge += sources(p);
        if constexpr (requires { context.total; })
            for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
                context.total.data()[c] += sources[p].data()[c];
        if constexpr (requires { context.total_dipole; })
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                if constexpr (Kernel::source_type::rank == 0)
                    context.total_dipole(axis) += sources(p) * positions(p, axis);
                else if constexpr (Kernel::source_type::rank == 1)
                    context.total_dipole(axis) += sources(p, axis);
            }
    }
    return context;
}

template <class Kernel>
void compare_real_space(Kernel kernel)
{
    using Real       = libewald::detail::kernel_scalar_t<Kernel>;
    using Coordinate = typename Kernel::coordinate_type;
    using Source     = typename Kernel::source_type;
    using Result     = typename Kernel::result_type;
    libewald::Tensor<Real, 3, 3> lattice;
    lattice(0, 0)       = Real{2.8};
    lattice(0, 1)       = Real{0.4};
    lattice(0, 2)       = Real{-0.2};
    lattice(1, 1)       = Real{3.1};
    lattice(1, 2)       = Real{0.3};
    lattice(2, 2)       = Real{3.4};
    const Real   cutoff = Real{3.8};  // Includes noncentral images even for a single particle.
    cudaStream_t stream = nullptr;
    libewald::detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Stream destruction must also run when an assertion throws.
    struct StreamOwner
    {
        cudaStream_t value;
        ~StreamOwner() { cudaStreamDestroy(value); }
    } owner{stream};
    libewald::CudaExecutor             executor(0, stream);
    const libewald::PeriodicCell<Real> initial_cell(lattice);
    // Preparation and evaluation may use distinct streams: every operation
    // receives its execution context explicitly, and preparation has completed.
    libewald::RealSpacePlan       plan(initial_cell, kernel, cutoff, libewald::CudaExecutor{0});
    libewald::ReciprocalSpacePlan reciprocal_plan(
        initial_cell, kernel, Real{6.3}, libewald::CudaExecutor{0});
    libewald::EwaldWorkspace<Kernel, libewald::CudaExecutor> reciprocal_workspace(
        reciprocal_plan.mode_count(), executor);

    libewald::EwaldPlan full_plan(initial_cell,
                                  kernel,
                                  libewald::EwaldCutoffs<Real>{cutoff, Real{6.3}},
                                  libewald::CudaExecutor{0});
    libewald::EwaldWorkspace<Kernel, libewald::CudaExecutor> full_workspace(
        full_plan.reciprocal_vectors().size(), executor);

    for (const std::size_t count :
         {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{37}})
    {
        CAPTURE(count);
        libewald::TensorField<Real, 3>               positions(count);
        libewald::detail::field_for_tensor_t<Source> sources(count);
        libewald::CudaHostBuffer<Real>               packed_positions(count * 3);
        libewald::CudaHostBuffer<Real>               packed_sources(count * Source::size);
        // Two guard elements ensure the strided output does not overwrite padding.
        libewald::CudaHostBuffer<Real> packed_results(count * Result::size + 2);
        std::fill_n(packed_results.data(), packed_results.size(), Real{-99});
        libewald::CudaBuffer<Real> device_positions(packed_positions.size(), executor);
        libewald::CudaBuffer<Real> device_sources(packed_sources.size(), executor);
        libewald::CudaBuffer<Real> device_results(packed_results.size(), executor);
        auto                       hp = strided_view<Coordinate>(packed_positions.data(), count);
        auto                       hs = strided_view<Source>(packed_sources.data(), count);
        auto                       dp = strided_view<Coordinate>(device_positions.data(), count);
        auto                       ds = strided_view<Source>(device_sources.data(), count);
        auto                       dr = strided_view<Result>(device_results.data() + 1, count);

        for (int step = 0; step < 2; ++step)
        {
            CAPTURE(step);
            auto changed = lattice;
            changed(0, 0) += static_cast<Real>(step) * Real{0.2};
            libewald::PeriodicCell cell(changed);
            plan.update_cell(cell, executor);
            reciprocal_plan.update_cell(cell, executor);
            reciprocal_workspace.prepare(reciprocal_plan.mode_count(), executor);
            full_plan.update_cell(cell, executor);
            full_workspace.prepare(full_plan.reciprocal_vectors().size(), executor);
            for (std::size_t particle = 0; particle < count; ++particle)
            {
                Coordinate fractional;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    fractional(axis) =
                        static_cast<Real>((particle * (axis + 2) + axis) % 11) / Real{11} +
                        static_cast<Real>(axis) - Real{1};
                const auto position = cell.fractional_to_cartesian(fractional);
                for (std::size_t axis = 0; axis < 3; ++axis)
                    hp(particle, axis) = positions(particle, axis) = position(axis);
                const auto offsets =
                    libewald::detail::logical_offsets<0, Source::rank>(hs[particle]);
                for (std::size_t component = 0; component < Source::size; ++component)
                    hs[particle].data()[offsets[component]] = sources[particle].data()[component] =
                        Real{0.2} * static_cast<Real>(particle + component + 1 + step);
            }
            device_positions.upload_async({packed_positions.data(), packed_positions.size()},
                                          executor);
            device_sources.upload_async({packed_sources.data(), packed_sources.size()}, executor);
            device_results.upload_async({packed_results.data(), packed_results.size()}, executor);
            const auto output = strided_view<Result>(packed_results.data() + 1, count);
            const auto reciprocal_reference =
                test_support::reciprocal_reference(cell, kernel, positions, sources, Real{6.3});
            // Preserve the real-space fixture; the larger case exercises the
            // reciprocal reduction across more source terms than a warp has lanes.
            if (count <= 7)
            {
                const auto reference =
                    test_support::real_space_reference(cell,
                                                       kernel,
                                                       positions,
                                                       sources,
                                                       cutoff,
                                                       libewald::AllPairsNeighborList(count));
                libewald::VerletNeighborList<Real, libewald::CudaExecutor> neighbors;
                neighbors.rebuild(cell, dp, cutoff, Real{0.4}, executor);
                REQUIRE_FALSE(neighbors.needs_rebuild(cell, dp, cutoff, executor));
                // Repeated evaluation must overwrite, not accumulate, and retain the same buffers.
                const auto* address = device_results.data();
                plan.evaluate_into(dp, ds, dr, libewald::AllPairsNeighborList(count), executor);
                plan.evaluate_into(dp, ds, dr, neighbors.view(), executor);
                device_results.download_async({packed_results.data(), packed_results.size()},
                                              executor);
                executor.synchronize();
                CHECK(device_results.data() == address);
                CHECK(packed_results.data()[0] == Real{-99});
                CHECK(packed_results.data()[packed_results.size() - 1] == Real{-99});
                for (std::size_t particle = 0; particle < count; ++particle)
                {
                    const auto offsets =
                        libewald::detail::logical_offsets<0, Result::rank>(output[particle]);
                    for (std::size_t component = 0; component < Result::size; ++component)
                    {
                        const double tolerance = std::same_as<Real, float> ? 4.e-5 : 3.e-12;
                        CHECK(output[particle].data()[offsets[component]] ==
                              Catch::Approx(reference[particle].data()[component])
                                  .epsilon(tolerance)
                                  .margin(tolerance));
                    }
                }

                auto       context = boundary_context<Kernel>(positions, sources, cell, step != 0);
                const auto zero    = kernel.zero_mode(context);
                const auto self_operator  = kernel.self();
                const double tolerance    = std::same_as<Real, float> ? 1.e-4 : 8.e-12;
                auto         check_output = [&](const auto& expected)
                {
                    device_results.download_async({packed_results.data(), packed_results.size()},
                                                  executor);
                    executor.synchronize();
                    CHECK(packed_results.data()[0] == Real{-99});
                    CHECK(packed_results.data()[packed_results.size() - 1] == Real{-99});
                    for (std::size_t p = 0; p < count; ++p)
                    {
                        const auto offsets =
                            libewald::detail::logical_offsets<0, Result::rank>(output[p]);
                        const auto value = expected(p);
                        for (std::size_t c = 0; c < Result::size; ++c)
                            CHECK(output[p].data()[offsets[c]] == Catch::Approx(value.data()[c])
                                                                      .epsilon(tolerance)
                                                                      .margin(tolerance));
                    }
                };
                libewald::self_correction_into(kernel, ds, dr, executor);
                check_output(
                    [&](std::size_t p)
                    {
                        auto value = libewald::detail::contract_with_kernel(
                            kernel, self_operator, sources[p]);
                        for (std::size_t c = 0; c < Result::size; ++c) value.data()[c] *= Real{-1};
                        return value;
                    });
                libewald::zero_mode_into(kernel, context, dr, executor);
                check_output([&](std::size_t) { return zero; });

                const libewald::OpenMPExecutor cpu(2);
                const libewald::EwaldPlan      cpu_plan(
                    cell, kernel, libewald::EwaldCutoffs<Real>{cutoff, Real{6.3}}, cpu);
                libewald::EwaldWorkspace<Kernel> cpu_workspace(cpu_plan.reciprocal_vectors().size(),
                                                               cpu);
                libewald::detail::field_for_tensor_t<Result> cpu_results(count);
                libewald::evaluate_into(cpu_plan,
                                        positions,
                                        sources,
                                        cpu_results.view(),
                                        context,
                                        cpu_workspace,
                                        libewald::AllPairsNeighborList(count),
                                        cpu);
                const auto* mode_address = full_workspace.modes();
                libewald::evaluate_into(full_plan,
                                        dp,
                                        ds,
                                        dr,
                                        context,
                                        full_workspace,
                                        libewald::AllPairsNeighborList(count),
                                        executor);
                check_output([&](std::size_t p) { return cpu_results[p]; });
                // Repeat through a device CSR list into the same storage. Compare
                // against independently evaluated contributions, not just another plan.
                libewald::evaluate_into(
                    full_plan, dp, ds, dr, context, full_workspace, neighbors.view(), executor);
                context = {};  // The queued correction owns the already evaluated uniform value.
                check_output(
                    [&](std::size_t p)
                    {
                        const auto self = libewald::detail::contract_with_kernel(
                            kernel, self_operator, sources[p]);
                        Result value;
                        for (std::size_t c = 0; c < Result::size; ++c)
                            value.data()[c] = reference[p].data()[c] +
                                              reciprocal_reference[p].data()[c] - self.data()[c] +
                                              zero.data()[c];
                        return value;
                    });
                CHECK(full_workspace.modes() == mode_address);
            }
            const auto* scratch_address = reciprocal_workspace.modes();
            reciprocal_plan.evaluate_into(dp, ds, dr, reciprocal_workspace, executor);
            // Repeat into the same output to verify overwrite semantics and reuse.
            reciprocal_plan.evaluate_into(dp, ds, dr, reciprocal_workspace, executor);
            device_results.download_async({packed_results.data(), packed_results.size()}, executor);
            executor.synchronize();
            CHECK(reciprocal_workspace.modes() == scratch_address);
            CHECK(packed_results.data()[0] == Real{-99});
            CHECK(packed_results.data()[packed_results.size() - 1] == Real{-99});
            for (std::size_t particle = 0; particle < count; ++particle)
            {
                const auto offsets =
                    libewald::detail::logical_offsets<0, Result::rank>(output[particle]);
                for (std::size_t c = 0; c < Result::size; ++c)
                    CHECK(output[particle].data()[offsets[c]] ==
                          Catch::Approx(reciprocal_reference[particle].data()[c])
                              .epsilon(std::same_as<Real, float> ? 8.e-5 : 4.e-12)
                              .margin(std::same_as<Real, float> ? 8.e-5 : 4.e-12));
            }
        }
        if (count != 0)
        {
            auto smaller = dr;
            using View   = decltype(dr);
            smaller      = View(dr.data(), count - 1, dr.strides());
            CHECK_THROWS_AS(plan.evaluate_into(
                                dp, ds, smaller, libewald::AllPairsNeighborList(count), executor),
                            std::invalid_argument);
        }
    }
}

template <class Real>
void compare_kernels()
{
    compare_real_space(libewald::CoulombPotentialKernel<Real>(Real{0.7}));
    compare_real_space(libewald::YukawaChargeKernel<Real>(Real{0.7}, Real{0.4}));
    compare_real_space(CoupledYukawa<Real>{});
    constexpr auto convention = libewald::MultipoleKernelConvention::physical_field;
    compare_real_space(libewald::MultipoleKernel<0, 0, convention, Real>(Real{0.7}));
    compare_real_space(libewald::MultipoleKernel<1, 0, convention, Real>(Real{0.7}));
    compare_real_space(libewald::MultipoleKernel<1, 1, convention, Real>(Real{0.7}));
    compare_real_space(libewald::MultipoleKernel<2, 0, convention, Real>(Real{0.7}));
    compare_real_space(libewald::StrainDerivativeKernel{
        libewald::MultipoleKernel<1, 0, convention, Real>(Real{0.7})});
}
}  // namespace

TEST_CASE("Complete CUDA Ewald and individual contributions match CPU in single precision",
          "[cuda]")
{
    compare_kernels<float>();
}
TEST_CASE("Complete CUDA Ewald and individual contributions match CPU in double precision",
          "[cuda]")
{
    compare_kernels<double>();
}

TEST_CASE("CUDA execution and device storage are reusable", "[cuda]")
{
    libewald::CudaExecutor    executor(0);
    libewald::CudaBuffer<int> storage(1000, executor);
    auto*                     pointer = storage.data();
    executor.for_each(storage.size(), [pointer] __device__(std::size_t i) { pointer[i] = int(i); });
    libewald::CudaHostBuffer<int> result(storage.size());
    storage.download_async({result.data(), result.size()}, executor);
    executor.synchronize();
    for (std::size_t i = 0; i < result.size(); ++i) CHECK(result.data()[i] == int(i));
    auto moved = std::move(storage);
    CHECK(storage.size() == 0);
    CHECK(storage.data() == nullptr);
    CHECK(moved.data() == pointer);
    CHECK_THROWS_AS(moved.upload_async(std::span<const int>{}, executor), std::invalid_argument);
    CHECK_THROWS_AS(libewald::CudaBuffer<double>(std::numeric_limits<std::size_t>::max(), executor),
                    std::length_error);
}

TEST_CASE("CUDA transfers enqueue without waiting and preserve value initialization", "[cuda]")
{
    // Both host and device buffers must use T{}, including nonzero default members.
    using Value         = DefaultInitializedValue;
    cudaStream_t stream = nullptr;
    libewald::detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct StreamOwner
    {
        cudaStream_t value;
        ~StreamOwner() { cudaStreamDestroy(value); }
    } owner{stream};
    const libewald::CudaExecutor    executor(0, stream);
    libewald::CudaBuffer<Value>     device(8, executor);
    libewald::CudaHostBuffer<Value> input(8), output(8);
    device.download_async({output.data(), output.size()}, executor);
    executor.synchronize();
    for (std::size_t i = 0; i < output.size(); ++i)
    {
        CHECK(output.data()[i].number == 7);
        CHECK(input.data()[i].number == 7);
        input.data()[i].number = static_cast<int>(i + 20);
    }
    std::vector<Value> pageable(8);
    CHECK_THROWS_AS(device.upload_async(pageable, executor), std::invalid_argument);
    CHECK_THROWS_AS(device.download_async(pageable, executor), std::invalid_argument);

    struct Gate
    {
        std::atomic<bool> release{false};
        bool              timed_out = false;
    } gate;
    // Hold the stream behind a host callback. A hidden synchronization inside a
    // transfer would wait for the timeout; the async API lets us release it here.
    libewald::detail::check_cuda(cudaLaunchHostFunc(
        stream,
        [](void* data)
        {
            auto&      gate     = *static_cast<Gate*>(data);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!gate.release.load())
            {
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    gate.timed_out = true;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        },
        &gate));
    try
    {
        device.upload_async({input.data(), input.size()}, executor);
        device.download_async({output.data(), output.size()}, executor);
    }
    catch (...)
    {
        gate.release = true;
        executor.synchronize();
        throw;
    }
    gate.release = true;
    executor.synchronize();
    CHECK_FALSE(gate.timed_out);
    for (std::size_t i = 0; i < output.size(); ++i)
        CHECK(output.data()[i].number == static_cast<int>(i + 20));
}

TEST_CASE("CUDA operations select their device and restore the caller's device", "[cuda]")
{
    int count = 0;
    libewald::detail::check_cuda(cudaGetDeviceCount(&count));
    const int                               ambient = count > 1 ? 1 : 0;
    const libewald::detail::CudaDeviceScope ambient_scope(ambient);
    const auto                              check_current = [ambient]
    {
        int current = -1;
        libewald::detail::check_cuda(cudaGetDevice(&current));
        CHECK(current == ambient);
    };
    const libewald::CudaExecutor executor(0);
    check_current();
    libewald::CudaHostBuffer<int> host(1);
    {
        libewald::CudaBuffer<int> device(1, executor);
        check_current();
        CHECK(device.device() == 0);
        auto* pointer = device.data();
        executor.for_each(1, [pointer] __device__(std::size_t) { *pointer = 42; });
        check_current();
        device.download_async({host.data(), host.size()}, executor);
        check_current();
        executor.synchronize();
        check_current();
        CHECK(host.data()[0] == 42);
        if (count > 1)
        {
            const libewald::CudaExecutor other(1);
            CHECK_THROWS_AS(device.download_async({host.data(), host.size()}, other),
                            std::invalid_argument);
        }
    }
    check_current();  // Destruction must select the allocation device as well.
}

int main(int argc, char** argv)
{
    int        count  = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0))
    {
        std::cout << "CUDA tests skipped: no usable NVIDIA device/driver ("
                  << cudaGetErrorString(status) << ").\n";
        return 77;
    }
    if (status != cudaSuccess)
    {
        std::cerr << "CUDA initialization failed: " << cudaGetErrorString(status) << '\n';
        return 1;
    }
    return Catch::Session().run(argc, argv);
}

#include "../common/neighbor_workflow.hpp"

TEST_CASE("Prepared CUDA workflow accepts Verlet and caller-owned neighbor lists",
          "[cuda][neighbor_list]")
{
    cudaStream_t stream = nullptr;
    libewald::detail::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct StreamOwner
    {
        cudaStream_t stream;
        ~StreamOwner() { cudaStreamDestroy(stream); }
    } owner{stream};
    neighbor_tests::check_workflow<float>(libewald::CudaExecutor{0, stream});
    neighbor_tests::check_workflow<double>(libewald::CudaExecutor{0, stream});
}

#include "../common/reduction_workflow.hpp"

TEST_CASE("CUDA reductions handle empty sums and uneven warp workloads", "[cuda][reciprocal]")
{
    reduction_tests::check(libewald::CudaExecutor{0});
}

namespace
{
struct GridInspectionTask
{
    using value_type = libewald::Tensor<double>;
    std::size_t*    output;
    std::size_t     rows;
    __device__ void accumulate(std::size_t, std::size_t, value_type&) const {}
    __device__ void store(std::size_t row, const value_type&) const
    {
        if (row == 0) output[0] = gridDim.x;
        if (row == rows - 1) output[1] = row + 1;
    }
};
}  // namespace

TEST_CASE("CUDA launches use the device grid limit instead of the former fixed cap", "[cuda]")
{
    const libewald::CudaExecutor          executor(0);
    libewald::CudaBuffer<std::size_t>     device(4, executor);
    libewald::CudaHostBuffer<std::size_t> host(4);
    auto*                                 output       = device.data();
    int                                   device_limit = 0;
    libewald::detail::check_cuda(
        cudaDeviceGetAttribute(&device_limit, cudaDevAttrMaxGridDimX, executor.device()));

    // Ask for one block beyond the former 65,535-block cap. Inspect the actual
    // launch and its final output, without allocating an array for every item.
    constexpr std::size_t requested_blocks = 65536;
    constexpr std::size_t rows             = requested_blocks * 4;
    constexpr std::size_t count            = requested_blocks * 128;
    executor.reduce_sum(rows, 0, GridInspectionTask{output, rows});
    executor.for_each(count,
                      [output] __device__(std::size_t index)
                      {
                          if (index == 0) output[2] = gridDim.x;
                          if (index == count - 1) output[3] = index + 1;
                      });
    device.download_async({host.data(), host.size()}, executor);
    executor.synchronize();
    const auto expected_blocks = std::min(requested_blocks, static_cast<std::size_t>(device_limit));
    CHECK(host.data()[0] == expected_blocks);
    CHECK(host.data()[1] == rows);
    CHECK(host.data()[2] == expected_blocks);
    CHECK(host.data()[3] == count);
}
