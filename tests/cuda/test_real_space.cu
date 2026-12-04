#include <catch2/catch_approx.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <iostream>
#include <libewald/cuda/real_space.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/strain.hpp>
#include <vector>

namespace
{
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
    using reciprocal_space_operator_type = Operator;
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
    Operator reciprocal_space(const coordinate_type& k) const noexcept
    {
        return {radial.reciprocal_space(k)()};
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
    libewald::CudaExecutor             executor(stream);
    const libewald::PeriodicCell<Real> initial_cell(lattice);
    libewald::CudaRealSpacePlan        plan(initial_cell, kernel, cutoff, executor);

    for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{7}})
    {
        CAPTURE(count);
        libewald::TensorField<Real, 3>               positions(count);
        libewald::detail::field_for_tensor_t<Source> sources(count);
        std::vector<Real>                            packed_positions(count * 3);
        std::vector<Real>                            packed_sources(count * Source::size);
        // Two guard elements ensure the strided output does not overwrite padding.
        std::vector<Real>          packed_results(count * Result::size + 2, Real{-99});
        libewald::CudaBuffer<Real> device_positions(packed_positions.size());
        libewald::CudaBuffer<Real> device_sources(packed_sources.size());
        libewald::CudaBuffer<Real> device_results(packed_results.size());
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
            plan.update_cell(cell);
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
            device_positions.upload(packed_positions, executor);
            device_sources.upload(packed_sources, executor);
            device_results.upload(packed_results, executor);
            const auto reference = libewald::real_space_sum(
                cell, kernel, positions, sources, cutoff, libewald::AllPairsNeighborList(count));
            // Repeated evaluation must overwrite, not accumulate, and retain the same buffers.
            const auto* address = device_results.data();
            plan.evaluate_into(dp, ds, dr);
            plan.evaluate_into(dp, ds, dr);
            device_results.download(packed_results, executor);
            CHECK(device_results.data() == address);
            CHECK(packed_results.front() == Real{-99});
            CHECK(packed_results.back() == Real{-99});
            const auto output = strided_view<Result>(packed_results.data() + 1, count);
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
        }
        if (count != 0)
        {
            auto smaller = dr;
            using View   = decltype(dr);
            smaller      = View(dr.data(), count - 1, dr.strides());
            CHECK_THROWS_AS(plan.evaluate_into(dp, ds, smaller), std::invalid_argument);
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

TEST_CASE("CUDA real-space results match CPU in single precision", "[cuda]")
{
    compare_kernels<float>();
}
TEST_CASE("CUDA real-space results match CPU in double precision", "[cuda]")
{
    compare_kernels<double>();
}

TEST_CASE("CUDA execution and device storage are reusable", "[cuda]")
{
    libewald::CudaExecutor    executor;
    libewald::CudaBuffer<int> storage(1000);
    auto*                     pointer = storage.data();
    executor.for_each(storage.size(), [pointer] __device__(std::size_t i) { pointer[i] = int(i); });
    std::vector<int> result(storage.size());
    storage.download(result, executor);
    for (std::size_t i = 0; i < result.size(); ++i) CHECK(result[i] == int(i));
    auto moved = std::move(storage);
    CHECK(storage.size() == 0);
    CHECK(storage.data() == nullptr);
    CHECK(moved.data() == pointer);
    CHECK_THROWS_AS(moved.upload(std::span<const int>{}, executor), std::invalid_argument);
    CHECK_THROWS_AS(libewald::CudaBuffer<double>(std::numeric_limits<std::size_t>::max()),
                    std::length_error);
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
