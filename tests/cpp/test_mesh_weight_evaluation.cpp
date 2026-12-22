#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

namespace
{
using namespace libewald;

template <class Kernel>
concept DeclaresMeshDecomposition = requires(const Kernel& kernel) {
    typename Kernel::mesh_decomposition_kernel;
    requires std::same_as<Kernel, typename Kernel::mesh_decomposition_kernel>;
    kernel.mesh_decomposition();
};

struct DerivedNonOpted : SymmetricMultipoleKernel<1, 1>
{
    using SymmetricMultipoleKernel<1, 1>::SymmetricMultipoleKernel;
};
struct DerivedOpted : DerivedNonOpted
{
    using DerivedNonOpted::DerivedNonOpted;
    using mesh_decomposition_kernel = DerivedOpted;
};
static_assert(!DeclaresMeshDecomposition<DerivedNonOpted>);
static_assert(!DeclaresMeshDecomposition<SpatialDerivativeBundle<DerivedNonOpted, 2>>);
static_assert(DeclaresMeshDecomposition<DerivedOpted>);
static_assert(DeclaresMeshDecomposition<SpatialDerivativeBundle<DerivedOpted, 2>>);
}  // namespace

#ifdef LIBEWALD_HAS_FFTW
#include <complex>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>

namespace
{
PeriodicCell<double> mesh_cell()
{
    Tensor<double, 3, 3> lattice{};
    lattice(0, 0) = 6.1;
    lattice(1, 1) = 6.4;
    lattice(2, 2) = 6.7;
    lattice(0, 1) = .43;
    lattice(1, 2) = -.31;
    return PeriodicCell<double>(lattice);
}

TensorField<double, 3> mesh_positions()
{
    TensorField<double, 3> positions(3);
    positions(0, 0) = .37;
    positions(0, 1) = .63;
    positions(0, 2) = .91;
    positions(1, 0) = 1.81;
    positions(1, 1) = 1.13;
    positions(1, 2) = 2.19;
    positions(2, 0) = 3.23;
    positions(2, 1) = 2.77;
    positions(2, 2) = 1.41;
    return positions;
}

template <class Kernel>
auto mesh_sources()
{
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[p].data()[c] = .025 * (static_cast<int>((p * 5 + c * 3) % 11) - 5);
    return sources;
}

template <class Kernel>
auto mesh_plan(const Kernel& kernel, GridShape grid, std::size_t order, FftTransform transform)
{
    return PreparedPlan(
        mesh_cell(),
        ParticleMeshParameters<double>{grid, {2, 2.8}, MeshDifferentiation::mesh_weights},
        std::vector<FieldKernel<double>>{kernel},
        FftwBackend<>(1, transform),
        DynamicBSplineInterpolation<>(order),
        OpenMPExecutor(1));
}

template <class Kernel, class Sources>
auto direct_reciprocal(const Kernel&                 kernel,
                       const TensorField<double, 3>& positions,
                       const Sources&                sources)
{
    const OpenMPExecutor executor(1);
    PreparedPlan         plan(mesh_cell(),
                              EwaldCutoffs<double>{2, 2.8},
                              std::vector<FieldKernel<double>>{kernel},
                              executor);
    auto                 work = plan.make_workspace(executor);
    libewald::detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       std::array{FieldOutput<double>{results.view()}},
                       work,
                       AllPairsNeighborList(positions.size()),
                       executor,
                       EwaldStage::reciprocal_space);
    return results;
}

template <class Left, class Right>
void require_field_close(const Left& left, const Right& right, double tolerance)
{
    REQUIRE(left.size() == right.size());
    for (std::size_t p = 0; p < left.size(); ++p)
        for (std::size_t c = 0; c < Left::tensor_size; ++c)
        {
            CAPTURE(p, c);
            REQUIRE(left[p].data()[c] == Catch::Approx(right[p].data()[c]).margin(tolerance));
        }
}

template <std::size_t Rank>
void check_mesh_energy_force(FftTransform transform)
{
    using Base   = SymmetricMultipoleKernel<Rank, Rank>;
    using Bundle = SpatialDerivativeBundle<Base, 1>;
    const Bundle         kernel(Base(.7));
    const auto           sources   = mesh_sources<Base>();
    auto                 positions = mesh_positions();
    auto                 plan      = mesh_plan(kernel, {20, 22, 24}, 7, transform);
    const OpenMPExecutor executor(1);
    auto                 work = plan.make_workspace(executor);
    libewald::detail::field_for_tensor_t<typename Bundle::result_type> values(positions.size());
    const auto                                                         evaluate = [&]
    {
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{FieldOutput<double>{values.view()}},
                           work,
                           AllPairsNeighborList(positions.size()),
                           executor,
                           EwaldStage::reciprocal_space);
    };
    constexpr auto weights = multipole::detail::packed_source_multiplicities<Rank, double>();
    // Supplied moments include any caller normalization (e.g. Q/2). Target
    // contraction has no (-1)^Rank; that physical source sign is in the map.
    const auto energy = [&]
    {
        double result = 0;
        for (std::size_t p = 0; p < positions.size(); ++p)
            for (std::size_t c = 0; c < Base::source_type::size; ++c)
                result += .5 * weights[c] * sources[p].data()[c] * values(p, c);
        return result;
    };
    evaluate();
    const auto reference = values;
    const auto spectrum  = plan.source_spectrum(work);
    REQUIRE(spectrum.components == 1);
    REQUIRE(spectrum.differentiation == MeshDifferentiation::mesh_weights);
    REQUIRE(spectrum.coefficients.size() == spectral_grid({20, 22, 24}, transform).point_count());
    constexpr double h = 2e-5;
    for (std::size_t p = 0; p < positions.size(); ++p)
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            CAPTURE(Rank, p, axis, transform);
            const SpatialDerivativeIndex derivative{axis == 0, axis == 1, axis == 2};
            double                       force = 0;
            for (std::size_t c = 0; c < Base::source_type::size; ++c)
            {
                const auto cartesian =
                    libewald::detail::spatial_derivative::ordered_component_index(
                        libewald::detail::spatial_derivative::component_index(Rank, c));
                force -= weights[c] * sources[p].data()[c] *
                         reference(p, Bundle::result_layout::component_for(cartesian, derivative));
            }
            const double original = positions(p, axis);
            positions(p, axis)    = original + h;
            evaluate();
            const double plus  = energy();
            positions(p, axis) = original - h;
            evaluate();
            const double minus = energy();
            positions(p, axis) = original;
            REQUIRE(force == Catch::Approx(-(plus - minus) / (2 * h)).margin(2e-9));
        }
    // Keep the finite-difference check on a modest mesh, where the derivative of
    // the discretized energy matters. Separately test continuum convergence.
    auto fine      = mesh_plan(kernel, {48, 46, 44}, 8, transform);
    auto fine_work = fine.make_workspace(executor);
    fine.evaluate_into(positions.view(),
                       sources.view(),
                       std::array{FieldOutput<double>{values.view()}},
                       fine_work,
                       AllPairsNeighborList(positions.size()),
                       executor,
                       EwaldStage::reciprocal_space);
    require_field_close(values, direct_reciprocal(kernel, positions, sources), 2e-6);
}

// Rectangular 2 -> (2,2) core with a Gaussian radial law, deliberately unrelated
// to multipoles. It supplies no pair, self, or boundary interface.
struct MatrixCore
{
    using coordinate_type = Tensor<double, 3>;
    using source_type     = Tensor<double, 2>;
    using result_type     = Tensor<double, 2, 2>;
    auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
    {
        const double radial = std::exp(-.8 * (k(0) * k(0) + k(1) * k(1) + k(2) * k(2)));
        DenseReciprocalOperator<result_type, Tensor<double, 2, 2, 2>> result{};
        for (std::size_t c = 0; c < 4; ++c)
        {
            result.real.data()[c * 2]     = radial * (c + 1.);
            result.real.data()[c * 2 + 1] = radial * (.3 - .2 * c);
        }
        return result;
    }
};
static_assert(!EwaldKernel<MatrixCore>);

template <std::size_t... Axis>
auto matrix_result(std::index_sequence<Axis...>) -> Tensor<double, 2, 2, (0 * Axis + 3)...>;

// A purely reciprocal test interaction; ordinary derivative results append
// Cartesian axes to the non-Cartesian (2,2) field shape.
template <std::size_t Order>
struct MatrixKernel
{
    using coordinate_type           = Tensor<double, 3>;
    using source_type               = Tensor<double, 2>;
    using result_type               = decltype(matrix_result(std::make_index_sequence<Order>{}));
    using zero_mode_context_type    = MultipoleZeroModeContext<>;
    using mesh_decomposition_kernel = MatrixKernel;
    template <std::size_t Extra>
    using spatial_derivative_kernel = MatrixKernel<Order + Extra>;
    template <std::size_t Extra>
    auto spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<Extra>{};
    }
    auto source_shape() const noexcept { return source_type::extents; }
    auto result_shape() const noexcept { return result_type::extents; }
    template <class Source>
    result_type evaluate_real_space(const coordinate_type&, const Source&) const
    {
        return {};
    }
    auto prepare_self() const noexcept { return ZeroOperator<result_type>{}; }
    bool zero_mode_is_uniform() const noexcept { return true; }
    void zero_mode(const zero_mode_context_type&,
                   const coordinate_type&,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, result_type{});
    }

    struct Prepared
    {
        coordinate_type k;
        template <class Source>
        auto apply(const Source& sr, const Source& si) const
        {
            using Complex = std::complex<double>;
            const Complex a{sr(0), si(0)}, b{sr(1), si(1)};
            const Complex first  = Complex{0., -k(1)} * a + .2 * b;
            const double  radial = std::exp(-.8 * (k(0) * k(0) + k(1) * k(1) + k(2) * k(2)));
            std::array<Complex, 4> core{};
            for (std::size_t c = 0; c < 4; ++c)
                core[c] = radial * ((c + 1.) * first + (.3 - .2 * c) * b);
            SplitComplexOperator<result_type> result{};
            constexpr auto count = libewald::detail::spatial_derivative::power_of_three<Order>();
            for (std::size_t c = 0; c < result_type::size; ++c)
            {
                const auto base = c / count;
                auto value = (base + 2.) * core[base] + .7 * k(0) * k(2) * core[(base + 1) % 4];
                auto index = c % count;
                for (std::size_t axis = 0; axis < Order; ++axis)
                {
                    value *= Complex{0., k(index % 3)};
                    index /= 3;
                }
                result.real.data()[c]      = value.real();
                result.imaginary.data()[c] = value.imag();
            }
            return result;
        }
    };
    auto prepare_reciprocal_space(const coordinate_type& k) const { return Prepared{k}; }
    auto mesh_decomposition() const
        requires(Order == 0)
    {
        DifferentialMap<double, 2, 2, 1, 3> source{};
        source.add(0, 0, {0, 1, 0}, -1.);
        source.add(1, 0, {0, 0, 0}, .2);
        source.add(1, 1, {0, 0, 0}, 1.);
        DifferentialMap<double, 4, 4, 2, 8> result{};
        for (std::size_t c = 0; c < 4; ++c)
        {
            result.add(c, c, {0, 0, 0}, c + 2.);
            result.add((c + 1) % 4, c, {1, 0, 1}, -.7);
        }
        return MeshDecomposition{source, MatrixCore{}, result};
    }
};

// Inheriting the marker is deliberately insufficient to use the parent's maps.
// The ordinary bundle must keep this actual base as its core instead.
struct MatrixWithoutMetadata : MatrixKernel<0>
{
};
static_assert(!DeclaresMeshDecomposition<MatrixWithoutMetadata>);
static_assert(DeclaresMeshDecomposition<SpatialDerivativeBundle<MatrixWithoutMetadata, 2>>);
}  // namespace

TEST_CASE("Differentiated mesh forces are gradients of dipole and quadrupole mesh energy",
          "[mesh_weights][fftw][multipole]")
{
    SECTION("Dipoles")
    for (const auto transform : {FftTransform::complex, FftTransform::real})
        check_mesh_energy_force<1>(transform);
    SECTION("Quadrupoles")
    for (const auto transform : {FftTransform::complex, FftTransform::real})
        check_mesh_energy_force<2>(transform);
}

TEST_CASE("Row-contracted differential meshes preserve wrapped multi-channel stencils",
          "[mesh_weights][fftw][custom_kernel]")
{
    // The grid is smaller than the stencil, so distinct stencil points can
    // alias the same physical cell. Slice ownership must not drop those adds.
    const auto                        cell = mesh_cell();
    const GridShape                   grid{2, 3, 5};
    const BSplineMeshInterpolation<5> interpolation;
    const auto                        positions = mesh_positions();
    TensorField<double, 2>            sources(positions.size());
    for (std::size_t p = 0; p < sources.size(); ++p)
    {
        sources(p, 0) = .3 + .1 * p;
        sources(p, 1) = -.2 + .05 * p;
    }
    DifferentialMap<double, 2, 2, 2, 4> source{};
    source.add(0, 0, {1, 1, 0}, .3);
    source.add(1, 1, {0, 0, 2}, -.7);
    source.add(1, 0, {}, 1.2);
    source.add(0, 1, {0, 1, 0}, .4);
    const auto          map    = prepare_fractional(source, cell, grid);
    const auto          points = grid.point_count();
    std::vector<double> expected(2 * points);
    for (std::size_t p = 0; p < positions.size(); ++p)
    {
        const auto stencil = derivative_stencil<2>(interpolation, cell, grid, positions[p]);
        map.for_each_weight(DifferentialSide::source,
                            stencil,
                            grid,
                            [&](std::size_t point, std::size_t in, std::size_t out, double weight)
                            { expected[out * points + point] += weight * sources(p, in); });
    }
    for (const auto transform : {FftTransform::complex, FftTransform::real})
        for (const std::size_t partitions : {1, 5})
        {
            CAPTURE(transform, partitions);
            std::vector<double> storage(4 * points);
            SpatialView<double> mesh(storage.data(), grid, 2, transform);
            libewald::mesh::DifferentialScatter<BSplineMeshInterpolation<5>,
                                                decltype(map),
                                                decltype(positions.view()),
                                                decltype(sources.view())>
                scatter{interpolation,
                        cell,
                        grid,
                        map.terms.data(),
                        map.term_count,
                        positions.view(),
                        sources.view(),
                        partitions};
            for (std::size_t i = 0; i < positions.size() * partitions; ++i)
                scatter(i, mesh, libewald::execution::AddMeshValue{});
            for (std::size_t i = 0; i < expected.size(); ++i)
                REQUIRE(mesh.real(i) == Catch::Approx(expected[i]).epsilon(1.e-12).margin(1.e-14));

            TensorField<double, 2> actual(positions.size()), reference(positions.size());
            for (std::size_t p = 0; p < positions.size(); ++p)
            {
                const auto stencil = derivative_stencil<2>(interpolation, cell, grid, positions[p]);
                map.for_each_weight(
                    DifferentialSide::target,
                    stencil,
                    grid,
                    [&](std::size_t point, std::size_t in, std::size_t out, double weight)
                    { reference(p, out) += weight * mesh.real(in * points + point); });
            }
            libewald::mesh::DifferentialGather<BSplineMeshInterpolation<5>,
                                               decltype(map),
                                               decltype(positions.view()),
                                               decltype(actual.view()),
                                               Tensor<double, 2>,
                                               false>
                gather{interpolation,
                       cell,
                       grid,
                       map.terms.data(),
                       map.term_count,
                       positions.view(),
                       actual.view(),
                       mesh,
                       1};
            for (std::size_t p = 0; p < positions.size(); ++p) gather(p);
            require_field_close(actual, reference, 1.e-12);
        }
}

TEST_CASE("Differentiated 55-component bundles use one Fourier channel at spline orders 7 and 8",
          "[mesh_weights][fftw][derivatives]")
{
    using Base   = SymmetricMultipoleKernel<4, 1>;
    using Bundle = SpatialDerivativeBundle<Base, 4>;
    static_assert(Bundle::result_type::size == 55);
    const Bundle         kernel(Base(.6));
    const auto           positions = mesh_positions();
    const auto           sources   = mesh_sources<Base>();
    const GridShape      grid{32, 30, 28};
    const OpenMPExecutor executor(1);
    for (const std::size_t order : {7, 8})
    {
        CAPTURE(order);
        auto complex = mesh_plan(kernel, grid, order, FftTransform::complex);
        auto real    = mesh_plan(kernel, grid, order, FftTransform::real);
        auto cw = complex.make_workspace(executor), rw = real.make_workspace(executor);
        TensorField<double, 55> expected(positions.size()), actual(positions.size());
        const auto              output = std::array{FieldOutput<double>{actual.view()}};
        complex.evaluate_into(positions.view(),
                              sources.view(),
                              std::array{FieldOutput<double>{expected.view()}},
                              cw,
                              AllPairsNeighborList(positions.size()),
                              executor,
                              EwaldStage::reciprocal_space);
        real.evaluate_into(positions.view(),
                           sources.view(),
                           output,
                           rw,
                           AllPairsNeighborList(positions.size()),
                           executor,
                           EwaldStage::reciprocal_space);
        require_field_close(actual, expected, 2e-9);
        const auto cs = complex.source_spectrum(cw), rs = real.source_spectrum(rw);
        REQUIRE(cs.components == 1);
        REQUIRE(rs.components == 1);
        REQUIRE(cs.coefficients.size() == grid.point_count());
        REQUIRE(rs.coefficients.size() == spectral_grid(grid, FftTransform::real).point_count());
        for (std::size_t i = 0; i < grid.point_count(); ++i)
        {
            REQUIRE(rs.real(i) == Catch::Approx(cs.real(i)).margin(1e-9));
            REQUIRE(rs.imaginary(i) == Catch::Approx(cs.imaginary(i)).margin(1e-9));
        }
        auto sum = real.make_factored_reciprocal_accumulator({}, executor);
        auto sw  = sum.make_workspace(executor);
        sum.clear(sw, executor);
        real.accumulate_reciprocal(positions.view(), sources.view(), rw, sw, executor, .7);
        real.accumulate_reciprocal(positions.view(), sources.view(), rw, sw, executor, .3);
        sum.evaluate_into(positions.view(), output, sw, executor);
        require_field_close(actual, expected, 2e-9);
    }
}

TEST_CASE("Differential bundles preserve generic matrix core channels and tensor axes",
          "[mesh_weights][fftw][custom_kernel]")
{
    using Bundle = SpatialDerivativeBundle<MatrixKernel<0>, 2>;
    static_assert(Bundle::result_type::extents == std::array<std::size_t, 3>{2, 2, 10});
    const Bundle kernel(MatrixKernel<0>{});
    const auto   decomposition = kernel.mesh_decomposition();
    STATIC_REQUIRE(decltype(decomposition.source)::output_components == 2);
    STATIC_REQUIRE(decltype(decomposition.result)::input_components == 4);
    STATIC_REQUIRE(decltype(decomposition.result)::output_components == 40);
    STATIC_REQUIRE(decltype(decomposition.result)::max_order == 4);
    const auto           positions = mesh_positions();
    const auto           sources   = mesh_sources<MatrixKernel<0>>();
    const auto           direct    = direct_reciprocal(kernel, positions, sources);
    const OpenMPExecutor executor(1);
    for (const auto transform : {FftTransform::complex, FftTransform::real})
    {
        CAPTURE(transform);
        auto                          plan = mesh_plan(kernel, {32, 30, 28}, 8, transform);
        auto                          work = plan.make_workspace(executor);
        TensorField<double, 2, 2, 10> values(positions.size());
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{FieldOutput<double>{values.view()}},
                           work,
                           AllPairsNeighborList(positions.size()),
                           executor,
                           EwaldStage::reciprocal_space);
        REQUIRE(plan.source_spectrum(work).components == 2);
        require_field_close(values, direct, 2e-6);
    }
}

TEST_CASE("Ordinary tensor bundles differentiate weights without base metadata",
          "[mesh_weights][fftw][custom_kernel]")
{
    using Bundle = SpatialDerivativeBundle<MatrixWithoutMetadata, 2>;
    const Bundle kernel(MatrixWithoutMetadata{});
    const auto   decomposition = kernel.mesh_decomposition();
    STATIC_REQUIRE(std::same_as<decltype(decomposition.core), MatrixWithoutMetadata>);
    STATIC_REQUIRE(decltype(decomposition.source)::max_order == 0);
    STATIC_REQUIRE(decltype(decomposition.result)::max_order == 2);
    REQUIRE(decomposition.source.term_count == 2);
    REQUIRE(decomposition.result.term_count == 40);
    const auto           positions = mesh_positions();
    const auto           sources   = mesh_sources<MatrixWithoutMetadata>();
    const auto           direct    = direct_reciprocal(kernel, positions, sources);
    const OpenMPExecutor executor(1);
    for (const auto transform : {FftTransform::complex, FftTransform::real})
    {
        CAPTURE(transform);
        auto                          plan = mesh_plan(kernel, {32, 30, 28}, 8, transform);
        auto                          work = plan.make_workspace(executor);
        TensorField<double, 2, 2, 10> values(positions.size());
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{FieldOutput<double>{values.view()}},
                           work,
                           AllPairsNeighborList(positions.size()),
                           executor,
                           EwaldStage::reciprocal_space);
        REQUIRE(plan.source_spectrum(work).components == 2);
        require_field_close(values, direct, 2e-6);
    }
}

TEST_CASE("Retained differentiated spectra reject incompatible one-channel source maps",
          "[mesh_weights][fftw][reciprocal_accumulator]")
{
    using Dipole = SymmetricMultipoleKernel<1, 1>;
    using Force  = SpatialDerivativeBundle<Dipole, 4>;
    const OpenMPExecutor executor(1);
    const auto           positions   = mesh_positions();
    const auto           dipoles     = mesh_sources<Dipole>();
    const auto           quadrupoles = mesh_sources<SymmetricMultipoleKernel<2, 1>>();
    const GridShape      grid{15, 17, 19};
    for (const auto transform : {FftTransform::complex, FftTransform::real})
    {
        CAPTURE(transform);
        auto force      = mesh_plan(Force(Dipole(.7)), grid, 8, transform);
        auto raw        = mesh_plan(Dipole(.7,
                                           {MultipoleKernelConvention::raw_derivative,
                                            MultipoleResultConvention::potential_derivative}),
                                    grid,
                                    8,
                                    transform);
        auto quadrupole = mesh_plan(SymmetricMultipoleKernel<2, 1>(.7), grid, 8, transform);
        auto fw         = force.make_workspace(executor);
        auto rw         = raw.make_workspace(executor);
        auto qw         = quadrupole.make_workspace(executor);
        force.assign_source_spectrum(positions.view(), dipoles.view(), fw, executor);
        raw.assign_source_spectrum(positions.view(), dipoles.view(), rw, executor);
        quadrupole.assign_source_spectrum(positions.view(), quadrupoles.view(), qw, executor);
        const auto matching = force.source_spectrum(fw);
        auto       sum      = force.make_reciprocal_accumulator();
        auto       sw       = sum.make_workspace(executor);
        sum.clear(sw, executor);
        REQUIRE_FALSE(matching.source_map_signature.empty());
        for (const auto incompatible : {raw.source_spectrum(rw), quadrupole.source_spectrum(qw)})
        {
            // Both maps collapse to one scalar channel: FFT shape cannot detect
            // either the changed physical sign or the changed source rank.
            REQUIRE(incompatible.components == 1);
            REQUIRE(incompatible.components == matching.components);
            REQUIRE(incompatible.coefficients.size() == matching.coefficients.size());
            REQUIRE_FALSE(std::ranges::equal(incompatible.source_map_signature,
                                             matching.source_map_signature));
            REQUIRE_THROWS_AS(
                force.accumulate_reciprocal_from_spectrum(incompatible, fw, sw, executor),
                std::invalid_argument);
        }
        auto untagged                 = matching;
        untagged.source_map_signature = {};
        REQUIRE_THROWS_AS(force.accumulate_reciprocal_from_spectrum(untagged, fw, sw, executor),
                          std::invalid_argument);
        // Rejection must occur before modifying the accumulator.
        TensorField<double, 55> values(positions.size());
        sum.evaluate_into(
            positions.view(), std::array{FieldOutput<double>{values.view()}}, sw, executor);
        for (std::size_t p = 0; p < values.size(); ++p)
            for (std::size_t c = 0; c < values.tensor_size; ++c) REQUIRE(values(p, c) == 0.);
    }
}

TEST_CASE("Differentiated SCF spectra feed force bundles before and after cell updates",
          "[mesh_weights][fftw][reciprocal_accumulator]")
{
    using Base  = SymmetricMultipoleKernel<1, 1>;
    using Scf   = SpatialDerivativeBundle<Base, 1>;
    using Force = SpatialDerivativeBundle<Base, 4>;
    const OpenMPExecutor       executor(1);
    const auto                 positions = mesh_positions();
    const auto                 sources   = mesh_sources<Base>();
    const GridShape            grid{15, 17, 19};
    const AllPairsNeighborList rows(positions.size());
    auto                       lattice = mesh_cell().lattice();
    lattice(0, 0) *= 1.07;
    lattice(0, 1) += .19;
    lattice(2, 1) -= .23;
    const PeriodicCell<double> changed(lattice);
    for (const auto transform : {FftTransform::complex, FftTransform::real})
    {
        CAPTURE(transform);
        auto                    producer = mesh_plan(Scf(Base(.7)), grid, 8, transform);
        auto                    consumer = mesh_plan(Force(Base(.7)), grid, 8, transform);
        auto                    pw       = producer.make_workspace(executor);
        auto                    cw       = consumer.make_workspace(executor);
        TensorField<double, 9>  scf(positions.size());
        TensorField<double, 55> expected(positions.size()), actual(positions.size());
        const auto              output = std::array{FieldOutput<double>{actual.view()}};
        for (const bool update : {false, true})
        {
            CAPTURE(update);
            if (update)
            {
                // Exercise both update overloads. Neither old spectra nor old
                // accumulator bindings may be reused after geometry changes.
                auto old_sum = consumer.make_reciprocal_accumulator();
                auto old_sw  = old_sum.make_workspace(executor);
                old_sum.clear(old_sw, executor);
                producer.update_cell(changed, pw, executor);
                REQUIRE_THROWS_AS(producer.source_spectrum(pw), std::invalid_argument);
                consumer.update_cell(changed, executor);
                REQUIRE_THROWS_AS(consumer.evaluate_into(positions.view(),
                                                         sources.view(),
                                                         output,
                                                         cw,
                                                         rows,
                                                         executor,
                                                         EwaldStage::reciprocal_space),
                                  std::invalid_argument);
                cw = consumer.make_workspace(executor);
                REQUIRE_THROWS_AS(consumer.accumulate_reciprocal(
                                      positions.view(), sources.view(), cw, old_sw, executor),
                                  std::invalid_argument);
            }
            producer.evaluate_into(positions.view(),
                                   sources.view(),
                                   std::array{FieldOutput<double>{scf.view()}},
                                   pw,
                                   rows,
                                   executor,
                                   EwaldStage::reciprocal_space);
            consumer.evaluate_into(positions.view(),
                                   sources.view(),
                                   std::array{FieldOutput<double>{expected.view()}},
                                   cw,
                                   rows,
                                   executor,
                                   EwaldStage::reciprocal_space);
            const auto retained = producer.source_spectrum(pw);
            REQUIRE(retained.differentiation == MeshDifferentiation::mesh_weights);
            REQUIRE(retained.components == 1);
            REQUIRE_FALSE(retained.source_map_signature.empty());
            REQUIRE(std::ranges::equal(retained.source_map_signature,
                                       consumer.source_spectrum(cw).source_map_signature));
            const std::vector<double> saved(
                retained.coefficients.data(),
                retained.coefficients.data() + 2 * retained.coefficients.size());
            auto sum = consumer.make_factored_reciprocal_accumulator({}, executor);
            auto sw  = sum.make_workspace(executor);
            sum.clear(sw, executor);
            consumer.accumulate_reciprocal_from_spectrum(retained, cw, sw, executor, .7);
            consumer.accumulate_reciprocal_from_spectrum(retained, cw, sw, executor, .3);
            sum.evaluate_into(positions.view(), output, sw, executor);
            require_field_close(actual, expected, 2e-10);
            REQUIRE(std::equal(saved.begin(), saved.end(), retained.coefficients.data()));
            REQUIRE(std::equal(
                saved.begin(), saved.end(), consumer.source_spectrum(cw).coefficients.data()));
            if (update)
            {
                // An independently prepared plan detects stale reciprocal core
                // data or Cartesian-to-fractional derivative transforms.
                auto fresh = PreparedPlan(changed,
                                          ParticleMeshParameters<double>{
                                              grid, {2, 2.8}, MeshDifferentiation::mesh_weights},
                                          std::vector<FieldKernel<double>>{Force(Base(.7))},
                                          FftwBackend<>(1, transform),
                                          DynamicBSplineInterpolation<>(8),
                                          executor);
                auto fresh_work = fresh.make_workspace(executor);
                fresh.evaluate_into(positions.view(),
                                    sources.view(),
                                    output,
                                    fresh_work,
                                    rows,
                                    executor,
                                    EwaldStage::reciprocal_space);
                require_field_close(actual, expected, 2e-10);
            }
        }
    }
}
#endif
