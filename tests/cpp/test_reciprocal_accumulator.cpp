#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/reciprocal_strain.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
using namespace libewald;
namespace
{
struct AccumulatorCountingBackend
{
    using buffer_type = FftwBackend<>::buffer_type;
    struct plan_type
    {
        FftwBackend<>::plan_type plan;
        int*                     calls;
        auto                     shape() const { return plan.shape(); }
        auto                     batch_size() const { return plan.batch_size(); }
        auto required_buffer_size() const { return plan.required_buffer_size(); }
        auto workspace_size() const { return plan.workspace_size(); }
        auto transform() const { return plan.transform(); }
        template <class E>
        void validate(const E& e) const
        {
            plan.validate(e);
        }
        template <class E>
        void execute(buffer_type& b, std::span<std::byte> scratch, const E& e) const
        {
            ++*calls;
            plan.execute(b, scratch, e);
        }
    };
    int *         forward, *backward;
    FftwBackend<> backend{1};
    template <class E>
    auto make_buffer(std::size_t n, const E& e) const
    {
        return backend.make_buffer(n, e);
    }
    template <class E>
    auto make_plan(GridShape g, std::size_t n, FftDirection d, const E& e) const
    {
        return plan_type{backend.make_plan(g, n, d, e),
                         d == FftDirection::forward ? forward : backward};
    }
};
}  // namespace

TEST_CASE("Different multipole sources share one inverse FFT", "[reciprocal_accumulator]")
{
    const OpenMPExecutor e(2);
    Tensor<double, 3, 3> lattice{};
    for (int i = 0; i < 3; ++i) lattice(i, i) = 6;
    lattice(0, 1) = .3;
    const PeriodicCell<double>       cell(lattice);
    int                              forwards = 0, backwards = 0;
    const auto                       kind = GENERATE(FftTransform::complex, FftTransform::real);
    const AccumulatorCountingBackend backend{&forwards, &backwards, FftwBackend<>(1, kind)};
    using Plan       = PreparedPlan<double, OpenMPExecutor, AccumulatorCountingBackend>;
    using Dipole     = SpatialDerivativeBundle<SymmetricMultipoleKernel<1, 1>, 4>;
    using Quadrupole = SpatialDerivativeBundle<SymmetricMultipoleKernel<2, 1>, 4>;
    static_assert(Dipole::result_type::size == 55);
    const ParticleMeshParameters<double> parameters{{8, 8, 8}, {3, 2}};
    const auto                           make = [&](auto kernel, auto params, std::size_t order = 5)
    {
        return Plan(cell,
                    params,
                    std::vector<FieldKernel<double>>{kernel},
                    backend,
                    DynamicBSplineInterpolation<double>(order),
                    e);
    };
    const auto             convention = GENERATE(MultipoleResultConvention::potential_derivative,
                                                 MultipoleResultConvention::electric_field);
    const MultipoleOptions options{MultipoleKernelConvention::physical_potential, convention};
    auto dipole = make(Dipole(SymmetricMultipoleKernel<1, 1>(.8, options)), parameters);
    // Different splitting parameters and cutoffs must remain source-specific.
    auto other_parameters                     = parameters;
    other_parameters.cutoffs.reciprocal_space = 3.2;
    auto quadrupole =
        make(Quadrupole(SymmetricMultipoleKernel<2, 1>(.9, options)), other_parameters);
    auto                   dw = dipole.make_workspace(e);
    auto                   qw = quadrupole.make_workspace(e);
    TensorField<double, 3> positions(2), dipoles(2);
    TensorField<double, 6> quadrupoles(2);
    positions(1, 0)   = 1.2;
    positions(1, 1)   = .7;
    dipoles(0, 0)     = .6;
    dipoles(1, 1)     = -.3;
    quadrupoles(0, 2) = .4;
    quadrupoles(1, 5) = -.2;
    TensorField<double, 55>    reference(2), combined(2);
    std::array                 reference_output{FieldOutput<double>{reference.view()}};
    std::array                 combined_output{FieldOutput<double>{combined.view()}};
    const AllPairsNeighborList rows(2);
    dipole.evaluate_into(positions.view(),
                         dipoles.view(),
                         reference_output,
                         dw,
                         rows,
                         e,
                         EwaldStage::reciprocal_space);
    quadrupole.evaluate_into(positions.view(),
                             quadrupoles.view(),
                             reference_output,
                             qw,
                             rows,
                             e,
                             EwaldStage::reciprocal_space,
                             WriteMode::add);
    const bool factored = GENERATE(false, true);
    auto sum = factored ? dipole.make_factored_reciprocal_accumulator({std::cref(quadrupole)}, e)
                        : dipole.make_reciprocal_accumulator({std::cref(quadrupole)});
    auto sw  = sum.make_workspace(e);
    REQUIRE_THROWS_AS(dipole.accumulate_reciprocal(positions.view(), dipoles.view(), dw, sw, e),
                      std::invalid_argument);
    forwards = backwards = 0;
    sum.clear(sw, e);
    dipole.accumulate_reciprocal(positions.view(), dipoles.view(), dw, sw, e);
    const auto                source = dipole.source_spectrum(dw);
    const std::vector<double> saved(source.coefficients.data(),
                                    source.coefficients.data() + 2 * source.coefficients.size());
    quadrupole.accumulate_reciprocal(positions.view(), quadrupoles.view(), qw, sw, e);
    REQUIRE(forwards == 2);
    REQUIRE(backwards == 0);
    sum.evaluate_into(positions.view(), combined_output, sw, e);
    REQUIRE(backwards == 1);
    REQUIRE(std::equal(saved.begin(), saved.end(), dipole.source_spectrum(dw).coefficients.data()));
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 55; ++j)
            REQUIRE(combined(i, j) == Catch::Approx(reference(i, j)).margin(1e-12));
    REQUIRE_THROWS_AS(sum.evaluate_into(positions.view(), combined_output, sw, e),
                      std::invalid_argument);
    // A lower-derivative plan can supply the same source FFT to a force plan.
    // Test both real/complex layouts and ordinary/factored accumulation above.
    using ScfDipole = SpatialDerivativeBundle<SymmetricMultipoleKernel<1, 1>, 1>;
    auto producer   = make(ScfDipole(SymmetricMultipoleKernel<1, 1>(.8, options)), parameters);
    auto pw         = producer.make_workspace(e);
    producer.assign_source_spectrum(positions.view(), dipoles.view(), pw, e);
    const auto retained          = producer.source_spectrum(pw);
    const auto previous_forwards = forwards;
    sum.clear(sw, e);
    dipole.accumulate_reciprocal_from_spectrum(retained, dw, sw, e);
    quadrupole.accumulate_reciprocal_from_spectrum(quadrupole.source_spectrum(qw), qw, sw, e);
    REQUIRE(forwards == previous_forwards);
    REQUIRE(std::equal(saved.begin(), saved.end(), retained.coefficients.data()));
    REQUIRE(std::equal(saved.begin(), saved.end(), dipole.source_spectrum(dw).coefficients.data()));
    sum.evaluate_into(positions.view(), combined_output, sw, e);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 55; ++j)
            REQUIRE(combined(i, j) == Catch::Approx(reference(i, j)).margin(1e-12));
    sum.clear(sw, e);
    auto wrong_spectrum = retained;
    wrong_spectrum.grid.x += 1;
    REQUIRE_THROWS_AS(dipole.accumulate_reciprocal_from_spectrum(wrong_spectrum, dw, sw, e),
                      std::invalid_argument);
    sum.clear(sw, e);
    dipole.accumulate_reciprocal(positions.view(), dipoles.view(), dw, sw, e);
    quadrupole.accumulate_reciprocal(positions.view(), quadrupoles.view(), qw, sw, e);
    sum.evaluate_into(positions.view(), combined_output, sw, e, WriteMode::add);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 55; ++j)
            REQUIRE(combined(i, j) == Catch::Approx(2 * reference(i, j)).margin(1e-12));
    sum.clear(sw, e);
    sum.evaluate_into(positions.view(), combined_output, sw, e);
    REQUIRE(combined(0, 0) == 0);

    auto wrong_order = make(Dipole(SymmetricMultipoleKernel<1, 1>(.8)), parameters, 4);
    REQUIRE_THROWS_AS(dipole.make_reciprocal_accumulator({std::cref(wrong_order)}),
                      std::invalid_argument);
    auto wrong_grid = make(Dipole(SymmetricMultipoleKernel<1, 1>(.8)),
                           ParticleMeshParameters<double>{{10, 8, 8}, {3, 2}});
    REQUIRE_THROWS_AS(dipole.make_reciprocal_accumulator({std::cref(wrong_grid)}),
                      std::invalid_argument);
    struct DifferentMeaning
    {
    };
    struct DifferentLayout : Dipole
    {
        using Dipole::Dipole;
        using reciprocal_output_layout = DifferentMeaning;
    };
    auto wrong_layout = make(DifferentLayout(SymmetricMultipoleKernel<1, 1>(.8)), parameters);
    REQUIRE_THROWS_AS(dipole.make_reciprocal_accumulator({std::cref(wrong_layout)}),
                      std::invalid_argument);
    auto wrong_cell = make(Dipole(SymmetricMultipoleKernel<1, 1>(.8)), parameters);
    lattice(0, 0)   = 7;
    wrong_cell.update_cell(PeriodicCell<double>(lattice), e);
    REQUIRE_THROWS_AS(dipole.make_reciprocal_accumulator({std::cref(wrong_cell)}),
                      std::invalid_argument);
    sum.clear(sw, e);
    REQUIRE_THROWS_AS(
        wrong_order.accumulate_reciprocal(positions.view(), dipoles.view(), dw, sw, e),
        std::invalid_argument);
    REQUIRE_THROWS_AS(dipole.accumulate_reciprocal(positions.view(), quadrupoles.view(), dw, sw, e),
                      std::invalid_argument);
    TensorField<double, 54> wrong_output(2);
    wrong_output(0, 0) = 123;
    std::array invalid_outputs{FieldOutput<double>{wrong_output.view()}};
    const int  inverse_before = backwards;
    REQUIRE_THROWS_AS(sum.evaluate_into(positions.view(), invalid_outputs, sw, e),
                      std::invalid_argument);
    REQUIRE(backwards == inverse_before);
    REQUIRE(wrong_output(0, 0) == 123);
    auto other_sum = dipole.make_reciprocal_accumulator();
    REQUIRE_THROWS_AS(other_sum.clear(sw, e), std::invalid_argument);
    sum.clear(sw, e);
    dipole.update_cell(cell, dw, e);
    REQUIRE_THROWS_AS(dipole.accumulate_reciprocal(positions.view(), dipoles.view(), dw, sw, e),
                      std::invalid_argument);
}
TEST_CASE("Reciprocal accumulation preserves distinct output fields", "[reciprocal_accumulator]")
{
    const OpenMPExecutor e(2);
    Tensor<double, 3, 3> lattice{};
    for (int i = 0; i < 3; ++i) lattice(i, i) = 6;
    const PeriodicCell<double>           cell(lattice);
    const ParticleMeshParameters<double> parameters{{6, 7, 8}, {3, 2}};
    std::vector<FieldKernel<>> kernels{CoulombPotentialKernel<>(.7), CoulombPotentialKernel<>(1.0)};
    const bool                 factored = GENERATE(false, true);
    if (factored) kernels = {SymmetricMultipoleKernel<0>(.7), SymmetricMultipoleKernel<0>(1.0)};
    const auto   kind = GENERATE(FftTransform::complex, FftTransform::real);
    PreparedPlan plan(
        cell, parameters, kernels, FftwBackend<>(1, kind), DynamicBSplineInterpolation<>(5), e);
    auto                   work = plan.make_workspace(e);
    auto                   sum  = factored ? plan.make_factored_reciprocal_accumulator({}, e)
                                           : plan.make_reciprocal_accumulator();
    auto                   sw   = sum.make_workspace(e);
    TensorField<double, 3> positions(2), empty_positions(0);
    TensorField<double>    sources(2), empty_sources(0), a(2), b(2), reference_a(2), reference_b(2);
    positions(1, 0) = 1.3;
    sources(0)      = 1;
    sources(1)      = -1;
    std::array reference{FieldOutput<double>{reference_a.view()},
                         FieldOutput<double>{reference_b.view()}};
    std::array outputs{FieldOutput<double>{a.view()}, FieldOutput<double>{b.view()}};
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       reference,
                       work,
                       AllPairsNeighborList(2),
                       e,
                       EwaldStage::reciprocal_space);
    const auto                spectrum = plan.source_spectrum(work);
    const std::vector<double> saved(
        spectrum.coefficients.data(),
        spectrum.coefficients.data() + 2 * spectrum.coefficients.size());
    constexpr double weight = -1.0 / 3.0;
    sum.clear(sw, e);
    plan.accumulate_reciprocal(positions.view(), sources.view(), work, sw, e, weight);
    REQUIRE(std::equal(saved.begin(), saved.end(), plan.source_spectrum(work).coefficients.data()));
    plan.accumulate_reciprocal(empty_positions.view(), empty_sources.view(), work, sw, e);
    sum.evaluate_into(positions.view(), outputs, sw, e);
    for (std::size_t i = 0; i < 2; ++i)
    {
        REQUIRE(a(i) == Catch::Approx(weight * reference_a(i)).margin(1e-12));
        REQUIRE(b(i) == Catch::Approx(weight * reference_b(i)).margin(1e-12));
    }
}
TEST_CASE("Real transforms preserve multipole bundles, spectra and reciprocal virials",
          "[real_fft]")
{
    const OpenMPExecutor e(2);
    using SourceKernel = SymmetricMultipoleKernel<4, 1>;
    using Bundle       = SpatialDerivativeBundle<SourceKernel, 4>;
    const SourceKernel   kernel(.8);
    Tensor<double, 3, 3> lattice{};
    for (int i = 0; i < 3; ++i) lattice(i, i) = 6;
    lattice(0, 1) = .7;
    const PeriodicCell<double> cell(lattice);
    TensorField<double, 3>     positions(2);
    positions(1, 0) = 1.2;
    positions(1, 1) = .4;
    TensorField<double, 15> sources(2);
    for (std::size_t i = 0; i < 30; ++i) sources.data()[i] = .01 * (int(i % 7) - 3);
    for (const GridShape grid : {GridShape{8, 6, 8}, GridShape{7, 5, 9}})
    {
        // Keep PME's cutoff Nyquist-safe. The low-level FFT test separately
        // exercises Hermitian spectra on the Nyquist boundary planes.
        const ParticleMeshParameters<double> parameters{grid, {3, 2.9}};
        const auto                           make = [&](FftTransform transform)
        {
            return PreparedPlan(cell,
                                parameters,
                                std::vector<FieldKernel<double>>{Bundle(kernel)},
                                FftwBackend<>(2, transform),
                                DynamicBSplineInterpolation<>(5),
                                e);
        };
        auto complex = make(FftTransform::complex), real = make(FftTransform::real);
        auto cw = complex.make_workspace(e), rw = real.make_workspace(e);
        auto sum = real.make_factored_reciprocal_accumulator({}, e);
        auto sw  = sum.make_workspace(e);
        TensorField<double, 55> expected(2), actual(2);
        std::array              reference{FieldOutput<double>{expected.view()}};
        std::array              output{FieldOutput<double>{actual.view()}};
        complex.evaluate_into(positions.view(),
                              sources.view(),
                              reference,
                              cw,
                              AllPairsNeighborList(2),
                              e,
                              EwaldStage::reciprocal_space);
        real.evaluate_into(positions.view(),
                           sources.view(),
                           output,
                           rw,
                           AllPairsNeighborList(2),
                           e,
                           EwaldStage::reciprocal_space);
        for (std::size_t i = 0; i < 110; ++i)
            REQUIRE(actual.data()[i] == Catch::Approx(expected.data()[i]).margin(1e-10));
        sum.clear(sw, e);
        real.accumulate_reciprocal(positions.view(), sources.view(), rw, sw, e, .3);
        real.accumulate_reciprocal(positions.view(), sources.view(), rw, sw, e, -.1);
        sum.evaluate_into(positions.view(), output, sw, e);
        for (std::size_t i = 0; i < 110; ++i)
            REQUIRE(actual.data()[i] == Catch::Approx(.2 * expected.data()[i]).margin(1e-10));
        const auto cs = complex.source_spectrum(cw), rs = real.source_spectrum(rw);
        REQUIRE(rs.coefficients.size() ==
                15 * spectral_grid(grid, FftTransform::real).point_count());
        REQUIRE_THROWS_AS(real.make_reciprocal_accumulator({std::cref(complex)}),
                          std::invalid_argument);
        for (std::size_t i = 0; i < cs.coefficients.size(); ++i)
        {
            REQUIRE(rs.real(i) == Catch::Approx(cs.real(i)).margin(1e-12));
            REQUIRE(rs.imaginary(i) == Catch::Approx(cs.imaginary(i)).margin(1e-12));
        }
        // A rank-four target makes this a hexadecapole/hexadecapole virial check.
        const SymmetricMultipoleKernel<4, 4> virial_kernel(.8);
        decltype(virial_kernel)::result_type weights{};
        for (std::size_t i = 0; i < weights.size; ++i) weights.data()[i] = 1;
        PreparedReciprocalStrain strain(
            cell, parameters, virial_kernel, weights, DynamicBSplineInterpolation<>(5), e);
        auto                 work = strain.make_workspace(e);
        Tensor<double, 3, 3> cv{}, rv{};
        strain.evaluate_into(cs, cs, &cv, work, e);
        PreparedReciprocalStrain half_strain(cell,
                                             parameters,
                                             virial_kernel,
                                             weights,
                                             DynamicBSplineInterpolation<>(5),
                                             e,
                                             FftTransform::real);
        auto                     half_work = half_strain.make_workspace(e);
        half_strain.evaluate_into(rs, rs, &rv, half_work, e);
        for (std::size_t i = 0; i < 9; ++i)
            REQUIRE(rv.data()[i] == Catch::Approx(cv.data()[i]).margin(1e-10));
        // Full-mode preparation also accepts half storage; source and target
        // layouts may differ without copying either spectrum.
        strain.evaluate_into(rs, cs, &rv, work, e);
        for (std::size_t i = 0; i < 9; ++i)
            REQUIRE(rv.data()[i] == Catch::Approx(cv.data()[i]).margin(1e-10));
        auto changed_lattice  = lattice;
        changed_lattice(0, 0) = 6.1;
        const PeriodicCell<double> changed(changed_lattice);
        complex.update_cell(changed, cw, e);
        real.update_cell(changed, rw, e);
        REQUIRE_THROWS_AS(real.source_spectrum(rw), std::invalid_argument);
        complex.evaluate_into(positions.view(),
                              sources.view(),
                              reference,
                              cw,
                              AllPairsNeighborList(2),
                              e,
                              EwaldStage::reciprocal_space);
        real.evaluate_into(positions.view(),
                           sources.view(),
                           output,
                           rw,
                           AllPairsNeighborList(2),
                           e,
                           EwaldStage::reciprocal_space);
        for (std::size_t i = 0; i < 110; ++i)
            REQUIRE(actual.data()[i] == Catch::Approx(expected.data()[i]).margin(1e-10));
        strain.update_cell(changed, e);
        half_strain.update_cell(changed, e);
        work                       = strain.make_workspace(e);
        half_work                  = half_strain.make_workspace(e);
        const auto updated_complex = complex.source_spectrum(cw);
        const auto updated_real    = real.source_spectrum(rw);
        strain.evaluate_into(updated_complex, updated_complex, &cv, work, e);
        half_strain.evaluate_into(updated_real, updated_real, &rv, half_work, e);
        for (std::size_t i = 0; i < 9; ++i)
            REQUIRE(rv.data()[i] == Catch::Approx(cv.data()[i]).margin(1e-10));
    }
}
#endif
