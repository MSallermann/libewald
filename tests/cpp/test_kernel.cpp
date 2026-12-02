#include <catch2/catch_test_macros.hpp>
#include <libewald/kernel.hpp>
#include <libewald/tensor.hpp>

namespace
{

struct ScalarKernel
{
    using coordinate_type                = libewald::Tensor<double, 3>;
    using source_type                    = libewald::Tensor<double>;
    using result_type                    = libewald::Tensor<double>;
    using real_space_operator_type       = libewald::Tensor<double>;
    using reciprocal_space_operator_type = libewald::SplitComplexOperator<libewald::Tensor<double>>;
    using self_operator_type             = libewald::Tensor<double>;

    struct zero_mode_context_type
    {
        source_type total_source;
    };

    real_space_operator_type real_space(const coordinate_type& displacement) const noexcept
    {
        real_space_operator_type result;
        result() = displacement(0);
        return result;
    }

    reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        reciprocal_space_operator_type result;
        result.real()      = wavevector(0);
        result.imaginary() = wavevector(1);
        return result;
    }

    self_operator_type self() const noexcept
    {
        self_operator_type result;
        result() = 0.5;
        return result;
    }

    result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        return context.total_source;
    }
};

struct MissingSelfKernel : ScalarKernel
{
    void self() const = delete;
};

struct ThrowingKernel : ScalarKernel
{
    self_operator_type self() const { return {}; }
};

struct MissingZeroModeKernel : ScalarKernel
{
    void zero_mode(const zero_mode_context_type&) const = delete;
};

static_assert(libewald::EwaldKernel<ScalarKernel>);
static_assert(!libewald::EwaldKernel<MissingSelfKernel>);
static_assert(!libewald::EwaldKernel<ThrowingKernel>);
static_assert(!libewald::EwaldKernel<MissingZeroModeKernel>);

}  // namespace

TEST_CASE("An Ewald kernel provides all required analytical contributions", "[kernel]")
{
    ScalarKernel                  kernel;
    ScalarKernel::coordinate_type coordinate;
    coordinate(0) = 2.0;
    coordinate(1) = 3.0;

    REQUIRE(kernel.real_space(coordinate)() == 2.0);
    REQUIRE(kernel.reciprocal_space(coordinate).real() == 2.0);
    REQUIRE(kernel.reciprocal_space(coordinate).imaginary() == 3.0);
    REQUIRE(kernel.self()() == 0.5);

    ScalarKernel::zero_mode_context_type zero_mode_context;
    zero_mode_context.total_source() = 4.0;
    REQUIRE(kernel.zero_mode(zero_mode_context)() == 4.0);
}
