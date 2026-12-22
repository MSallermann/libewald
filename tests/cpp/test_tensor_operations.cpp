#include <array>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/tensor_operations.hpp>
#include <limits>
#include <type_traits>

using namespace libewald;

static_assert(libewald::detail::TensorVector<Tensor<double, 3>>);
static_assert(libewald::detail::TensorVector<TensorView<const float, 3>>);
static_assert(!libewald::detail::TensorVector<Tensor<double>>);
static_assert(!libewald::detail::TensorVector<Tensor<double, 2>>);
static_assert(!libewald::detail::TensorVector<Tensor<double, 3, 3>>);
static_assert(!libewald::detail::TensorVector<double>);
static_assert(
    []
    {
        Tensor<int, 3> a;
        a(0)         = 3;
        a(1)         = 4;
        const auto b = tensor_scale(a.view(), 2);
        const auto c = tensor_subtract(tensor_add(a, b), b);
        return tensor_dot(a, a) == 25 && c(0) == 3 && c(1) == 4 && tensor_cross(a, b)(2) == 0;
    }());

TEMPLATE_TEST_CASE("Vector operations accept owners and signed strided views",
                   "[tensor][operations]",
                   float,
                   double)
{
    using Real                          = TestType;
    const Real                      nan = std::numeric_limits<Real>::quiet_NaN();
    const std::array<Real, 5>       a_storage{12, nan, -4, nan, 3};
    const std::array<Real, 5>       b_storage{2, nan, -1, nan, 3};
    const TensorView<const Real, 3> a(a_storage.data() + 4, {-2});
    const TensorView<const Real, 3> b(b_storage.data(), {2});
    AlignedTensor<Real, 32, 3>      owner;
    owner(0) = 3;
    owner(1) = -4;
    owner(2) = 12;

    REQUIRE(tensor_dot(a, b) == Real{46});
    REQUIRE(tensor_dot(owner, b) == Real{46});
    REQUIRE(tensor_dot(owner.view(), a) == Real{169});
    REQUIRE(tensor_norm(a) == Real{13});
    REQUIRE(tensor_all_finite(a));
    const auto cross = tensor_cross(a, b);
    STATIC_REQUIRE(std::is_same_v<std::remove_cv_t<decltype(cross)>, Tensor<Real, 3>>);
    REQUIRE(cross(0) == Real{0});
    REQUIRE(cross(1) == Real{15});
    REQUIRE(cross(2) == Real{5});
    REQUIRE(tensor_dot(cross, a) == Real{0});
    REQUIRE(tensor_dot(cross, b) == Real{0});
    const auto                reverse    = tensor_cross(b, owner);
    const auto                sum        = tensor_add(a, b);
    const auto                difference = tensor_subtract(owner.view(), b);
    const auto                scaled     = tensor_scale(a, Real{-2});
    const std::array<Real, 3> expected_sum{5, -5, 15};
    const std::array<Real, 3> expected_difference{1, -3, 9};
    const std::array<Real, 3> expected_scaled{-6, 8, -24};
    for (std::size_t c = 0; c < 3; ++c)
    {
        CHECK(reverse(c) == -cross(c));
        CHECK(sum(c) == expected_sum[c]);
        CHECK(difference(c) == expected_difference[c]);
        CHECK(scaled(c) == expected_scaled[c]);
        CHECK(a(c) == owner(c));
    }
    auto independent = tensor_add(owner, b);
    independent(0)   = 100;
    REQUIRE(owner(0) == Real{3});
    REQUIRE(b(0) == Real{2});
}

TEMPLATE_TEST_CASE("Vector norms and finiteness handle zero and nonfinite components",
                   "[tensor][operations]",
                   float,
                   double)
{
    using Real = TestType;
    Tensor<Real, 3> zero;
    REQUIRE(tensor_norm(zero) == Real{0});
    REQUIRE(tensor_all_finite(zero));
    for (std::size_t c = 0; c < 3; ++c)
        for (Real invalid : {std::numeric_limits<Real>::infinity(),
                             -std::numeric_limits<Real>::infinity(),
                             std::numeric_limits<Real>::quiet_NaN()})
        {
            auto value = zero;
            value(c)   = invalid;
            CHECK_FALSE(tensor_all_finite(value.view()));
            CHECK_FALSE(std::isfinite(tensor_norm(value)));
        }
}

TEMPLATE_TEST_CASE("Field translations respect strides and preserve borrowed storage",
                   "[tensor][operations]",
                   float,
                   double)
{
    using Real = TestType;
    std::array<Real, 27> storage;
    storage.fill(Real{-999});
    TensorFieldView<Real, 3> field(storage.data() + 5, 3, {-2, 10});
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t c = 0; c < 3; ++c) field(p, c) = Real(10 * p + c);
    const auto                           before = storage;
    const std::array<Real, 5>            shift_storage{-2, 99, Real{0.5}, 99, 1};
    const TensorView<const Real, 3>      shift(shift_storage.data() + 4, {-2});
    const TensorFieldView<const Real, 3> input  = field;
    const auto                           copied = translated(input, shift);
    REQUIRE(storage == before);
    translate(field, shift);
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t c = 0; c < 3; ++c)
        {
            CHECK(field(p, c) == Real(10 * p + c) + shift(c));
            CHECK(copied(p, c) == field(p, c));
        }
    for (std::size_t i = 0; i < storage.size(); ++i)
        if (before[i] == Real{-999}) CHECK(storage[i] == Real{-999});

    auto owner = translated(copied, tensor_scale(shift, Real{-1}));
    CHECK(owner(2, 2) == Real{22});
    translate(owner, shift);
    CHECK(owner(2, 2) == copied(2, 2));
    owner(0, 0) = 100;
    CHECK(copied(0, 0) == Real{1});
    CHECK(field(0, 0) == Real{1});

    TensorFieldView<Real, 3> empty(nullptr, 0);
    translate(empty, shift);
    REQUIRE(translated(empty, shift).size() == 0);
    TensorField<Real, 3> empty_owner;
    translate(empty_owner, shift);
    REQUIRE(translated(empty_owner, shift).size() == 0);
}
