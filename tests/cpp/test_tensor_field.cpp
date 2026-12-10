#include <catch2/catch_test_macros.hpp>
#include <libewald/core/tensor_field.hpp>
#include <type_traits>
#include <utility>

using libewald::TensorField;
using libewald::TensorFieldView;
using libewald::TensorView;

static_assert(TensorField<double, 2, 3>::rank == 2);
static_assert(TensorField<double, 2, 3>::tensor_size == 6);
static_assert(TensorField<double, 2, 3>::extents[1] == 3);
static_assert(std::is_convertible_v<TensorFieldView<double, 3>, TensorFieldView<const double, 3>>);
static_assert(!std::is_convertible_v<TensorFieldView<const double, 3>, TensorFieldView<double, 3>>);
static_assert(std::is_same_v<decltype(std::declval<const TensorField<double, 3>&>()[0]),
                             TensorView<const double, 3>>);

TEST_CASE("Owning tensor fields initialize and index their tensors", "[tensor_field]")
{
    TensorField<double, 2, 3> field(2);
    REQUIRE(field.size() == 2);
    for (std::size_t component = 0; component < 2 * field.tensor_size; ++component)
    {
        REQUIRE(field.data()[component] == 0.0);
    }

    field(1, 0, 2) = 4.0;
    REQUIRE(field[1](0, 2) == 4.0);
    auto copy     = field;
    copy(1, 0, 2) = 8.0;
    REQUIRE(field(1, 0, 2) == 4.0);
    REQUIRE(std::as_const(field).view()(1, 0, 2) == 4.0);
}

TEST_CASE("Tensor field views support per-tensor padding", "[tensor_field]")
{
    double                     storage[8] = {0, 1, 2, -1, 3, 4, 5, -1};
    TensorFieldView<double, 3> field(storage, 2, {4, 1});

    REQUIRE(field(1, 2) == 5.0);
    field[1](1) = 9.0;
    REQUIRE(storage[5] == 9.0);
    REQUIRE(storage[3] == -1.0);
    REQUIRE(storage[7] == -1.0);

    const TensorFieldView<const double, 3> read_only = field;
    REQUIRE(read_only(1, 1) == 9.0);
}

TEST_CASE("Tensor field views support structure-of-arrays storage", "[tensor_field]")
{
    // Components are [x0, x1, y0, y1, z0, z1].
    double                     storage[6] = {0, 1, 10, 11, 20, 21};
    TensorFieldView<double, 3> field(storage, 2, {1, 2});

    REQUIRE(field(0, 0) == 0.0);
    REQUIRE(field(1, 0) == 1.0);
    REQUIRE(field(0, 2) == 20.0);
    REQUIRE(field(1, 2) == 21.0);
    field(1, 1) = 12.0;
    REQUIRE(storage[3] == 12.0);
}

TEST_CASE("Scalar tensor fields use only the runtime field index", "[tensor_field]")
{
    TensorField<double> field(2);
    field(1) = 3.0;
    REQUIRE(field[1]() == 3.0);
    REQUIRE(field.view()(1) == 3.0);
}
