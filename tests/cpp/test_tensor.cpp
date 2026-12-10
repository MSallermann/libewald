#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstdint>
#include <libewald/core/tensor.hpp>
#include <type_traits>
#include <utility>

using libewald::AlignedTensor;
using libewald::Tensor;
using libewald::TensorView;

TEST_CASE("A borrowed tensor view updates its owner", "[tensor]")
{
    Tensor<double, 3, 3> moment;
    auto                 view                = moment.view();
    view(0, 1)                               = 4.0;
    TensorView<const double, 3, 3> read_only = view;
    REQUIRE(moment(0, 1) == 4.0);
    REQUIRE(read_only(0, 1) == 4.0);
}

static_assert(Tensor<double, 2, 3>::rank == 2);
static_assert(Tensor<double, 2, 3>::size == 6);
static_assert(Tensor<double, 2, 3>::extents[1] == 3);
static_assert(std::is_trivially_copyable_v<Tensor<double, 3>>);
static_assert(alignof(AlignedTensor<double, 32, 3>) == 32);
static_assert(sizeof(AlignedTensor<double, 32, 3>) % 32 == 0);
static_assert(std::is_convertible_v<TensorView<double, 3>, TensorView<const double, 3>>);
static_assert(!std::is_convertible_v<TensorView<const double, 3>, TensorView<double, 3>>);
static_assert(std::is_same_v<decltype(std::declval<const Tensor<double, 3>&>().view()),
                             TensorView<const double, 3>>);
static_assert(
    []
    {
        Tensor<int, 2, 3> tensor;
        tensor(1, 2) = 7;
        return tensor.view()(1, 2) == 7 && tensor(0, 0) == 0;
    }());

TEST_CASE("Owning tensors initialize, index and copy their components", "[tensor]")
{
    Tensor<double, 2, 3> tensor;
    for (std::size_t i = 0; i < tensor.size; ++i)
    {
        REQUIRE(tensor.data()[i] == 0.0);
    }
    tensor(1, 2) = 4.0;
    REQUIRE(tensor.data()[5] == 4.0);
    auto copy  = tensor;
    copy(1, 2) = 8.0;
    REQUIRE(tensor(1, 2) == 4.0);
    tensor.view()(0, 1) = 3.0;
    REQUIRE(tensor(0, 1) == 3.0);
    REQUIRE(std::as_const(tensor).view()(1, 2) == 4.0);
}

TEST_CASE("Views address padded and transposed storage without touching padding", "[tensor]")
{
    double                   storage[8] = {0, 1, 2, -1, 3, 4, 5, -1};
    TensorView<double, 2, 3> padded(storage, {4, 1});
    TensorView<double, 3, 2> transposed(storage, {1, 4});
    REQUIRE(padded(1, 2) == 5.0);
    transposed(2, 1) = 9.0;
    REQUIRE(padded(1, 2) == 9.0);
    REQUIRE(storage[3] == -1.0);
    REQUIRE(storage[7] == -1.0);
    const TensorView<const double, 2, 3> readonly = padded;
    REQUIRE(readonly(1, 2) == 9.0);
}

TEST_CASE("Views support interleaved components and reversed axes", "[tensor]")
{
    double                storage[6] = {0, 10, 1, 11, 2, 12};
    TensorView<double, 3> particle(storage + 1, {2});
    REQUIRE(particle(2) == 12.0);
    particle(1) = 20.0;
    REQUIRE(storage[3] == 20.0);
    TensorView<double, 3> reversed(storage + 4, {-2});
    REQUIRE(reversed(0) == 2.0);
    REQUIRE(reversed(2) == 0.0);
}

TEST_CASE("Alignment is preserved for every tensor in an array", "[tensor]")
{
    AlignedTensor<double, 32, 3> tensors[3];
    for (auto& tensor : tensors)
    {
        REQUIRE(reinterpret_cast<std::uintptr_t>(tensor.data()) % 32 == 0);
        tensor.view()(2) = 5.0;
        REQUIRE(tensor(2) == 5.0);
    }
}

TEST_CASE("Scalar and complex tensors use the same interface", "[tensor]")
{
    Tensor<double> scalar;
    scalar() = 2.0;
    REQUIRE(scalar.view()() == 2.0);
    Tensor<std::complex<double>, 3> tensor;
    tensor(1) = {2.0, 3.0};
    REQUIRE(tensor.view()(1) == std::complex<double>(2.0, 3.0));
}
