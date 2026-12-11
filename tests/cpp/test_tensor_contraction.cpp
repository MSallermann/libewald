#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <type_traits>

using libewald::contract;
using libewald::Tensor;
using libewald::TensorView;

TEST_CASE("Tensor contraction applies scalar operators", "[tensor][contraction]")
{
    Tensor<double> tensor_operator;
    Tensor<double> source;
    tensor_operator() = 2.5;
    source()          = -4.0;

    const auto result = contract(tensor_operator, source);
    static_assert(std::is_same_v<decltype(result), const Tensor<double>>);
    REQUIRE(result() == -10.0);
}

TEST_CASE("Tensor contraction applies a matrix to a vector", "[tensor][contraction]")
{
    Tensor<double, 2, 3> tensor_operator;
    tensor_operator(0, 0) = 1.0;
    tensor_operator(0, 1) = 2.0;
    tensor_operator(0, 2) = 3.0;
    tensor_operator(1, 0) = -1.0;
    tensor_operator(1, 1) = 4.0;
    tensor_operator(1, 2) = 2.0;

    Tensor<double, 3> source;
    source(0) = 2.0;
    source(1) = -1.0;
    source(2) = 3.0;

    const auto result = contract(tensor_operator, source);
    static_assert(std::is_same_v<decltype(result), const Tensor<double, 2>>);
    REQUIRE(result(0) == 9.0);
    REQUIRE(result(1) == 0.0);
}

TEST_CASE("Tensor contraction preserves leading operator axes", "[tensor][contraction]")
{
    Tensor<double, 2, 2, 2> tensor_operator;
    tensor_operator(0, 0, 0) = 1.0;
    tensor_operator(0, 0, 1) = 2.0;
    tensor_operator(1, 1, 0) = 3.0;
    tensor_operator(1, 1, 1) = 4.0;

    Tensor<double, 2> source;
    source(0) = 2.0;
    source(1) = 5.0;

    const auto result = contract(tensor_operator, source);
    static_assert(std::is_same_v<decltype(result), const Tensor<double, 2, 2>>);
    REQUIRE(result(0, 0) == 12.0);
    REQUIRE(result(0, 1) == 0.0);
    REQUIRE(result(1, 0) == 0.0);
    REQUIRE(result(1, 1) == 26.0);
}

TEST_CASE("Tensor contraction promotes mixed element types", "[tensor][contraction]")
{
    Tensor<double, 2, 2> tensor_operator;
    tensor_operator(0, 0) = 2.0;
    tensor_operator(1, 1) = -1.0;

    Tensor<std::complex<double>, 2> source;
    source(0) = {1.0, 3.0};
    source(1) = {2.0, -4.0};

    const auto result = contract(tensor_operator, source);
    static_assert(std::is_same_v<decltype(result), const Tensor<std::complex<double>, 2>>);
    REQUIRE(result(0) == std::complex<double>(2.0, 6.0));
    REQUIRE(result(1) == std::complex<double>(-2.0, 4.0));
}

TEST_CASE("Tensor contraction reads strided views", "[tensor][contraction]")
{
    double                   operator_storage[8] = {1.0, 2.0, 3.0, -100.0, 4.0, 5.0, 6.0, -100.0};
    TensorView<double, 2, 3> tensor_operator(operator_storage, {4, 1});

    double                source_storage[3] = {3.0, 2.0, 1.0};
    TensorView<double, 3> source(source_storage + 2, {-1});

    const auto result = contract(tensor_operator, source);
    static_assert(std::is_same_v<decltype(result), const Tensor<double, 2>>);
    REQUIRE(result(0) == 14.0);
    REQUIRE(result(1) == 32.0);
}

TEST_CASE("Prepared tensor contraction reuses strided layouts", "[tensor][contraction]")
{
    double                   operator_storage[8] = {1.0, 2.0, 3.0, -100.0, 4.0, 5.0, 6.0, -100.0};
    TensorView<double, 2, 3> tensor_operator(operator_storage, {4, 1});

    double                source_storage[3] = {3.0, 2.0, 1.0};
    TensorView<double, 3> source(source_storage + 2, {-1});
    const auto            layout = libewald::make_contraction_layout(tensor_operator, source);

    const auto result = contract(tensor_operator, source, layout);
    REQUIRE(result(0) == 14.0);
    REQUIRE(result(1) == 32.0);

    double                second_storage[3] = {6.0, 5.0, 4.0};
    TensorView<double, 3> second_source(second_storage + 2, {-1});
    const auto            second_result = contract(tensor_operator, second_source, layout);
    REQUIRE(second_result(0) == 32.0);
    REQUIRE(second_result(1) == 77.0);
}
