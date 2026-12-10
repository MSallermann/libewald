#pragma once

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/detail/execution_storage.hpp>
#include <vector>

namespace reduction_tests
{
// Check rejection at the API boundary, without instantiating executor bodies.
template <class Value>
struct ContractTask
{
    using value_type = Value;
    void accumulate(std::size_t, std::size_t, Value&) const {}
    void store(std::size_t, const Value&) const {}
};
struct MissingStore : ContractTask<libewald::Tensor<double>>
{
    void store(std::size_t, const value_type&) const = delete;
};
struct NonConstStore : ContractTask<libewald::Tensor<double>>
{
    void store(std::size_t, const value_type&) {}
};
struct WrongAccumulateResult : ContractTask<libewald::Tensor<double>>
{
    int accumulate(std::size_t, std::size_t, value_type&) const { return 0; }
};
struct RuntimeSizedValue
{
    using value_type = double;
    static std::size_t size;
    double*            data();
};
struct ReadOnlyValue
{
    using value_type                  = double;
    static constexpr std::size_t size = 1;
    const double*                data();
};
struct NoDefaultValue : libewald::Tensor<double>
{
    NoDefaultValue() = delete;
};
struct NonTrivialTask : ContractTask<libewald::Tensor<double>>
{
    ~NonTrivialTask() {}
};

template <class Executor, class Task>
concept AcceptsSumTask =
    requires(const Executor& executor, const Task& task) { executor.reduce_sum(1, 1, task); };

template <class... Invalid>
consteval bool rejects_invalid_tasks()
{
    return ((!libewald::SumReductionTask<Invalid> &&
             !AcceptsSumTask<libewald::SerialExecutor, Invalid> &&
             !AcceptsSumTask<libewald::OpenMPExecutor, Invalid>
#ifdef __CUDACC__
             && !AcceptsSumTask<libewald::CudaExecutor, Invalid>
#endif
             ) &&
            ...);
}
static_assert(libewald::SumReductionTask<ContractTask<libewald::Tensor<float, 2>>>);
static_assert(libewald::SumReductionTask<ContractTask<libewald::Tensor<double>>>);
static_assert(AcceptsSumTask<libewald::SerialExecutor, NonTrivialTask>);
static_assert(rejects_invalid_tasks<int,
                                    MissingStore,
                                    NonConstStore,
                                    WrongAccumulateResult,
                                    ContractTask<libewald::Tensor<int>>,
                                    ContractTask<RuntimeSizedValue>,
                                    ContractTask<ReadOnlyValue>,
                                    ContractTask<NoDefaultValue>>());
#ifdef __CUDACC__
static_assert(!AcceptsSumTask<libewald::CudaExecutor, NonTrivialTask>);
#endif

struct SumTask
{
    using value_type = libewald::Tensor<double, 2>;
    double*                   output;
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        value(0) += static_cast<double>(term + 1);
        value(1) += static_cast<double>((row + 1) * (term + 1));
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        output[2 * row]     = value(0);
        output[2 * row + 1] = value(1);
    }
};

template <class Buffer, class Executor>
auto read(const Buffer& buffer, const Executor& executor)
{
    using Backend = libewald::detail::ExecutionStorage<Executor>;
    std::vector<typename Buffer::value_type> result(buffer.size());
    if constexpr (requires { buffer.download_async(std::span(result), executor); })
    {
        typename Backend::template HostBuffer<typename Buffer::value_type> host(buffer.size());
        buffer.download_async({host.data(), host.size()}, executor);
        executor.synchronize();
        std::copy_n(host.data(), host.size(), result.data());
    }
    else
        std::copy(buffer.begin(), buffer.end(), result.begin());
    return result;
}

template <libewald::SumExecutionPolicy Executor>
void check(const Executor& executor)
{
    using Backend = libewald::detail::ExecutionStorage<Executor>;
    auto sums     = Backend::upload(std::vector<double>(14, -123.0), executor);
    // Seven rows span several GPU warps; uneven term counts exercise lane tails.
    for (const std::size_t terms : {0, 1, 37, 1031})
    {
        executor.reduce_sum(7, terms, SumTask{sums.data()});
        const auto values = read(sums, executor);
        for (std::size_t row = 0; row < 7; ++row)
        {
            CHECK(values[2 * row] == static_cast<double>(terms * (terms + 1) / 2));
            CHECK(values[2 * row + 1] == static_cast<double>((row + 1) * terms * (terms + 1) / 2));
        }
    }
    executor.reduce_sum(0, 3, SumTask{nullptr});
    executor.synchronize();
}
}  // namespace reduction_tests
