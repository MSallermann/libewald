#include <array>
#include <cmath>
#include <cstdio>
#include <libewald/core/tensor.hpp>
#include <stdexcept>
#include <vector>

#include "../common/gpu_backend.hpp"

using namespace test_support;
namespace
{
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}
void check(gpuError_t status)
{
    if (status != gpuSuccess) throw std::runtime_error(gpuGetErrorString(status));
}

// Nonmultiples of either native lane width exercise partial term loops and
// partial final blocks. Every lane still participates in each row's reduction.
template <class Real>
struct Sum
{
    using value_type = libewald::Tensor<Real, 3>;
    value_type*               output;
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        for (std::size_t c = 0; c < 3; ++c) value(c) += Real((row + term + c) % 13);
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        output[row] = value;
    }
};

template <class Real>
void reductions(const GpuExecutor& gpu)
{
    using Value                = typename Sum<Real>::value_type;
    constexpr std::size_t rows = 137;
    GpuBuffer<Value>      result(rows, gpu);
    GpuHostBuffer<Value>  actual(rows);
    for (std::size_t terms : {0, 1, 7, 31, 32, 33, 63, 64, 65, 257})
    {
        gpu.reduce_sum(rows, terms, Sum<Real>{result.data()});
        result.download_async({actual.data(), rows}, gpu);
        gpu.synchronize();
        for (std::size_t row = 0; row < rows; ++row)
        {
            Value     expected{};
            Sum<Real> task{nullptr};
            for (std::size_t term = 0; term < terms; ++term) task.accumulate(row, term, expected);
            for (std::size_t c = 0; c < 3; ++c)
                require(actual.data()[row](c) == expected(c),
                        "GPU native-width reduction mismatch");
        }
    }
    gpu.reduce_sum(0, 65, Sum<Real>{nullptr});
}

// Larger than both backends' inline argument budget. Read the far end of the
// capture too, so accidental truncation or a dangling host pointer is detected.
struct LargeTask
{
    using value_type = libewald::Tensor<double, 1>;
    std::array<double, 6000>  capture{};
    value_type*               output;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t row) const
    {
        output[row](0) = capture[0] + capture[5999] + double(row);
    }
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        value(0) += capture[0] + capture[5999] + double(row + term);
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        output[row] = value;
    }
};

void large_captures(const GpuExecutor& gpu)
{
    constexpr std::size_t                rows = 19, terms = 65;
    GpuBuffer<LargeTask::value_type>     result(rows, gpu);
    GpuHostBuffer<LargeTask::value_type> actual(rows);
    LargeTask                            task{};
    task.capture[0]    = 2.;
    task.capture[5999] = 3.;
    task.output        = result.data();
    gpu.for_each(rows, task);
    result.download_async({actual.data(), rows}, gpu);
    gpu.synchronize();
    for (std::size_t i = 0; i < rows; ++i)
        require(actual.data()[i](0) == 5. + i, "GPU indirect callback mismatch");
    gpu.reduce_sum(rows, terms, task);
    result.download_async({actual.data(), rows}, gpu);
    gpu.synchronize();
    for (std::size_t i = 0; i < rows; ++i)
        require(actual.data()[i](0) == terms * (5. + i) + terms * (terms - 1) / 2,
                "GPU indirect reduction mismatch");
}

void collectives(const GpuExecutor& gpu)
{
    using Algorithms = libewald::detail::ExecutionAlgorithms<GpuExecutor>;
    for (std::size_t count : {0, 1, 65, 257})
    {
        std::vector<std::size_t> values(count);
        for (std::size_t i = 0; i < count; ++i) values[i] = i % 4;
        GpuBuffer<std::size_t> counts(std::span<const std::size_t>(values), gpu),
            offsets(count + 1, gpu);
        GpuHostBuffer<std::size_t> actual(count + 1);
        const auto                 total = Algorithms::scan(counts, offsets, gpu);
        offsets.download_async({actual.data(), count + 1}, gpu);
        gpu.synchronize();
        std::size_t prefix = 0;
        for (std::size_t i = 0; i <= count; ++i)
        {
            require(actual.data()[i] == prefix, "GPU scan mismatch");
            if (i < count) prefix += values[i];
        }
        require(total == prefix, "GPU scan total mismatch");
        typename Algorithms::MovementCheck movement(count, gpu);
        require(!Algorithms::any_flag(movement, gpu), "GPU empty flags mismatch");
        if (count)
        {
            GpuHostBuffer<unsigned> flags(count);
            flags.data()[count - 1] = 1;
            movement.flags.upload_async({flags.data(), count}, gpu);
            require(Algorithms::any_flag(movement, gpu), "GPU movement flag lost");
        }
    }
}
}  // namespace

int main()
{
    int count = 0;
    if (gpuGetDeviceCount(&count) != gpuSuccess || !count) return 77;
    try
    {
        gpuStream_t stream{};
        check(gpuStreamCreate(&stream));
        {
            const GpuExecutor gpu(0, stream);
            require(gpu.warp_size() == 32 || gpu.warp_size() == 64, "Unexpected native lane width");
            int native_width = 0;
            check(gpuDeviceGetAttribute(&native_width, gpuWarpSizeAttribute, gpu.device()));
            require(gpu.warp_size() == static_cast<unsigned>(native_width),
                    "Executor lane width differs from the device");
            libewald::detail::dispatch_sum_partitions(
                gpu,
                [&](auto width)
                {
                    require(decltype(width)::value == static_cast<std::size_t>(native_width),
                            "Cooperative task partitions differ from the device lane width");
                });
            reductions<float>(gpu);
            reductions<double>(gpu);
            large_captures(gpu);
            collectives(gpu);
            GpuBuffer<double>     buffer(3, gpu);
            std::array<double, 3> pageable{};
            bool                  rejected = false;
            try
            {
                buffer.upload_async(pageable, gpu);
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            require(rejected, "GPU accepted pageable async upload");
            auto moved = std::move(buffer);
            require(buffer.size() == 0 && moved.size() == 3, "GPU buffer move mismatch");
            gpu.synchronize();
            std::printf("GPU execution tests passed (native lane width %u)\n", gpu.warp_size());
        }
        check(gpuStreamDestroy(stream));
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
