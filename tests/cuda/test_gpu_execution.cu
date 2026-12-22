#include <array>
#include <cmath>
#include <cstdio>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <limits>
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

template <class Real>
struct VectorOperations
{
    libewald::Tensor<Real, 24>* output;
    LIBEWALD_HOST_DEVICE void   operator()(std::size_t) const
    {
        using namespace libewald;
        const Real                      a_storage[]{12, 0, -4, 0, 3};
        const Real                      b_storage[]{2, 0, -1, 0, 3};
        const TensorView<const Real, 3> a(a_storage + 4, {-2}), b(b_storage, {2});
        const auto                      cross      = tensor_cross(a, b);
        const auto                      sum        = tensor_add(a, b);
        const auto                      difference = tensor_subtract(a, b);
        const auto                      scaled     = tensor_scale(a, Real{-2});
        auto&                           result     = *output;
        for (std::size_t c = 0; c < 3; ++c)
        {
            result(c)     = cross(c);
            result(3 + c) = sum(c);
            result(6 + c) = difference(c);
            result(9 + c) = scaled(c);
        }
        result(12)   = tensor_dot(a, b);
        result(13)   = tensor_norm(a);
        result(14)   = tensor_all_finite(a);
        auto invalid = scaled;
        invalid(1)   = std::numeric_limits<Real>::quiet_NaN();
        result(15)   = tensor_all_finite(invalid);
        invalid(1)   = std::numeric_limits<Real>::infinity();
        result(16)   = tensor_all_finite(invalid);

        Real                     storage[14]{};
        TensorFieldView<Real, 3> field(storage + 3, 2, {-2, 5});
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t c = 0; c < 3; ++c) field(p, c) = Real(10 * p + c);
        translate(field, b);
        translate(TensorFieldView<Real, 3>(nullptr, 0), b);
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t c = 0; c < 3; ++c) result(17 + 3 * p + c) = field(p, c);
        result(23) = storage[0] == 0 && storage[2] == 0 && storage[4] == 0 && storage[5] == 0 &&
                     storage[7] == 0 && storage[9] == 0 && storage[10] == 0 && storage[12] == 0;
    }
};

template <class Real>
void vector_operations(const GpuExecutor& gpu)
{
    using Result = libewald::Tensor<Real, 24>;
    GpuBuffer<Result>     device(1, gpu);
    GpuHostBuffer<Result> actual(1);
    gpu.for_each(1, VectorOperations<Real>{device.data()});
    device.download_async({actual.data(), 1}, gpu);
    gpu.synchronize();
    const Real expected[]{0,  15, 5, 5, -5, 15, 1, -3, 9,  -6, 8,  -24,
                          46, 13, 1, 0, 0,  2,  0, 5,  12, 10, 15, 1};
    for (std::size_t c = 0; c < Result::size; ++c)
        require(actual.data()[0](c) == expected[c], "GPU vector operation mismatch");
}

void collectives(const GpuExecutor& gpu)
{
    using Algorithms = libewald::execution::Algorithms<GpuExecutor>;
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
            libewald::execution::dispatch_sum_partitions(
                gpu,
                [&](auto width)
                {
                    require(decltype(width)::value == static_cast<std::size_t>(native_width),
                            "Cooperative task partitions differ from the device lane width");
                });
            reductions<float>(gpu);
            reductions<double>(gpu);
            vector_operations<float>(gpu);
            vector_operations<double>(gpu);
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
