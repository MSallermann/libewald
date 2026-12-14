#pragma once
#include <algorithm>
#include <chrono>

#include "options.hpp"
namespace pme_scaling
{
struct Timing
{
    double median, minimum;
};
template <class Executor, class Function>
Timing measure(const Options& options, const Executor& executor, Function f)
{
    for (std::size_t i = 0; i < options.warmups; ++i) f();
    executor.synchronize();
    std::vector<double> samples(options.repeats);
    for (auto& sample : samples)
    {
        const auto start = std::chrono::steady_clock::now();
        f();
        executor.synchronize();
        sample = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    return {(samples[samples.size() / 2] + samples[(samples.size() - 1) / 2]) / 2, samples.front()};
}

}  // namespace pme_scaling
