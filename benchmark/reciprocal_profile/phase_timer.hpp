#pragma once
#include <array>
#include <chrono>
#include <cstddef>

namespace pme_profile
{
using Clock = std::chrono::steady_clock;
enum class Phase : std::size_t
{
    assignment,
    forward_fft,
    modes,
    inverse_fft,
    interpolation,
    count
};
using Timings          = std::array<double, static_cast<std::size_t>(Phase::count)>;
inline Timings* active = nullptr;

template <class Function>
void measure(Phase phase, Function&& function)
{
    if (!active)
    {
        function();
        return;
    }
    const auto start = Clock::now();
    function();
    (*active)[static_cast<std::size_t>(phase)] +=
        std::chrono::duration<double>(Clock::now() - start).count();
}
}  // namespace pme_profile
