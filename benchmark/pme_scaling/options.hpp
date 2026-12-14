#pragma once
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>
namespace pme_scaling
{
struct Options
{
    bool                     accuracy = false;
    std::vector<std::size_t> counts{128, 512, 2048};
    std::vector<std::size_t> ranks{0, 1, 2, 3, 4, 5};
    std::size_t              threads = 4, warmups = 2, repeats = 7;
    std::string              backend   = "cpu";
    std::string              output    = "benchmark/results/pme_scaling.csv";
    std::size_t              particles = 0, mesh = 0;
    double                   length = 0;
};
inline constexpr double        alpha = 0.7, real_cutoff = 5, reciprocal_cutoff = 5, skin = 0.5;
inline constexpr std::size_t   spline_order = 6;
inline constexpr std::uint64_t seed         = 2026;
using Runner                                = void (*)(const Options&, std::ostream&);
void rank0(const Options&, std::ostream&);
void rank1(const Options&, std::ostream&);
void rank2(const Options&, std::ostream&);
void rank3(const Options&, std::ostream&);
void rank4(const Options&, std::ostream&);
void rank5(const Options&, std::ostream&);
}  // namespace pme_scaling
