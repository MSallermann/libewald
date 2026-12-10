#pragma once

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/real_space.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <vector>

namespace neighbor_tests
{
template <class Buffer, class Executor>
auto read_buffer(const Buffer& buffer, const Executor& executor)
{
    std::vector<typename Buffer::value_type> result(buffer.size());
    if constexpr (requires { buffer.download_async(std::span(result), executor); })
    {
        using Backend = libewald::detail::ExecutionStorage<Executor>;
        typename Backend::template HostBuffer<typename Buffer::value_type> host(buffer.size());
        buffer.download_async({host.data(), host.size()}, executor);
        executor.synchronize();
        std::copy_n(host.data(), host.size(), result.data());
    }
    else
        std::copy(buffer.begin(), buffer.end(), result.begin());
    return result;
}

// A caller-owned provider is not required to be a built-in list type.
struct CustomNeighbors
{
    libewald::NeighborListView rows;
    LIBEWALD_HOST_DEVICE std::size_t particle_count() const { return rows.particle_count(); }
    LIBEWALD_HOST_DEVICE auto        neighbors(std::size_t i) const { return rows.neighbors(i); }
};

struct StoreRowCounts
{
    libewald::NeighborListView rows;
    std::size_t*               output;
    LIBEWALD_HOST_DEVICE void  operator()(std::size_t i) const
    {
        output[i] = rows.neighbors(i).size();
    }
};

template <class Real>
struct FillOutput
{
    libewald::TensorFieldView<Real> output;
    LIBEWALD_HOST_DEVICE void       operator()(std::size_t i) const { output(i) = Real{123}; }
};

// The entire prepared workflow below is identical for CPU and CUDA. Only buffer
// preparation/readback and the executor differ; no numerical branch is needed.
template <class Real, class Executor>
void check_workflow(const Executor& executor)
{
    using Backend = libewald::detail::ExecutionStorage<Executor>;
    libewald::Tensor<Real, 3, 3> lattice;
    lattice(0, 0) = Real{10};
    lattice(0, 1) = Real{3};
    lattice(1, 1) = Real{9};
    lattice(1, 2) = Real{2};
    lattice(2, 2) = Real{8};
    libewald::PeriodicCell cell(lattice);
    const Real             cutoff = Real{1.3}, skin = Real{0.4};
    std::vector<Real>      positions(12, Real{0});
    positions[0]  = Real{9.8};
    positions[3]  = Real{0.2};
    positions[6]  = Real{1.2};
    positions[9]  = Real{5};
    positions[10] = Real{5};
    positions[11] = Real{4};
    const std::vector<Real> charges{Real{1}, Real{-2}, Real{3}, Real{4}};
    auto                    position_storage = Backend::upload(positions, executor);
    auto                    source_storage   = Backend::upload(charges, executor);
    auto                    output_storage   = Backend::template allocate<Real>(4, executor);
    libewald::TensorFieldView<Real, 3>           r(position_storage.data(), 4);
    libewald::TensorFieldView<const Real>        q(source_storage.data(), 4);
    libewald::TensorFieldView<Real>              output(output_storage.data(), 4);
    const libewald::CoulombPotentialKernel<Real> kernel(Real{0.7});
    libewald::RealSpacePlan                      plan(cell, kernel, cutoff, executor);
    libewald::VerletNeighborList<Real, Executor> neighbors;
    CHECK(neighbors.needs_rebuild(cell, r, cutoff, executor));
    neighbors.rebuild(cell, r, cutoff, skin, executor);
    CHECK_FALSE(neighbors.needs_rebuild(cell, r, cutoff, executor));

    auto       row_counts = Backend::template allocate<std::size_t>(4, executor);
    const auto rows       = neighbors.view();
    auto*      row_output = row_counts.data();
    Backend::for_each(4, StoreRowCounts{rows, row_output}, executor);
    CHECK(read_buffer(row_counts, executor) == std::vector<std::size_t>{3, 3, 3, 1});

    const auto compare = [&]
    {
        plan.evaluate_into(r, q, output, neighbors.view(), executor);
        const auto filtered = read_buffer(output_storage, executor);
        plan.evaluate_into(r, q, output, libewald::AllPairsNeighborList(4), executor);
        const auto full = read_buffer(output_storage, executor);
        for (std::size_t i = 0; i < 4; ++i)
            CHECK(filtered[i] ==
                  Catch::Approx(full[i]).margin(std::same_as<Real, float> ? 2.e-5 : 1.e-12));
        return filtered;
    };
    const auto initial = compare();
    CHECK(initial[3] == Real{0});  // Isolated row contains only its excluded central self.

    // Independently specified CSR rows include the skin pair 0--2. The isolated
    // particle has an empty row; zero-candidate rows must overwrite old output.
    auto offsets = Backend::upload(std::vector<std::size_t>{0, 3, 6, 9, 9}, executor);
    auto indices = Backend::upload(std::vector<std::size_t>{0, 1, 2, 0, 1, 2, 0, 1, 2}, executor);
    CustomNeighbors external{libewald::NeighborListView(offsets.data(), indices.data(), 4)};
    Backend::for_each(4, FillOutput<Real>{output}, executor);
    plan.evaluate_into(r, q, output, external, executor);
    auto custom = read_buffer(output_storage, executor);
    for (std::size_t i = 0; i < 4; ++i)
        CHECK(custom[i] ==
              Catch::Approx(initial[i]).margin(std::same_as<Real, float> ? 2.e-5 : 1.e-12));
    CHECK_THROWS_AS(plan.evaluate_into(r, q, output, libewald::AllPairsNeighborList(3), executor),
                    std::invalid_argument);

    // Move the skin pair into the exact cutoff, while keeping motion < skin/2.
    // Wrap particle zero by one lattice vector without changing its location.
    positions[0] -= Real{10};
    positions[6] -= Real{0.15};
    auto moved       = Backend::upload(positions, executor);
    position_storage = std::move(moved);
    r                = libewald::TensorFieldView<Real, 3>(position_storage.data(), 4);
    CHECK_FALSE(neighbors.needs_rebuild(cell, r, cutoff, executor));
    const auto updated = compare();
    CHECK(std::abs(updated[0] - initial[0]) > Real{0.1});

    positions[6] -= Real{0.2};
    position_storage = Backend::upload(positions, executor);
    r                = libewald::TensorFieldView<Real, 3>(position_storage.data(), 4);
    CHECK(neighbors.needs_rebuild(cell, r, cutoff, executor));
    CHECK(neighbors.needs_rebuild(cell, r, cutoff + Real{0.1}, executor));
    CHECK(neighbors.needs_rebuild(
        cell, libewald::TensorFieldView<Real, 3>(r.data(), 3), cutoff, executor));
    neighbors.rebuild(cell, r, cutoff, skin, executor);
    CHECK_FALSE(neighbors.needs_rebuild(cell, r, cutoff, executor));
    compare();

    lattice(0, 0) += Real{0.1};
    libewald::PeriodicCell changed(lattice);
    CHECK(neighbors.needs_rebuild(changed, r, cutoff, executor));
    plan.update_cell(changed, executor);
    neighbors.rebuild(changed, r, cutoff, skin, executor);
    compare();

    CHECK_THROWS_AS(neighbors.rebuild(cell, r, cutoff, Real{-1}, executor), std::invalid_argument);
    CHECK_FALSE(neighbors.needs_rebuild(
        changed, r, cutoff, executor));  // Failed preparation preserves state.
    const libewald::TensorFieldView<Real, 3> empty_positions(nullptr, 0);
    const libewald::TensorFieldView<Real>    empty_values(nullptr, 0);
    neighbors.rebuild(changed, empty_positions, cutoff, skin, executor);
    CHECK_FALSE(neighbors.needs_rebuild(changed, empty_positions, cutoff, executor));
    plan.evaluate_into(empty_positions, empty_values, empty_values, neighbors.view(), executor);
    executor.synchronize();
}
}  // namespace neighbor_tests
