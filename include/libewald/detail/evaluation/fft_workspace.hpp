#pragma once

#include <algorithm>
#include <cstddef>
#include <libewald/core/execution.hpp>
#include <libewald/detail/execution_storage.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <span>

namespace libewald::detail
{
/** @brief Internal reusable FFT buffers for the prepared PME workflow. */
template <class Backend, class Executor>
class FftWorkspace
{
    using Storage = ExecutionStorage<Executor>;

   public:
    using buffer_type = typename Backend::buffer_type;

    FftWorkspace(const Backend&                     backend,
                 const typename Backend::plan_type& forward,
                 const typename Backend::plan_type& backward,
                 const Executor&                    executor)
        : source_(backend.make_buffer(forward.required_buffer_size(), executor)),
          result_(backend.make_buffer(backward.required_buffer_size(), executor)),
          scratch_(Storage::template allocate<std::byte>(
              std::max(forward.workspace_size(), backward.workspace_size()), executor))
    {
    }

    void validate(const Executor& executor) const
    {
        source_.validate(executor);
        result_.validate(executor);
        Storage::validate(scratch_, executor);
    }

    [[nodiscard]] bool supports(const typename Backend::plan_type& forward,
                                const typename Backend::plan_type& backward) const noexcept
    {
        return source_.size() == forward.required_buffer_size() &&
               result_.size() == backward.required_buffer_size() &&
               scratch_.size() >= std::max(forward.workspace_size(), backward.workspace_size());
    }

    [[nodiscard]] buffer_type&         source_grid() noexcept { return source_; }
    [[nodiscard]] buffer_type&         result_grid() noexcept { return result_; }
    [[nodiscard]] std::span<std::byte> fft_scratch() noexcept
    {
        return {scratch_.data(), scratch_.size()};
    }

   private:
    buffer_type                                  source_, result_;
    typename Storage::template Buffer<std::byte> scratch_;
};
}  // namespace libewald::detail
