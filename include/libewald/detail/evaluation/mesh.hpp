#pragma once
/** @file detail/evaluation/mesh.hpp
 * @brief Shared FFT plans and independent mutable FFT storage.
 */
#include <libewald/detail/evaluation/fft_workspace.hpp>
#include <libewald/ewald/evaluation/config.hpp>
namespace libewald::detail::evaluation
{
template <class Backend, class Executor>
struct Mesh
{
    Backend                     backend;
    typename Backend::plan_type forward, backward;
    Mesh(GridShape grid, std::size_t sources, std::size_t results, Backend b, const Executor& e)
        : backend(std::move(b)),
          forward(backend.make_plan(grid, sources, FftDirection::forward, e)),
          backward(backend.make_plan(grid, results, FftDirection::backward, e))
    {
    }
    FftTransform transform() const
    {
        if constexpr (requires { forward.transform(); })
            return forward.transform();
        else
            return FftTransform::complex;
    }
    void validate(const Executor& e) const
    {
        forward.validate(e);
        backward.validate(e);
    }
};
template <class Executor>
struct Mesh<NoFft, Executor>
{
};
template <class Backend, class Executor>
struct MeshWork : libewald::detail::FftWorkspace<Backend, Executor>
{
    MeshWork(const Mesh<Backend, Executor>& m, const Executor& e)
        : libewald::detail::FftWorkspace<Backend, Executor>(m.backend, m.forward, m.backward, e)
    {
    }
};
template <class Executor>
struct MeshWork<NoFft, Executor>
{
};
}  // namespace libewald::detail::evaluation
