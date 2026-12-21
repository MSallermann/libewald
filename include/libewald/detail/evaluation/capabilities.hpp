#pragma once
/** @file detail/evaluation/capabilities.hpp
 * @brief Optional reciprocal operations, separate from ordinary kernel stage dispatch.
 * Implementations opt in explicitly; bridges without these operations remain usable.
 */
#include <libewald/ewald/mesh/fft.hpp>
#include <memory>
#include <stdexcept>
#include <typeinfo>
namespace libewald::detail::evaluation
{
template <class Real, class Interpolation>
struct GeometryView;
template <class Real, class Executor, class Interpolation>
struct KernelInterface;
template <class Real, class Executor, class Interpolation>
struct ReciprocalCapabilities
{
    using G                           = GeometryView<Real, Interpolation>;
    virtual ~ReciprocalCapabilities() = default;
    /// Optional accumulation capability; ordinary evaluators need not implement it.
    virtual bool supports_reciprocal_accumulation() const noexcept { return false; }
    virtual Real potential_expansion_sign() const
    {
        throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    virtual std::unique_ptr<KernelInterface<Real, Executor, Interpolation>> prepare_factored(
        const G&, bool, const Executor&) const
    {
        throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    virtual void potential_modes(const G&,
                                 ComplexView<Real>,
                                 ComplexView<Real>,
                                 const Executor&) const
    {
        throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    virtual void expand_potential(const G&,
                                  ComplexView<Real>,
                                  ComplexView<Real>,
                                  const Executor&) const
    {
        throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    virtual const std::type_info& reciprocal_output_layout() const
    {
        throw std::invalid_argument("Kernel does not support reciprocal accumulation");
    }
};
}  // namespace libewald::detail::evaluation
