// Compile the extension boundary even when optional C/Python libraries are disabled.
// This catches changes to mandatory dispatch signatures and geometry conversions.
#include <libewald/c/export.hpp>
#include <libewald/detail/c_bridge/import.hpp>
#include <libewald/kernels/coulomb_potential.hpp>

using namespace libewald;
static_assert(!std::is_abstract_v<detail::c_api::ImportedKernel<float, OpenMPExecutor>>);
static_assert(!std::is_abstract_v<detail::c_api::ImportedKernel<double, OpenMPExecutor>>);
template class detail::c_api::ImportedKernel<float, OpenMPExecutor>;
template class detail::c_api::ImportedKernel<double, OpenMPExecutor>;
template struct c_api::detail::Export<CoulombPotentialKernel<float>, OpenMPExecutor>;
template struct c_api::detail::Export<CoulombPotentialKernel<double>, OpenMPExecutor>;
