#pragma once

/** @file ewald/reciprocal_strain_traits.hpp
 * @brief Spectrum representations used by global reciprocal-strain reductions.
 */

namespace libewald
{
/**
 * @brief Representations used by a global reciprocal-strain reduction.
 *
 * The ordinary field result of a kernel is also the target spectrum by default.  A
 * reciprocal energy contraction can choose a different target representation, however:
 * for example a tesseral source kernel may keep its ordinary field in packed Cartesian
 * form while its virial target spectrum is tesseral.  Specialize this trait for such a
 * kernel and provide a strain operator whose contraction accepts ``target_type``.
 *
 * ``source_type`` is listed explicitly as well so a specialized reduction has one place
 * to describe both Fourier spectra.  Existing kernels retain their current ABI and
 * behavior because all three aliases below default to the kernel's public types.
 */
template <class Kernel>
struct ReciprocalStrainTraits
{
    using source_type  = typename Kernel::source_type;
    using target_type  = typename Kernel::result_type;
    using weights_type = target_type;
};
}  // namespace libewald
