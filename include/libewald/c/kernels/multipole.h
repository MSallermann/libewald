#ifndef LIBEWALD_C_KERNEL_MULTIPOLE_H
#define LIBEWALD_C_KERNEL_MULTIPOLE_H

/** @file c/kernels/multipole.h
 * @brief Optional built-in multipole kernel extension interface.
 *
 * Link ``libewald_kernel_cartesian``, ``libewald_kernel_symmetric``, or
 * ``libewald_kernel_tesseral`` for the corresponding constructor.
 */

#include <libewald/c/kernels/options.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /** @brief Options accepted by built-in multipole representation extensions.
     * EW_KERNEL_RAW_DERIVATIVE omits the physical source factor (-1)^source_order.
     * Independently, EW_KERNEL_ELECTRIC_FIELD negates potential derivatives:
     * derivative_order 1 returns E and order 2 returns grad(E). Order 0 with this
     * flag returns EW_INVALID_ARGUMENT. Both flags propagate to bundles and strain
     * kernels without adding template instantiations or an output conversion pass.
     */
    typedef struct
    {
        uint32_t       abi_version;       ///< Set to EW_ABI_VERSION.
        size_t         struct_size;       ///< Set to sizeof(ew_multipole_kernel_options).
        double         alpha;             ///< Positive Ewald splitting parameter.
        unsigned       source_order;      ///< Multipole rank compiled by the extension.
        unsigned       derivative_order;  ///< Potential derivative order (0: scalar, 1: gradient).
        ew_scalar_type scalar_type;       ///< Kernel scalar precision.
        ew_backend     backend;           ///< OpenMP or CUDA execution backend.
        unsigned       flags;             ///< Combination of ew_kernel_flags values.
    } ew_multipole_kernel_options;

    /** @brief Create a full Cartesian multipole kernel. */
    ew_status ew_cartesian_multipole_create(const ew_multipole_kernel_options* options,
                                            ew_kernel**                        result);
    /** @brief Create a packed symmetric Cartesian multipole kernel.
     * Order zero has scalar shape (); D > 0 has shape (binomial(D + 2, 2)).
     * Strain appends (3, 3). With EW_KERNEL_ELECTRIC_FIELD, order one returns E directly.
     */
    ew_status ew_symmetric_multipole_create(const ew_multipole_kernel_options* options,
                                            ew_kernel**                        result);
    /** @brief Create a real tesseral source kernel with a symmetric Cartesian field.
     * Result layout is identical to ew_symmetric_multipole_create.
     */
    ew_status ew_tesseral_multipole_create(const ew_multipole_kernel_options* options,
                                           ew_kernel**                        result);

    /** @brief Create the shared multipole zero-mode context. */
    ew_status ew_multipole_context_create(ew_scalar_type precision,
                                          const double   total_dipole[3],
                                          double         volume,
                                          double         permittivity,
                                          ew_context**   result);
    /** @brief Replace multipole zero-mode data without reallocating the context. */
    ew_status ew_multipole_context_update(ew_context*  context,
                                          const double total_dipole[3],
                                          double       volume,
                                          double       permittivity);

#ifdef __cplusplus
}
#endif

#endif
