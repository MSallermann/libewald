#ifndef LIBEWALD_C_KERNEL_SCALAR_H
#define LIBEWALD_C_KERNEL_SCALAR_H

/** @file c/kernels/scalar.h
 * @brief Optional built-in scalar kernel extension interface.
 *
 * Link ``libewald_kernel_scalar`` when using these constructors.
 */

#include <libewald/c/kernels/options.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /** @brief Options accepted by the Coulomb potential extension. */
    typedef struct
    {
        uint32_t       abi_version;  ///< Set to EW_ABI_VERSION.
        size_t         struct_size;  ///< Set to sizeof(ew_coulomb_kernel_options).
        double         alpha;        ///< Positive Ewald splitting parameter.
        ew_scalar_type scalar_type;  ///< Kernel scalar precision.
        ew_backend     backend;      ///< OpenMP or CUDA execution backend.
        unsigned       flags;        ///< Combination of ew_kernel_flags values.
    } ew_coulomb_kernel_options;

    /** @brief Options accepted by the Yukawa potential extension. */
    typedef struct
    {
        uint32_t       abi_version;  ///< Set to EW_ABI_VERSION.
        size_t         struct_size;  ///< Set to sizeof(ew_yukawa_kernel_options).
        double         alpha;        ///< Positive Ewald splitting parameter.
        double         kappa;        ///< Positive screening parameter.
        ew_scalar_type scalar_type;  ///< Kernel scalar precision.
        ew_backend     backend;      ///< OpenMP or CUDA execution backend.
        unsigned       flags;        ///< Combination of ew_kernel_flags values.
    } ew_yukawa_kernel_options;

    /** @brief Create a zero-average Coulomb potential kernel. */
    ew_status ew_coulomb_create(const ew_coulomb_kernel_options* options, ew_kernel** result);
    /** @brief Create a screened Yukawa potential kernel. */
    ew_status ew_yukawa_create(const ew_yukawa_kernel_options* options, ew_kernel** result);

    /** @brief Create Yukawa zero-mode data. */
    ew_status ew_yukawa_context_create(ew_scalar_type precision,
                                       double         total_charge,
                                       double         volume,
                                       ew_context**   result);
    /** @brief Replace Yukawa zero-mode data without reallocating the context. */
    ew_status ew_yukawa_context_update(ew_context* context, double total_charge, double volume);

#ifdef __cplusplus
}
#endif

#endif
