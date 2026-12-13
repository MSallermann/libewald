#ifndef LIBEWALD_C_KERNEL_OPTIONS_H
#define LIBEWALD_C_KERNEL_OPTIONS_H

/** @file c/kernels/options.h
 * @brief Common options for optional built-in kernel extensions.
 *
 * Include this header through a representation-specific header and link the
 * matching extension library. The core C ABI deliberately does not define
 * built-in kernel constructors.
 */

#include <libewald/c/api.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /** @brief Built-in kernel options, combined by bitwise OR. */
    typedef enum
    {
        EW_KERNEL_DEFAULT        = 0,
        EW_KERNEL_STRAIN         = 1,  ///< Append cell-deformation responses.
        EW_KERNEL_RAW_DERIVATIVE = 2,  ///< Multipoles only: omit the source sign (-1)^L.
        EW_KERNEL_ELECTRIC_FIELD = 4   ///< Multipoles only: negate derivatives; order must be >= 1.
    } ew_kernel_flags;

#ifdef __cplusplus
}
#endif

#endif
