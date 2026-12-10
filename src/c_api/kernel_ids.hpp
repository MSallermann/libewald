#pragma once

#include <concepts>
#include <cstddef>

namespace libewald::detail::c_api
{
// Keep this header lightweight: API and plan translation units need the ids
// and schema names, but do not need to parse any built-in kernel implementation.
#ifndef LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER
// Keep direct compilation of this internal header useful outside CMake builds.
#define LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER 4
#endif
#ifndef LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER
// Keep direct compilation of this internal header useful outside CMake builds.
#define LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER 1
#endif

/** @brief Internal ids shared by the C API dispatch implementations. */
inline constexpr unsigned    cartesian_multipole_kind        = 0;
inline constexpr unsigned    coulomb_kind                    = 1;
inline constexpr unsigned    yukawa_kind                     = 2;
inline constexpr unsigned    symmetric_multipole_kind        = 3;
inline constexpr unsigned    tesseral_multipole_kind         = 4;
inline constexpr std::size_t maximum_builtin_multipole_order = LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER;
inline constexpr std::size_t maximum_builtin_derivative_order =
    LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER;

template <class R>
const char* multipole_schema()
{
    return (std::same_as<R, float>) ? "libewald.multipole.f32.v1" : "libewald.multipole.f64.v1";
}

template <class R>
const char* yukawa_schema()
{
    return (std::same_as<R, float>) ? "libewald.yukawa.f32.v1" : "libewald.yukawa.f64.v1";
}
}  // namespace libewald::detail::c_api
