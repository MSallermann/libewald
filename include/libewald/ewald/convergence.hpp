#pragma once
/** @file ewald/convergence.hpp
 * @brief Optional empirical field-convergence utilities.
 *
 * This header is intentionally separate from ``ewald.hpp`` because convergence
 * estimates are a validation aid, not part of the evaluation hot path.
 */
#include <libewald/ewald/convergence/field.hpp>
