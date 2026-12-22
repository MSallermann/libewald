#pragma once

/**
 * @file ewald/convergence/field.hpp
 * @brief Empirical convergence estimates for field evaluations.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace libewald
{
namespace detail
{
template <class FirstField, class SecondField>
consteval bool same_field_shape()
{
    using first_type  = std::remove_cvref_t<FirstField>;
    using second_type = std::remove_cvref_t<SecondField>;
    if constexpr (first_type::rank != second_type::rank ||
                  !std::same_as<typename first_type::value_type, typename second_type::value_type>)
    {
        return false;
    }
    else
    {
        for (std::size_t axis = 0; axis < first_type::rank; ++axis)
        {
            if (first_type::extents[axis] != second_type::extents[axis])
            {
                return false;
            }
        }
        return true;
    }
}

template <TensorFieldArgument FirstField, TensorFieldArgument SecondField>
    requires(same_field_shape<FirstField, SecondField>())
double field_difference_rms(const FirstField& first, const SecondField& second)
{
    using first_type  = std::remove_cvref_t<FirstField>;
    using second_type = std::remove_cvref_t<SecondField>;
    static_assert(std::floating_point<typename first_type::value_type>,
                  "Field convergence requires floating-point fields");
    if (first.size() != second.size())
    {
        throw std::invalid_argument("Fields being compared must have the same size");
    }
    if (first.empty())
    {
        return 0.0;
    }

    const auto  first_offsets  = logical_offsets<0, first_type::rank>(first[0]);
    const auto  second_offsets = logical_offsets<0, second_type::rank>(second[0]);
    long double sum_squared    = 0.0L;
    for (std::size_t particle = 0; particle < first.size(); ++particle)
    {
        const auto first_value  = first[particle];
        const auto second_value = second[particle];
        for (std::size_t component = 0; component < first_type::tensor_size; ++component)
        {
            const double difference =
                static_cast<double>(first_value.data()[first_offsets[component]]) -
                static_cast<double>(second_value.data()[second_offsets[component]]);
            if (!std::isfinite(difference))
            {
                throw std::runtime_error("Field convergence encountered a non-finite value");
            }
            sum_squared += static_cast<long double>(difference) * difference;
        }
    }
    const auto component_count = first.size() * first_type::tensor_size;
    return static_cast<double>(std::sqrt(sum_squared / static_cast<long double>(component_count)));
}

template <TensorFieldArgument FirstField, TensorFieldArgument SecondField>
    requires(same_field_shape<FirstField, SecondField>())
double field_difference_maximum(const FirstField& first, const SecondField& second)
{
    using first_type  = std::remove_cvref_t<FirstField>;
    using second_type = std::remove_cvref_t<SecondField>;
    static_assert(std::floating_point<typename first_type::value_type>,
                  "Field convergence requires floating-point fields");
    if (first.size() != second.size())
    {
        throw std::invalid_argument("Fields being compared must have the same size");
    }
    if (first.empty())
    {
        return 0.0;
    }

    const auto first_offsets  = logical_offsets<0, first_type::rank>(first[0]);
    const auto second_offsets = logical_offsets<0, second_type::rank>(second[0]);
    double     maximum        = 0.0;
    for (std::size_t particle = 0; particle < first.size(); ++particle)
    {
        const auto first_value  = first[particle];
        const auto second_value = second[particle];
        for (std::size_t component = 0; component < first_type::tensor_size; ++component)
        {
            const double difference =
                static_cast<double>(first_value.data()[first_offsets[component]]) -
                static_cast<double>(second_value.data()[second_offsets[component]]);
            if (!std::isfinite(difference))
            {
                throw std::runtime_error("Field convergence encountered a non-finite value");
            }
            maximum = std::max(maximum, std::abs(difference));
        }
    }
    return maximum;
}
}  // namespace detail

/** @brief RMS norm of the component-wise difference between two fields. */
struct FieldRmsDifference
{
    /// @brief Return the RMS component-wise difference between two fields.
    template <libewald::detail::TensorFieldArgument FirstField,
              libewald::detail::TensorFieldArgument SecondField>
        requires(libewald::detail::same_field_shape<FirstField, SecondField>())
    [[nodiscard]] double operator()(const FirstField& first, const SecondField& second) const
    {
        return libewald::detail::field_difference_rms(first, second);
    }
};

/** @brief Maximum absolute component difference between two fields. */
struct FieldMaximumDifference
{
    /// @brief Return the maximum absolute component difference between two fields.
    template <libewald::detail::TensorFieldArgument FirstField,
              libewald::detail::TensorFieldArgument SecondField>
        requires(libewald::detail::same_field_shape<FirstField, SecondField>())
    [[nodiscard]] double operator()(const FirstField& first, const SecondField& second) const
    {
        return libewald::detail::field_difference_maximum(first, second);
    }
};

/**
 * @brief Empirical convergence information from three field evaluations.
 *
 * ``coarse_to_medium`` and ``medium_to_fine`` are measured with the selected
 * field-difference norm. If the differences form a geometric sequence with a
 * ratio below one, ``fine_error`` estimates the remaining error in the finest
 * field. The estimate is empirical and is not a rigorous bound.
 */
struct FieldConvergenceEstimate
{
    double coarse_to_medium;  ///< Difference between the first two fields.
    double medium_to_fine;    ///< Difference between the last two fields.
    double ratio;             ///< Observed ratio ``medium_to_fine / coarse_to_medium``.
    double fine_error;        ///< Estimated error remaining in the finest field.

    /// @brief Return whether the observed differences support a converged tail.
    [[nodiscard]] bool converged() const noexcept { return ratio >= 0.0 && ratio < 1.0; }
};

namespace detail
{
template <class Evaluate, class Settings>
concept FieldEvaluator =
    requires(Evaluate& evaluate, const Settings& settings) { evaluate(settings); };
}  // namespace detail

/**
 * @brief Estimate the remaining field error from three refinement levels.
 * @tparam Settings Type describing one Ewald parameter set.
 * @tparam Evaluate Callable returning an owning tensor field for one setting.
 * @tparam DifferenceNorm Callable that measures the difference between fields.
 * @param settings Coarse, medium, and fine settings in that order.
 * @param evaluate Field evaluator called once for each setting.
 * @param difference_norm Norm used to compare two field results.
 * @return Measured differences, convergence ratio, and estimated fine-level error.
 * @throws std::runtime_error If the evaluator returns incompatible fields or
 * the observed sequence does not have a finite difference ratio.
 *
 * The remaining error estimate assumes a geometric error tail. With
 * ``d1 = ||F_medium - F_coarse||`` and
 * ``d2 = ||F_fine - F_medium||``, the observed ratio is ``r = d2 / d1`` and
 * the estimated error of the fine field is ``d2 * r / (1 - r)``. A ratio of
 * one or greater is reported as an unconverged sequence with infinite error.
 */
template <class Settings, class Evaluate, class DifferenceNorm = FieldRmsDifference>
    requires libewald::detail::FieldEvaluator<Evaluate, Settings>
[[nodiscard]] FieldConvergenceEstimate estimate_field_convergence(
    const std::array<Settings, 3>& settings,
    Evaluate&&                     evaluate,
    DifferenceNorm                 difference_norm = {})
{
    auto coarse = evaluate(settings[0]);
    auto medium = evaluate(settings[1]);
    auto fine   = evaluate(settings[2]);

    const double coarse_to_medium = difference_norm(coarse, medium);
    const double medium_to_fine   = difference_norm(medium, fine);
    if (!std::isfinite(coarse_to_medium) || coarse_to_medium < 0.0 ||
        !std::isfinite(medium_to_fine) || medium_to_fine < 0.0)
    {
        throw std::runtime_error("Field difference norm returned an invalid value");
    }

    if (coarse_to_medium == 0.0)
    {
        if (medium_to_fine == 0.0)
        {
            return {
                .coarse_to_medium = 0.0,
                .medium_to_fine   = 0.0,
                .ratio            = 0.0,
                .fine_error       = 0.0,
            };
        }
        return {
            .coarse_to_medium = 0.0,
            .medium_to_fine   = medium_to_fine,
            .ratio            = std::numeric_limits<double>::infinity(),
            .fine_error       = std::numeric_limits<double>::infinity(),
        };
    }

    const double ratio = medium_to_fine / coarse_to_medium;
    if (!std::isfinite(ratio) || ratio >= 1.0)
    {
        return {
            .coarse_to_medium = coarse_to_medium,
            .medium_to_fine   = medium_to_fine,
            .ratio            = ratio,
            .fine_error       = std::numeric_limits<double>::infinity(),
        };
    }
    return {
        .coarse_to_medium = coarse_to_medium,
        .medium_to_fine   = medium_to_fine,
        .ratio            = ratio,
        .fine_error       = medium_to_fine * ratio / (1.0 - ratio),
    };
}

}  // namespace libewald
