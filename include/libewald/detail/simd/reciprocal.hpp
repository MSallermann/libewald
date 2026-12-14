#pragma once

#include <libewald/core/reciprocal_batch.hpp>
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <libewald/detail/simd/batch.hpp>
#include <vector>

namespace libewald::detail::simd
{
// Only the mode dimension is vectorized. Source/field tensor components remain
// ordinary scalars; preparation transposes coefficients once for repeated use.
template <class Source, class Result>
class SeparableReciprocalBatch
{
    using Real = typename Source::value_type;
    using Tag  = hn::CappedTag<Real, 64 / sizeof(Real)>;
    std::size_t       count_;
    std::vector<Real> source_, real_, imaginary_, active_;

    // Fixed two-axis component access keeps address arithmetic inside the SIMD
    // loop. General TensorFieldView indexing may otherwise be outlined by the
    // compiler. Signed offsets preserve negative mode and component strides.
    template <class View>
    HWY_INLINE static decltype(auto) element(View        view,
                                             std::size_t mode,
                                             std::size_t part,
                                             std::size_t component)
    {
        const auto& strides = view.strides();
        return view.data()[static_cast<std::ptrdiff_t>(mode) * strides[0] +
                           static_cast<std::ptrdiff_t>(part) * strides[1] +
                           static_cast<std::ptrdiff_t>(component) * strides[2]];
    }

    template <class View>
    HWY_INLINE static auto load(
        Tag d, View view, std::size_t mode, std::size_t part, std::size_t component)
    {
        const auto* p = &element(view, mode, part, component);
        if (view.strides()[0] == 1) return hn::LoadU(d, p);
        // FFT grids have interleaved complex values (stride two). General
        // strided views use a small scalar-backed gather, including negative strides.
        if (view.strides()[0] == 2 && view.strides()[1] == 1)
        {
            hn::Vec<Tag> a, b;
            // Start at the real part so the last imaginary lane stays in bounds.
            hn::LoadInterleaved2(d, &element(view, mode, 0, component), a, b);
            return part == 0 ? a : b;
        }
        std::array<Real, hn::MaxLanes(Tag{})> values;
        for (std::size_t lane = 0; lane < hn::Lanes(d); ++lane)
            values[lane] = element(view, mode + lane, part, component);
        return hn::LoadU(d, values.data());
    }

    template <class View>
    HWY_INLINE static void store(Tag          d,
                                 View         view,
                                 std::size_t  mode,
                                 std::size_t  component,
                                 hn::Vec<Tag> real,
                                 hn::Vec<Tag> imaginary)
    {
        if (view.strides()[0] == 2 && view.strides()[1] == 1)
        {
            hn::StoreInterleaved2(real, imaginary, d, &element(view, mode, 0, component));
        }
        else if (view.strides()[0] == 1)
        {
            hn::StoreU(real, d, &element(view, mode, 0, component));
            hn::StoreU(imaginary, d, &element(view, mode, 1, component));
        }
        else
        {
            std::array<Real, hn::MaxLanes(Tag{})> r, i;
            hn::StoreU(real, d, r.data());
            hn::StoreU(imaginary, d, i.data());
            for (std::size_t lane = 0; lane < hn::Lanes(d); ++lane)
            {
                element(view, mode + lane, 0, component) = r[lane];
                element(view, mode + lane, 1, component) = i[lane];
            }
        }
    }

   public:
    template <class Operator>
    SeparableReciprocalBatch(std::span<const Operator> operators, std::span<const Real> scales)
        : count_(operators.size()),
          source_(count_ * Source::size),
          real_(count_ * Result::size),
          imaginary_(count_ * Result::size),
          active_(count_)
    {
        assert(scales.size() == count_);
        for (std::size_t mode = 0; mode < count_; ++mode)
        {
            if (scales[mode] == Real(0)) continue;
            active_[mode] = Real(1);
            for (std::size_t c = 0; c < Source::size; ++c)
                source_[c * count_ + mode] = operators[mode].source.data()[c];
            for (std::size_t c = 0; c < Result::size; ++c)
            {
                real_[c * count_ + mode] = scales[mode] * operators[mode].field.real.data()[c];
                imaginary_[c * count_ + mode] =
                    scales[mode] * operators[mode].field.imaginary.data()[c];
            }
        }
    }

    void apply(std::size_t                                  first,
               std::size_t                                  count,
               TensorFieldView<const Real, 2, Source::size> input,
               TensorFieldView<Real, 2, Result::size>       output) const
    {
        assert(input.size() == count_ && output.size() == count_);
        assert(first <= count_ && count <= count_ - first);
        const Tag  d;
        const auto width = hn::Lanes(d);
        const auto end   = first + count;
        auto       mode  = first;
        for (; end - mode >= width; mode += width)
        {
            const auto active = hn::Ne(hn::LoadU(d, active_.data() + mode), hn::Zero(d));
            if (hn::AllFalse(d, active))
            {
                for (std::size_t c = 0; c < Result::size; ++c)
                    store(d, output, mode, c, hn::Zero(d), hn::Zero(d));
                continue;
            }
            auto pr = hn::Zero(d), pi = hn::Zero(d);
            for (std::size_t c = 0; c < Source::size; ++c)
            {
                const auto coefficient = hn::LoadU(d, source_.data() + c * count_ + mode);
                const auto r           = hn::IfThenElseZero(active, load(d, input, mode, 0, c));
                const auto i           = hn::IfThenElseZero(active, load(d, input, mode, 1, c));
                pr                     = hn::MulAdd(coefficient, r, pr);
                pi                     = hn::MulAdd(coefficient, i, pi);
            }
            for (std::size_t c = 0; c < Result::size; ++c)
            {
                const auto r = hn::LoadU(d, real_.data() + c * count_ + mode);
                const auto i = hn::LoadU(d, imaginary_.data() + c * count_ + mode);
                store(d,
                      output,
                      mode,
                      c,
                      hn::Sub(hn::Mul(r, pr), hn::Mul(i, pi)),
                      hn::Add(hn::Mul(r, pi), hn::Mul(i, pr)));
            }
        }
        for (; mode < end; ++mode)
        {
            Real pr{}, pi{};
            if (active_[mode] != Real(0))
                for (std::size_t c = 0; c < Source::size; ++c)
                {
                    pr += source_[c * count_ + mode] * element(input, mode, 0, c);
                    pi += source_[c * count_ + mode] * element(input, mode, 1, c);
                }
            for (std::size_t c = 0; c < Result::size; ++c)
            {
                const auto r = real_[c * count_ + mode], i = imaginary_[c * count_ + mode];
                element(output, mode, 0, c) = r * pr - i * pi;
                element(output, mode, 1, c) = r * pi + i * pr;
            }
        }
    }
};

template <class Source, class Result>
struct SeparableReciprocalOperator : libewald::detail::SeparableReciprocalOperator<Source, Result>
{
    using source_type = Source;
    using result_type = Result;
    using Base        = libewald::detail::SeparableReciprocalOperator<Source, Result>;
    explicit SeparableReciprocalOperator(Base value) : Base(std::move(value)) {}

    // Preserve this backend when a bundle expands the field factors. The source
    // projection is unchanged and remains shared by every derivative order.
    template <class Field>
    auto with_field(SplitComplexOperator<Field> field) const
    {
        return SeparableReciprocalOperator<Source, Field>({this->source, std::move(field)});
    }
    static auto prepare_batch(std::span<const SeparableReciprocalOperator> operators,
                              std::span<const typename Source::value_type> scales)
    {
        return SeparableReciprocalBatch<Source, Result>(operators, scales);
    }
};
}  // namespace libewald::detail::simd
