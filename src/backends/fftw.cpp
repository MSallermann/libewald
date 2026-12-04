#include <fftw3.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <libewald/backends/fftw.hpp>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

namespace libewald
{
namespace
{
std::mutex& fftw_planner_mutex()
{
    static std::mutex mutex;
    return mutex;
}

// FFTW exposes independent float/double APIs. Keep precision dispatch inside
// the adapter so mesh algorithms only depend on the typed buffer contract.
template <class Real>
struct FftwApi;
template <>
struct FftwApi<float>
{
    using plan_type                          = fftwf_plan;
    using complex_type                       = fftwf_complex;
    static constexpr auto initialize_threads = fftwf_init_threads;
    static constexpr auto plan_with_threads  = fftwf_plan_with_nthreads;
    static constexpr auto allocate           = fftwf_alloc_complex;
    static constexpr auto free               = fftwf_free;
    static constexpr auto plan_many          = fftwf_plan_many_dft;
    static constexpr auto destroy            = fftwf_destroy_plan;
    static constexpr auto execute            = fftwf_execute_dft;
};
template <>
struct FftwApi<double>
{
    using plan_type                          = fftw_plan;
    using complex_type                       = fftw_complex;
    static constexpr auto initialize_threads = fftw_init_threads;
    static constexpr auto plan_with_threads  = fftw_plan_with_nthreads;
    static constexpr auto allocate           = fftw_alloc_complex;
    static constexpr auto free               = fftw_free;
    static constexpr auto plan_many          = fftw_plan_many_dft;
    static constexpr auto destroy            = fftw_destroy_plan;
    static constexpr auto execute            = fftw_execute_dft;
};

template <std::floating_point Real>
void initialize_fftw_threads()
{
    static std::once_flag initialization_flag;
    std::call_once(
        initialization_flag,
        []
        {
            if (FftwApi<Real>::initialize_threads() == 0)
                throw std::runtime_error("FFTW could not initialize its threading support");
        });
}

template <std::floating_point Real>
auto as_fftw_plan(void* plan) noexcept
{
    return static_cast<typename FftwApi<Real>::plan_type>(plan);
}

template <std::floating_point Real>
auto as_fftw_complex(Real* data) noexcept
{
    return reinterpret_cast<typename FftwApi<Real>::complex_type*>(data);
}

}  // namespace

template <std::floating_point Real>
FftwBackend<Real>::FftwBackend(std::size_t thread_count) : thread_count_(thread_count)
{
    if (thread_count_ == 0 || thread_count_ > static_cast<std::size_t>(INT_MAX))
    {
        throw std::invalid_argument("FFTW thread count must be between 1 and INT_MAX");
    }
}

template <std::floating_point Real>
FftwBackend<Real>::ComplexBuffer::ComplexBuffer(std::size_t complex_value_count)
    : data_(reinterpret_cast<Real*>(FftwApi<Real>::allocate(complex_value_count))),
      size_(complex_value_count)
{
    if (complex_value_count != 0 && data_ == nullptr)
    {
        throw std::bad_alloc();
    }
    clear();
}

template <std::floating_point Real>
FftwBackend<Real>::ComplexBuffer::~ComplexBuffer()
{
    FftwApi<Real>::free(data_);
}

template <std::floating_point Real>
FftwBackend<Real>::ComplexBuffer::ComplexBuffer(ComplexBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
{
}

template <std::floating_point Real>
typename FftwBackend<Real>::ComplexBuffer& FftwBackend<Real>::ComplexBuffer::operator=(
    ComplexBuffer&& other) noexcept
{
    if (this != &other)
    {
        FftwApi<Real>::free(data_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

template <std::floating_point Real>
void FftwBackend<Real>::ComplexBuffer::clear() noexcept
{
    std::fill_n(data_, 2 * size_, 0.0);
}

template <std::floating_point Real>
Real& FftwBackend<Real>::ComplexBuffer::real(std::size_t index) noexcept
{
    assert(index < size_);
    return data_[2 * index];
}

template <std::floating_point Real>
const Real& FftwBackend<Real>::ComplexBuffer::real(std::size_t index) const noexcept
{
    assert(index < size_);
    return data_[2 * index];
}

template <std::floating_point Real>
Real& FftwBackend<Real>::ComplexBuffer::imaginary(std::size_t index) noexcept
{
    assert(index < size_);
    return data_[2 * index + 1];
}

template <std::floating_point Real>
const Real& FftwBackend<Real>::ComplexBuffer::imaginary(std::size_t index) const noexcept
{
    assert(index < size_);
    return data_[2 * index + 1];
}

template <std::floating_point Real>
FftwBackend<Real>::Plan::Plan(GridShape    shape,
                              std::size_t  batch_size,
                              FftDirection direction,
                              std::size_t  thread_count)
    : shape_(shape),
      batch_size_(batch_size),
      point_count_(shape.point_count()),
      thread_count_(thread_count)
{
    if (batch_size_ == 0)
    {
        throw std::invalid_argument("FFT batch size must be positive");
    }
    if (thread_count_ == 0)
    {
        throw std::invalid_argument("FFTW thread count must be positive");
    }
    if (shape_.x > INT_MAX || shape_.y > INT_MAX || shape_.z > INT_MAX || point_count_ > INT_MAX ||
        batch_size_ > INT_MAX || thread_count_ > INT_MAX)
    {
        throw std::length_error("FFT dimensions exceed the FFTW integer interface");
    }
    if (point_count_ > std::numeric_limits<std::size_t>::max() / batch_size_)
    {
        throw std::length_error("FFT batch storage exceeds size_t");
    }

    ComplexBuffer planning_buffer(required_buffer_size());
    const int     dimensions[3]{
        static_cast<int>(shape_.x),
        static_cast<int>(shape_.y),
        static_cast<int>(shape_.z),
    };
    const int sign = direction == FftDirection::forward ? FFTW_FORWARD : FFTW_BACKWARD;

    // FFTW planner state is process-global. Serializing plan construction and
    // destruction lets independent libewald plans be prepared safely.
    const std::lock_guard lock(fftw_planner_mutex());
    initialize_fftw_threads<Real>();
    FftwApi<Real>::plan_with_threads(static_cast<int>(thread_count_));
    plan_ = FftwApi<Real>::plan_many(3,
                                     dimensions,
                                     static_cast<int>(batch_size_),
                                     as_fftw_complex(planning_buffer.data_),
                                     nullptr,
                                     1,
                                     static_cast<int>(point_count_),
                                     as_fftw_complex(planning_buffer.data_),
                                     nullptr,
                                     1,
                                     static_cast<int>(point_count_),
                                     sign,
                                     FFTW_ESTIMATE);
    if (plan_ == nullptr)
    {
        throw std::runtime_error("FFTW could not create a three-dimensional plan");
    }
}

template <std::floating_point Real>
FftwBackend<Real>::Plan::~Plan()
{
    if (plan_ != nullptr)
    {
        const std::lock_guard lock(fftw_planner_mutex());
        FftwApi<Real>::destroy(as_fftw_plan<Real>(plan_));
    }
}

template <std::floating_point Real>
FftwBackend<Real>::Plan::Plan(Plan&& other) noexcept
    : shape_(other.shape_),
      batch_size_(std::exchange(other.batch_size_, 0)),
      point_count_(std::exchange(other.point_count_, 0)),
      thread_count_(std::exchange(other.thread_count_, 1)),
      plan_(std::exchange(other.plan_, nullptr))
{
}

template <std::floating_point Real>
typename FftwBackend<Real>::Plan& FftwBackend<Real>::Plan::operator=(Plan&& other) noexcept
{
    if (this != &other)
    {
        if (plan_ != nullptr)
        {
            const std::lock_guard lock(fftw_planner_mutex());
            FftwApi<Real>::destroy(as_fftw_plan<Real>(plan_));
        }
        shape_        = other.shape_;
        batch_size_   = std::exchange(other.batch_size_, 0);
        point_count_  = std::exchange(other.point_count_, 0);
        thread_count_ = std::exchange(other.thread_count_, 1);
        plan_         = std::exchange(other.plan_, nullptr);
    }
    return *this;
}

template <std::floating_point Real>
void FftwBackend<Real>::Plan::execute(ComplexBuffer& buffer) const
{
    if (buffer.size() != required_buffer_size())
    {
        throw std::invalid_argument("FFT buffer size does not match the plan");
    }
    FftwApi<Real>::execute(
        as_fftw_plan<Real>(plan_), as_fftw_complex(buffer.data_), as_fftw_complex(buffer.data_));
}

template <std::floating_point Real>
typename FftwBackend<Real>::buffer_type FftwBackend<Real>::make_buffer(
    std::size_t complex_value_count) const
{
    return buffer_type(complex_value_count);
}

template <std::floating_point Real>
typename FftwBackend<Real>::plan_type FftwBackend<Real>::make_plan(GridShape    shape,
                                                                   std::size_t  batch_size,
                                                                   FftDirection direction) const
{
    return plan_type(shape, batch_size, direction, thread_count_);
}

template class FftwBackend<float>;
template class FftwBackend<double>;

}  // namespace libewald
