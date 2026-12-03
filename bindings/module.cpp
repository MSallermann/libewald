#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/ewald.hpp>
#include <libewald/kernels/coulomb_field.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/quadrupole_field.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/tensor.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace
{
py::buffer_info checked_buffer(const py::buffer& values, std::string_view argument_name)
{
    auto info = values.request();
    if (!info.item_type_is_equivalent_to<double>())
    {
        throw py::type_error(std::string(argument_name) + " must expose a native float64 buffer");
    }
    if (info.ptr != nullptr && reinterpret_cast<std::uintptr_t>(info.ptr) % alignof(double) != 0)
    {
        throw py::value_error(std::string(argument_name) +
                              " must expose storage aligned for float64");
    }
    return info;
}

std::ptrdiff_t element_stride(py::ssize_t byte_stride, std::string_view argument_name)
{
    constexpr auto element_size = static_cast<py::ssize_t>(sizeof(double));
    if (byte_stride % element_size != 0)
    {
        throw py::value_error(std::string(argument_name) +
                              " has a byte stride that is incompatible with float64");
    }
    return static_cast<std::ptrdiff_t>(byte_stride / element_size);
}

libewald::Tensor<double, 3> vector_from_buffer(const py::buffer& values,
                                               std::string_view  argument_name)
{
    const auto info = checked_buffer(values, argument_name);
    if (info.ndim != 1 || info.shape[0] != 3)
    {
        throw py::value_error(std::string(argument_name) + " must have shape (3,)");
    }

    const auto                  stride = element_stride(info.strides[0], argument_name);
    const auto*                 data   = static_cast<const double*>(info.ptr);
    libewald::Tensor<double, 3> result;
    for (std::size_t component = 0; component < 3; ++component)
    {
        result(component) = data[static_cast<std::ptrdiff_t>(component) * stride];
    }
    return result;
}

libewald::PeriodicCell::matrix_type matrix_from_buffer(const py::buffer& values)
{
    const auto info = checked_buffer(values, "lattice");
    if (info.ndim != 2 || info.shape[0] != 3 || info.shape[1] != 3)
    {
        throw py::value_error("lattice must have shape (3, 3)");
    }

    const auto                          row_stride    = element_stride(info.strides[0], "lattice");
    const auto                          column_stride = element_stride(info.strides[1], "lattice");
    const auto*                         data          = static_cast<const double*>(info.ptr);
    libewald::PeriodicCell::matrix_type result;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result(row, column) = data[static_cast<std::ptrdiff_t>(row) * row_stride +
                                       static_cast<std::ptrdiff_t>(column) * column_stride];
        }
    }
    return result;
}

libewald::TensorView<double, 3, 3> matrix_view_from_info(const py::buffer_info& info,
                                                         std::string_view       argument_name)
{
    if (info.ndim != 2 || info.shape[0] != 3 || info.shape[1] != 3)
    {
        throw py::value_error(std::string(argument_name) + " must have shape (3, 3)");
    }
    return {static_cast<double*>(info.ptr),
            {element_stride(info.strides[0], argument_name),
             element_stride(info.strides[1], argument_name)}};
}

py::array_t<double> vector_to_numpy(const libewald::Tensor<double, 3>& values)
{
    py::array_t<double> result(3);
    auto                output = result.mutable_unchecked<1>();
    for (py::ssize_t component = 0; component < 3; ++component)
    {
        output(component) = values(static_cast<std::size_t>(component));
    }
    return result;
}

py::array_t<double> matrix_to_numpy(const libewald::PeriodicCell::matrix_type& values)
{
    py::array_t<double> result({3, 3});
    auto                output = result.mutable_unchecked<2>();
    for (py::ssize_t row = 0; row < 3; ++row)
    {
        for (py::ssize_t column = 0; column < 3; ++column)
        {
            output(row, column) =
                values(static_cast<std::size_t>(row), static_cast<std::size_t>(column));
        }
    }
    return result;
}

libewald::TensorFieldView<const double, 3> vector_field_from_buffer(const py::buffer_info& info,
                                                                    std::string_view argument_name)
{
    if (info.ndim != 2 || info.shape[1] != 3)
    {
        throw py::value_error(std::string(argument_name) + " must have shape (N, 3)");
    }

    return {static_cast<const double*>(info.ptr),
            static_cast<std::size_t>(info.shape[0]),
            {element_stride(info.strides[0], argument_name),
             element_stride(info.strides[1], argument_name)}};
}

libewald::TensorFieldView<const double, 3, 3> matrix_field_from_buffer(
    const py::buffer_info& info, std::string_view argument_name)
{
    if (info.ndim != 3 || info.shape[1] != 3 || info.shape[2] != 3)
    {
        throw py::value_error(std::string(argument_name) + " must have shape (N, 3, 3)");
    }

    return {static_cast<const double*>(info.ptr),
            static_cast<std::size_t>(info.shape[0]),
            {element_stride(info.strides[0], argument_name),
             element_stride(info.strides[1], argument_name),
             element_stride(info.strides[2], argument_name)}};
}

libewald::TensorFieldView<const double> scalar_field_from_buffer(const py::buffer_info& info,
                                                                 std::string_view argument_name)
{
    if (info.ndim != 1)
    {
        throw py::value_error(std::string(argument_name) + " must have shape (N,)");
    }

    return {static_cast<const double*>(info.ptr),
            static_cast<std::size_t>(info.shape[0]),
            {element_stride(info.strides[0], argument_name)}};
}

const libewald::VerletNeighborList* optional_neighbor_list(const py::object& value)
{
    if (value.is_none())
    {
        return nullptr;
    }
    return &value.cast<const libewald::VerletNeighborList&>();
}

template <class T, std::size_t... Extents>
auto field_view_from_info(const py::buffer_info& info, std::string_view argument_name)
    -> libewald::TensorFieldView<T, Extents...>
{
    constexpr std::size_t rank = sizeof...(Extents);
    if (info.ndim != static_cast<py::ssize_t>(rank + 1))
    {
        throw py::value_error(std::string(argument_name) + " has an invalid rank");
    }
    const std::array<std::size_t, rank> expected_shape{Extents...};
    for (std::size_t axis = 0; axis < rank; ++axis)
    {
        if (info.shape[static_cast<py::ssize_t>(axis + 1)] !=
            static_cast<py::ssize_t>(expected_shape[axis]))
        {
            throw py::value_error(std::string(argument_name) + " has an invalid tensor shape");
        }
    }

    typename libewald::TensorFieldView<T, Extents...>::strides_type strides{};
    strides[0] = element_stride(info.strides[0], argument_name);
    for (std::size_t axis = 0; axis < rank; ++axis)
    {
        strides[axis + 1] =
            element_stride(info.strides[static_cast<py::ssize_t>(axis + 1)], argument_name);
    }
    return {static_cast<T*>(info.ptr), static_cast<std::size_t>(info.shape[0]), strides};
}

template <class Tensor>
struct tensor_field_view_traits;

template <std::size_t... Extents>
struct tensor_field_view_traits<libewald::Tensor<double, Extents...>>
{
    using const_view   = libewald::TensorFieldView<const double, Extents...>;
    using mutable_view = libewald::TensorFieldView<double, Extents...>;

    static const_view from_const_info(const py::buffer_info& info, std::string_view argument_name)
    {
        return field_view_from_info<const double, Extents...>(info, argument_name);
    }

    static mutable_view from_mutable_info(const py::buffer_info& info,
                                          std::string_view       argument_name)
    {
        return field_view_from_info<double, Extents...>(info, argument_name);
    }
};

template <class Kernel>
auto context_from_object(const py::object& value) -> typename Kernel::zero_mode_context_type
{
    using context_type = typename Kernel::zero_mode_context_type;
    if constexpr (std::is_empty_v<context_type>)
    {
        static_cast<void>(value);
        return {};
    }
    else if (value.is_none())
    {
        // Multipole derivatives of positive order, and multipoles above
        // dipole order, have a mathematically zero boundary contribution.
        if constexpr (requires {
                          Kernel::multipole_order;
                          Kernel::derivative_order;
                      })
        {
            if constexpr (Kernel::derivative_order > 0 || Kernel::multipole_order > 1)
            {
                return {};
            }
        }
        throw py::value_error("zero_mode_context is required for this kernel");
    }
    else
    {
        return value.cast<const context_type&>();
    }
}

class PreparedEwald
{
    // The constructor selects a kernel-specific Model once; subsequent calls use
    // the erased interface while retaining the compiled EwaldPlan<Kernel>.
    struct Concept
    {
        virtual ~Concept()                                                   = default;
        virtual void evaluate(const py::buffer_info&              positions,
                              const py::buffer_info&              sources,
                              const py::buffer_info&              output,
                              const py::object&                   zero_mode_context,
                              const libewald::VerletNeighborList* neighbors) = 0;
        virtual void update_cell(const libewald::PeriodicCell& cell)         = 0;
    };

    template <class Kernel>
    class Model final : public Concept
    {
        using source_traits = tensor_field_view_traits<typename Kernel::source_type>;
        using result_traits = tensor_field_view_traits<typename Kernel::result_type>;

       public:
        Model(const libewald::PeriodicCell& cell,
              const Kernel&                 kernel,
              libewald::EwaldCutoffs        cutoffs,
              std::size_t                   particle_capacity,
              std::size_t                   thread_count)
            : plan_(cell, kernel, cutoffs),
              executor_(thread_count),
              workspace_(particle_capacity, executor_.concurrency())
        {
        }

        void evaluate(const py::buffer_info&              positions,
                      const py::buffer_info&              sources,
                      const py::buffer_info&              output,
                      const py::object&                   zero_mode_context,
                      const libewald::VerletNeighborList* neighbors) override
        {
            const auto position_field =
                field_view_from_info<const double, 3>(positions, "positions");
            const auto source_field = source_traits::from_const_info(sources, "sources");
            const auto result_field = result_traits::from_mutable_info(output, "out");
            const auto context      = context_from_object<Kernel>(zero_mode_context);
            const auto evaluate_with_neighbors =
                [&]<class NeighborList>(const NeighborList& candidate_neighbors)
            {
                libewald::evaluate_into(plan_,
                                        position_field,
                                        source_field,
                                        result_field,
                                        context,
                                        workspace_,
                                        candidate_neighbors,
                                        executor_);
            };
            py::gil_scoped_release release;
            if (neighbors != nullptr)
            {
                evaluate_with_neighbors(*neighbors);
            }
            else
            {
                evaluate_with_neighbors(libewald::AllPairsNeighborList(position_field.size()));
            }
        }

        void update_cell(const libewald::PeriodicCell& cell) override { plan_.update_cell(cell); }

       private:
        libewald::EwaldPlan<Kernel>      plan_;
        libewald::OpenMPExecutor         executor_;
        libewald::EwaldWorkspace<Kernel> workspace_;
    };

   public:
    template <class Kernel>
    PreparedEwald(const libewald::PeriodicCell& cell,
                  const Kernel&                 kernel,
                  libewald::EwaldCutoffs        cutoffs,
                  std::size_t                   particle_capacity,
                  std::size_t                   thread_count)
        : implementation_(std::make_unique<Model<Kernel>>(
              cell, kernel, cutoffs, particle_capacity, thread_count))
    {
    }

    void evaluate(const py::buffer& positions,
                  const py::buffer& sources,
                  const py::buffer& output,
                  const py::object& zero_mode_context,
                  const py::object& neighbor_list)
    {
        const auto position_info = checked_buffer(positions, "positions");
        const auto source_info   = checked_buffer(sources, "sources");
        const auto output_info   = checked_buffer(output, "out");
        if (output_info.readonly)
        {
            throw py::value_error("out must be writable");
        }
        implementation_->evaluate(position_info,
                                  source_info,
                                  output_info,
                                  zero_mode_context,
                                  optional_neighbor_list(neighbor_list));
    }

    void update_cell(const libewald::PeriodicCell& cell) { implementation_->update_cell(cell); }

   private:
    std::unique_ptr<Concept> implementation_;
};

#ifdef LIBEWALD_HAS_FFTW
class PreparedParticleMesh
{
    // The spline order and kernel type determine the C++ plan type. The
    // erased model keeps that compiled plan and its FFT/work buffers alive
    // while presenting one runtime Python class.
    struct Concept
    {
        virtual ~Concept()                                                   = default;
        virtual void evaluate(const py::buffer_info&              positions,
                              const py::buffer_info&              sources,
                              const py::buffer_info&              output,
                              const py::object&                   zero_mode_context,
                              const libewald::VerletNeighborList* neighbors) = 0;
        virtual void virial(const py::buffer_info&              positions,
                            const py::buffer_info&              sources,
                            const py::buffer_info&              output,
                            const py::object&                   zero_mode_context,
                            const libewald::VerletNeighborList* neighbors)   = 0;
        virtual void update_cell(const libewald::PeriodicCell& cell)         = 0;
    };

    template <class Kernel, std::size_t SplineOrder>
    class Model final : public Concept
    {
        using interpolation = libewald::BSplineMeshInterpolation<SplineOrder>;
        using plan = libewald::ParticleMeshPlan<Kernel, libewald::FftwBackend, interpolation>;
        using workspace =
            libewald::ParticleMeshWorkspace<Kernel, libewald::FftwBackend, interpolation>;
        using source_traits = tensor_field_view_traits<typename Kernel::source_type>;
        using result_traits = tensor_field_view_traits<typename Kernel::result_type>;

       public:
        Model(const libewald::PeriodicCell& cell,
              const Kernel&                 kernel,
              libewald::EwaldCutoffs        cutoffs,
              libewald::GridShape           grid,
              std::size_t                   fft_threads,
              std::size_t                   threads)
            : plan_(cell,
                    kernel,
                    libewald::ParticleMeshParameters{
                        .grid                    = grid,
                        .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                        .real_space_cutoff       = cutoffs.real_space,
                    },
                    libewald::FftwBackend{fft_threads},
                    interpolation{}),
              executor_(threads),
              workspace_(plan_, executor_.concurrency())
        {
        }

        void evaluate(const py::buffer_info&              positions,
                      const py::buffer_info&              sources,
                      const py::buffer_info&              output,
                      const py::object&                   zero_mode_context,
                      const libewald::VerletNeighborList* neighbors) override
        {
            const auto position_field =
                field_view_from_info<const double, 3>(positions, "positions");
            const auto source_field = source_traits::from_const_info(sources, "sources");
            const auto result_field = result_traits::from_mutable_info(output, "out");
            const auto context      = context_from_object<Kernel>(zero_mode_context);

            const auto evaluate_with_neighbors =
                [&]<class NeighborList>(const NeighborList& candidate_neighbors)
            {
                libewald::evaluate_into(plan_,
                                        position_field,
                                        source_field,
                                        result_field,
                                        context,
                                        workspace_,
                                        candidate_neighbors,
                                        executor_);
            };

            py::gil_scoped_release release;
            if (neighbors != nullptr)
            {
                evaluate_with_neighbors(*neighbors);
            }
            else
            {
                evaluate_with_neighbors(libewald::AllPairsNeighborList(position_field.size()));
            }
        }

        void virial(const py::buffer_info&              positions,
                    const py::buffer_info&              sources,
                    const py::buffer_info&              output,
                    const py::object&                   zero_mode_context,
                    const libewald::VerletNeighborList* neighbors) override
        {
            const auto position_field =
                field_view_from_info<const double, 3>(positions, "positions");
            const auto source_field = source_traits::from_const_info(sources, "sources");
            auto       output_view  = matrix_view_from_info(output, "out");
            const auto context      = context_from_object<Kernel>(zero_mode_context);

            const auto evaluate_with_neighbors =
                [&]<class NeighborList>(const NeighborList& candidate_neighbors)
            {
                if constexpr (libewald::detail::MultipoleEnergyVirialKernel<Kernel>)
                {
                    using GradientKernel = libewald::MultipoleKernel<
                        libewald::detail::MultipoleKernelTraits<Kernel>::multipole_order,
                        libewald::detail::MultipoleKernelTraits<Kernel>::multipole_order,
                        libewald::detail::MultipoleKernelTraits<Kernel>::convention>;
                    const GradientKernel gradient_kernel(plan_.kernel().alpha());
                    if constexpr (requires {
                                      libewald::periodic_virial(plan_,
                                                                gradient_kernel,
                                                                position_field,
                                                                source_field,
                                                                context,
                                                                workspace_,
                                                                candidate_neighbors,
                                                                executor_);
                                  })
                    {
                        const auto value = libewald::periodic_virial(plan_,
                                                                     gradient_kernel,
                                                                     position_field,
                                                                     source_field,
                                                                     context,
                                                                     workspace_,
                                                                     candidate_neighbors,
                                                                     executor_);
                        for (std::size_t row = 0; row < 3; ++row)
                        {
                            for (std::size_t column = 0; column < 3; ++column)
                            {
                                output_view(row, column) = value(row, column);
                            }
                        }
                    }
                    else
                    {
                        throw std::runtime_error(
                            "Analytical particle-mesh virial is unavailable for this kernel");
                    }
                }
                else if constexpr (requires {
                                       libewald::periodic_virial(plan_,
                                                                 position_field,
                                                                 source_field,
                                                                 context,
                                                                 workspace_,
                                                                 candidate_neighbors,
                                                                 executor_);
                                   })
                {
                    const auto value = libewald::periodic_virial(plan_,
                                                                 position_field,
                                                                 source_field,
                                                                 context,
                                                                 workspace_,
                                                                 candidate_neighbors,
                                                                 executor_);
                    for (std::size_t row = 0; row < 3; ++row)
                    {
                        for (std::size_t column = 0; column < 3; ++column)
                        {
                            output_view(row, column) = value(row, column);
                        }
                    }
                }
                else
                {
                    throw std::runtime_error(
                        "Analytical particle-mesh virial is unavailable for this kernel");
                }
            };

            py::gil_scoped_release release;
            if (neighbors != nullptr)
            {
                evaluate_with_neighbors(*neighbors);
            }
            else
            {
                evaluate_with_neighbors(libewald::AllPairsNeighborList(position_field.size()));
            }
        }

        void update_cell(const libewald::PeriodicCell& cell) override { plan_.update_cell(cell); }

       private:
        plan                     plan_;
        libewald::OpenMPExecutor executor_;
        workspace                workspace_;
    };

    template <class Kernel, std::size_t SplineOrder = 1>
    static std::unique_ptr<Concept> make_model(const libewald::PeriodicCell& cell,
                                               const Kernel&                 kernel,
                                               libewald::EwaldCutoffs        cutoffs,
                                               libewald::GridShape           grid,
                                               std::size_t                   spline_order,
                                               std::size_t                   fft_threads,
                                               std::size_t                   threads)
    {
        if (spline_order == SplineOrder)
        {
            return std::make_unique<Model<Kernel, SplineOrder>>(
                cell, kernel, cutoffs, grid, fft_threads, threads);
        }
        if constexpr (SplineOrder < 8)
        {
            return make_model<Kernel, SplineOrder + 1>(
                cell, kernel, cutoffs, grid, spline_order, fft_threads, threads);
        }
        throw py::value_error("spline_order must be between 1 and 8");
    }

   public:
    template <class Kernel>
    PreparedParticleMesh(const libewald::PeriodicCell& cell,
                         const Kernel&                 kernel,
                         libewald::EwaldCutoffs        cutoffs,
                         libewald::GridShape           grid,
                         std::size_t                   spline_order,
                         std::size_t                   fft_threads,
                         std::size_t                   threads)
        : implementation_(
              make_model(cell, kernel, cutoffs, grid, spline_order, fft_threads, threads))
    {
    }

    void evaluate(const py::buffer& positions,
                  const py::buffer& sources,
                  const py::buffer& output,
                  const py::object& zero_mode_context,
                  const py::object& neighbor_list)
    {
        const auto position_info = checked_buffer(positions, "positions");
        const auto source_info   = checked_buffer(sources, "sources");
        const auto output_info   = checked_buffer(output, "out");
        if (output_info.readonly)
        {
            throw py::value_error("out must be writable");
        }
        implementation_->evaluate(position_info,
                                  source_info,
                                  output_info,
                                  zero_mode_context,
                                  optional_neighbor_list(neighbor_list));
    }

    void virial(const py::buffer& positions,
                const py::buffer& sources,
                const py::buffer& output,
                const py::object& zero_mode_context,
                const py::object& neighbor_list)
    {
        const auto position_info = checked_buffer(positions, "positions");
        const auto source_info   = checked_buffer(sources, "sources");
        const auto output_info   = checked_buffer(output, "out");
        if (output_info.readonly)
        {
            throw py::value_error("out must be writable");
        }
        implementation_->virial(position_info,
                                source_info,
                                output_info,
                                zero_mode_context,
                                optional_neighbor_list(neighbor_list));
    }

    void update_cell(const libewald::PeriodicCell& cell) { implementation_->update_cell(cell); }

   private:
    std::unique_ptr<Concept> implementation_;
};
#else
class PreparedParticleMesh
{
   public:
    template <class... Arguments>
    explicit PreparedParticleMesh(Arguments&&...)
    {
        throw std::runtime_error(
            "PreparedParticleMesh requires a libewald build with FFTW enabled");
    }

    void evaluate(const py::buffer&,
                  const py::buffer&,
                  const py::buffer&,
                  const py::object&,
                  const py::object&)
    {
        throw std::runtime_error(
            "PreparedParticleMesh requires a libewald build with FFTW enabled");
    }

    void virial(const py::buffer&,
                const py::buffer&,
                const py::buffer&,
                const py::object&,
                const py::object&)
    {
        throw std::runtime_error(
            "PreparedParticleMesh requires a libewald build with FFTW enabled");
    }

    void update_cell(const libewald::PeriodicCell&)
    {
        throw std::runtime_error(
            "PreparedParticleMesh requires a libewald build with FFTW enabled");
    }
};
#endif

template <class Kernel>
void bind_prepared_ewald_constructor(py::class_<PreparedEwald>& type)
{
    type.def(py::init(
                 [](const libewald::PeriodicCell& cell,
                    const Kernel&                 kernel,
                    double                        real_space_cutoff,
                    double                        reciprocal_space_cutoff,
                    std::size_t                   particle_capacity,
                    std::size_t                   threads)
                 {
                     return PreparedEwald(
                         cell,
                         kernel,
                         libewald::EwaldCutoffs{.real_space       = real_space_cutoff,
                                                .reciprocal_space = reciprocal_space_cutoff},
                         particle_capacity,
                         threads);
                 }),
             py::arg("cell"),
             py::arg("kernel"),
             py::arg("real_space_cutoff"),
             py::arg("reciprocal_space_cutoff"),
             py::arg("particle_capacity"),
             py::arg("threads") = 0);
}

template <class Kernel>
void bind_prepared_particle_mesh_constructor(py::class_<PreparedParticleMesh>& type)
{
    type.def(py::init(
                 [](const libewald::PeriodicCell& cell,
                    const Kernel&                 kernel,
                    double                        real_space_cutoff,
                    double                        reciprocal_space_cutoff,
                    libewald::GridShape           grid,
                    std::size_t                   spline_order,
                    std::size_t                   fft_threads,
                    std::size_t                   threads)
                 {
                     return PreparedParticleMesh(
                         cell,
                         kernel,
                         libewald::EwaldCutoffs{.real_space       = real_space_cutoff,
                                                .reciprocal_space = reciprocal_space_cutoff},
                         grid,
                         spline_order,
                         fft_threads,
                         threads);
                 }),
             py::arg("cell"),
             py::arg("kernel"),
             py::arg("real_space_cutoff"),
             py::arg("reciprocal_space_cutoff"),
             py::arg("grid"),
             py::arg("spline_order") = 4,
             py::arg("fft_threads")  = 1,
             py::arg("threads")      = 0);
}

void validate_alpha(double alpha)
{
    if (!(alpha > 0.0) || !std::isfinite(alpha))
    {
        throw py::value_error("alpha must be positive and finite");
    }
}

void validate_kappa(double kappa)
{
    if (!(kappa > 0.0) || !std::isfinite(kappa))
    {
        throw py::value_error("kappa must be positive and finite");
    }
}

void validate_volume(double volume)
{
    if (!(volume > 0.0) || !std::isfinite(volume))
    {
        throw py::value_error("volume must be positive and finite");
    }
}

void validate_external_permittivity(double external_permittivity)
{
    if (!(external_permittivity >= 1.0))
    {
        throw py::value_error("external_permittivity must be at least one");
    }
}

}  // namespace

PYBIND11_MODULE(_core, module)
{
    module.doc() = "Python bindings for libewald.";

    py::class_<libewald::PeriodicCell>(module, "PeriodicCell", R"doc(
Geometry of a three-dimensional periodic simulation cell.

The columns of ``lattice`` are the real-space lattice vectors.
)doc")
        .def(py::init([](const py::buffer& lattice)
                      { return libewald::PeriodicCell(matrix_from_buffer(lattice)); }),
             py::arg("lattice"))
        .def_property_readonly("lattice",
                               [](const libewald::PeriodicCell& cell)
                               { return matrix_to_numpy(cell.lattice()); })
        .def_property_readonly("inverse_lattice",
                               [](const libewald::PeriodicCell& cell)
                               { return matrix_to_numpy(cell.inverse_lattice()); })
        .def_property_readonly("reciprocal_lattice",
                               [](const libewald::PeriodicCell& cell)
                               { return matrix_to_numpy(cell.reciprocal_lattice()); })
        .def_property_readonly("volume", &libewald::PeriodicCell::volume)
        .def(
            "fractional_to_cartesian",
            [](const libewald::PeriodicCell& cell, const py::buffer& fractional)
            {
                return vector_to_numpy(
                    cell.fractional_to_cartesian(vector_from_buffer(fractional, "fractional")));
            },
            py::arg("fractional"))
        .def(
            "cartesian_to_fractional",
            [](const libewald::PeriodicCell& cell, const py::buffer& cartesian)
            {
                return vector_to_numpy(
                    cell.cartesian_to_fractional(vector_from_buffer(cartesian, "cartesian")));
            },
            py::arg("cartesian"));

    py::class_<libewald::GridShape>(
        module, "GridShape", "Number of particle-mesh points along each cell axis.")
        .def(py::init(
                 [](std::size_t x, std::size_t y, std::size_t z)
                 {
                     const libewald::GridShape shape{.x = x, .y = y, .z = z};
                     static_cast<void>(shape.point_count());
                     return shape;
                 }),
             py::arg("x"),
             py::arg("y"),
             py::arg("z"))
        .def_readonly("x", &libewald::GridShape::x)
        .def_readonly("y", &libewald::GridShape::y)
        .def_readonly("z", &libewald::GridShape::z)
        .def_property_readonly("point_count", &libewald::GridShape::point_count);

    module.def(
        "minimum_particle_mesh_grid",
        &libewald::minimum_particle_mesh_grid,
        py::arg("cell"),
        py::arg("reciprocal_space_cutoff"),
        R"doc(Return the smallest Nyquist-safe particle-mesh grid for a cell and cutoff.)doc");

    py::class_<libewald::VerletNeighborList>(
        module,
        "VerletNeighborList",
        "Parallel Verlet candidate list for repeated real-space Ewald evaluations.")
        .def(py::init<>())
        .def(
            "rebuild",
            [](libewald::VerletNeighborList& self,
               const libewald::PeriodicCell& cell,
               const py::buffer&             positions,
               double                        cutoff,
               double                        skin,
               std::size_t                   threads)
            {
                const auto position_buffer = checked_buffer(positions, "positions");
                const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
                const libewald::OpenMPExecutor executor(threads);
                py::gil_scoped_release         release;
                self.rebuild(cell, position_field, cutoff, skin, executor);
            },
            py::arg("cell"),
            py::arg("positions"),
            py::arg("cutoff"),
            py::arg("skin"),
            py::arg("threads") = 0,
            R"doc(Build the list from Cartesian positions using parallel OpenMP work.)doc")
        .def(
            "needs_rebuild",
            [](const libewald::VerletNeighborList& self,
               const libewald::PeriodicCell&       cell,
               const py::buffer&                   positions,
               double                              cutoff)
            {
                const auto position_buffer = checked_buffer(positions, "positions");
                const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
                return self.needs_rebuild(cell, position_field, cutoff);
            },
            py::arg("cell"),
            py::arg("positions"),
            py::arg("cutoff"))
        .def_property_readonly("particle_count", &libewald::VerletNeighborList::particle_count)
        .def_property_readonly("skin", &libewald::VerletNeighborList::skin);

    auto prepared_particle_mesh = py::class_<PreparedParticleMesh>(module,
                                                                   "PreparedParticleMesh",
                                                                   R"doc(
Prepared allocation-free particle-mesh Ewald evaluator.

The constructor creates the FFT plans, reciprocal operators, and reusable mesh
workspace. ``evaluate`` reuses them and writes into the caller-provided ``out``
buffer, whose shape must match the kernel result field. The position and source
buffers may be strided. ``virial`` writes the analytical 3 x 3 periodic virial
into a caller-provided buffer. ``update_cell`` rebuilds only cell-dependent reciprocal
operators; the FFT plans and mesh storage remain reusable.
)doc");
    bind_prepared_particle_mesh_constructor<libewald::CoulombPotentialKernel>(
        prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::YukawaChargeKernel>(prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::DipoleFieldKernel>(prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::CoulombFieldKernel<0>>(
        prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::CoulombFieldGradientKernel>(
        prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::DipoleFieldGradientKernel>(
        prepared_particle_mesh);
    bind_prepared_particle_mesh_constructor<libewald::QuadrupoleFieldGradientKernel>(
        prepared_particle_mesh);
    prepared_particle_mesh
        .def(
            "evaluate",
            [](PreparedParticleMesh& evaluator,
               const py::buffer&     positions,
               const py::buffer&     sources,
               const py::buffer&     out,
               const py::object&     zero_mode_context,
               const py::object&     neighbor_list)
            { evaluator.evaluate(positions, sources, out, zero_mode_context, neighbor_list); },
            py::arg("positions"),
            py::arg("sources"),
            py::arg("out"),
            py::arg("zero_mode_context") = py::none(),
            py::arg("neighbor_list")     = py::none())
        .def(
            "virial",
            [](PreparedParticleMesh& evaluator,
               const py::buffer&     positions,
               const py::buffer&     sources,
               const py::buffer&     out,
               const py::object&     zero_mode_context,
               const py::object&     neighbor_list)
            { evaluator.virial(positions, sources, out, zero_mode_context, neighbor_list); },
            py::arg("positions"),
            py::arg("sources"),
            py::arg("out"),
            py::arg("zero_mode_context") = py::none(),
            py::arg("neighbor_list")     = py::none())
        .def("update_cell", &PreparedParticleMesh::update_cell, py::arg("cell"));

    auto prepared_ewald = py::class_<PreparedEwald>(module,
                                                    "PreparedEwald",
                                                    R"doc(
Prepared allocation-free direct Ewald evaluator.

The constructor allocates the plan and workspace. ``evaluate`` reuses them and
writes into the caller-provided ``out`` buffer, whose shape must match the
kernel result field. The position and source buffers may be strided.
)doc");
    bind_prepared_ewald_constructor<libewald::CoulombPotentialKernel>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::YukawaChargeKernel>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::DipoleFieldKernel>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::CoulombFieldKernel<0>>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::CoulombFieldGradientKernel>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::DipoleFieldGradientKernel>(prepared_ewald);
    bind_prepared_ewald_constructor<libewald::QuadrupoleFieldGradientKernel>(prepared_ewald);
    prepared_ewald
        .def(
            "evaluate",
            [](PreparedEwald&    evaluator,
               const py::buffer& positions,
               const py::buffer& sources,
               const py::buffer& out,
               const py::object& zero_mode_context,
               const py::object& neighbor_list)
            { evaluator.evaluate(positions, sources, out, zero_mode_context, neighbor_list); },
            py::arg("positions"),
            py::arg("sources"),
            py::arg("out"),
            py::arg("zero_mode_context") = py::none(),
            py::arg("neighbor_list")     = py::none())
        .def("update_cell", &PreparedEwald::update_cell, py::arg("cell"));

    py::class_<libewald::CoulombPotentialKernel>(
        module, "CoulombPotentialKernel", "Gaussian Ewald splitting for scalar charges.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::CoulombPotentialKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::CoulombPotentialKernel::alpha);

    py::class_<libewald::DipoleFieldKernel>(
        module, "DipoleFieldKernel", "Gaussian Ewald splitting for point dipoles.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::DipoleFieldKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::DipoleFieldKernel::alpha);

    py::class_<libewald::DipoleFieldGradientKernel>(
        module,
        "DipoleFieldGradientKernel",
        "Gaussian Ewald splitting for the Cartesian gradient of a dipole field.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::DipoleFieldGradientKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::DipoleFieldGradientKernel::alpha);

    py::class_<libewald::CoulombFieldKernel<0>>(
        module,
        "CoulombFieldKernel",
        "Gaussian Ewald splitting for the electric field generated by scalar charges.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::CoulombFieldKernel<0>(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::CoulombFieldKernel<0>::alpha);

    py::class_<libewald::CoulombFieldGradientKernel>(
        module,
        "CoulombFieldGradientKernel",
        "Gaussian Ewald splitting for the Cartesian gradient of the Coulomb field.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::CoulombFieldGradientKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::CoulombFieldGradientKernel::alpha);

    py::class_<libewald::QuadrupoleFieldGradientKernel>(
        module,
        "QuadrupoleFieldGradientKernel",
        "Gaussian Ewald splitting for Cartesian quadrupoles.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::QuadrupoleFieldGradientKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::QuadrupoleFieldGradientKernel::alpha);

    py::class_<libewald::YukawaChargeKernel>(
        module, "YukawaChargeKernel", "Gaussian Ewald splitting for screened charges.")
        .def(py::init(
                 [](double alpha, double kappa)
                 {
                     validate_alpha(alpha);
                     validate_kappa(kappa);
                     return libewald::YukawaChargeKernel(alpha, kappa);
                 }),
             py::arg("alpha"),
             py::arg("kappa"))
        .def_property_readonly("alpha", &libewald::YukawaChargeKernel::alpha)
        .def_property_readonly("kappa", &libewald::YukawaChargeKernel::kappa);

    using CoulombFieldZeroModeContext = libewald::CoulombFieldZeroModeContext;
    py::class_<CoulombFieldZeroModeContext>(
        module,
        "CoulombFieldZeroModeContext",
        "Dipole moment and boundary conditions for a Coulomb field zero mode.")
        .def(py::init(
                 [](const py::buffer& total_dipole, double volume, double external_permittivity)
                 {
                     validate_volume(volume);
                     validate_external_permittivity(external_permittivity);
                     return CoulombFieldZeroModeContext{
                         vector_from_buffer(total_dipole, "total_dipole"),
                         volume,
                         external_permittivity};
                 }),
             py::arg("total_dipole"),
             py::arg("volume"),
             py::arg("external_permittivity") = std::numeric_limits<double>::infinity())
        .def_property(
            "total_dipole",
            [](const CoulombFieldZeroModeContext& context)
            { return vector_to_numpy(context.total_dipole); },
            [](CoulombFieldZeroModeContext& context, const py::buffer& total_dipole)
            { context.total_dipole = vector_from_buffer(total_dipole, "total_dipole"); })
        .def_property(
            "volume",
            [](const CoulombFieldZeroModeContext& context) { return context.volume; },
            [](CoulombFieldZeroModeContext& context, double volume)
            {
                validate_volume(volume);
                context.volume = volume;
            })
        .def_property(
            "external_permittivity",
            [](const CoulombFieldZeroModeContext& context)
            { return context.external_permittivity; },
            [](CoulombFieldZeroModeContext& context, double external_permittivity)
            {
                validate_external_permittivity(external_permittivity);
                context.external_permittivity = external_permittivity;
            });

    using YukawaZeroModeContext = libewald::YukawaChargeKernel::zero_mode_context_type;
    py::class_<YukawaZeroModeContext>(
        module,
        "YukawaZeroModeContext",
        "Total charge and cell volume for the finite Yukawa reciprocal zero mode.")
        .def(py::init(
                 [](double total_charge, double volume)
                 {
                     validate_volume(volume);
                     return YukawaZeroModeContext{total_charge, volume};
                 }),
             py::arg("total_charge"),
             py::arg("volume"))
        .def_readwrite("total_charge", &YukawaZeroModeContext::total_charge)
        .def_property(
            "volume",
            [](const YukawaZeroModeContext& context) { return context.volume; },
            [](YukawaZeroModeContext& context, double volume)
            {
                validate_volume(volume);
                context.volume = volume;
            });
}
