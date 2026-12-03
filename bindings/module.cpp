#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/ewald.hpp>
#include <libewald/kernels/coulomb.hpp>
#include <libewald/kernels/dipole_dipole.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/quadrupole_quadrupole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/tensor.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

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

py::array_t<double> scalar_field_to_numpy(const libewald::TensorField<double>& values)
{
    py::array_t<double> result(static_cast<py::ssize_t>(values.size()));
    auto                output = result.mutable_unchecked<1>();
    for (std::size_t particle = 0; particle < values.size(); ++particle)
    {
        output(static_cast<py::ssize_t>(particle)) = values(particle);
    }
    return result;
}

py::array_t<double> vector_field_to_numpy(const libewald::TensorField<double, 3>& values)
{
    py::array_t<double> result(
        {static_cast<py::ssize_t>(values.size()), static_cast<py::ssize_t>(3)});
    auto output = result.mutable_unchecked<2>();
    for (std::size_t particle = 0; particle < values.size(); ++particle)
    {
        for (std::size_t component = 0; component < 3; ++component)
        {
            output(static_cast<py::ssize_t>(particle), static_cast<py::ssize_t>(component)) =
                values(particle, component);
        }
    }
    return result;
}

py::array_t<double> matrix_field_to_numpy(const libewald::TensorField<double, 3, 3>& values)
{
    py::array_t<double> result({static_cast<py::ssize_t>(values.size()),
                                static_cast<py::ssize_t>(3),
                                static_cast<py::ssize_t>(3)});
    auto                output = result.mutable_unchecked<3>();
    for (std::size_t particle = 0; particle < values.size(); ++particle)
    {
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                output(static_cast<py::ssize_t>(particle),
                       static_cast<py::ssize_t>(row),
                       static_cast<py::ssize_t>(column)) = values(particle, row, column);
            }
        }
    }
    return result;
}

py::array_t<double> result_field_to_numpy(const libewald::TensorField<double>& values)
{
    return scalar_field_to_numpy(values);
}

py::array_t<double> result_field_to_numpy(const libewald::TensorField<double, 3>& values)
{
    return vector_field_to_numpy(values);
}

py::array_t<double> result_field_to_numpy(const libewald::TensorField<double, 3, 3>& values)
{
    return matrix_field_to_numpy(values);
}

template <class Kernel>
py::array_t<double> scalar_ewald_sum_from_buffers(
    const libewald::PeriodicCell&                  cell,
    const Kernel&                                  kernel,
    const py::buffer&                              positions,
    const py::buffer&                              sources,
    double                                         real_space_cutoff,
    double                                         reciprocal_space_cutoff,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    std::string_view                               source_argument_name)
{
    // Keep each exported buffer acquired while the GIL is released and the
    // C++ views borrow its storage.
    const auto position_buffer = checked_buffer(positions, "positions");
    const auto source_buffer   = checked_buffer(sources, source_argument_name);
    const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
    const auto source_field    = scalar_field_from_buffer(source_buffer, source_argument_name);

    libewald::TensorField<double> result;
    {
        py::gil_scoped_release release;
        result = libewald::ewald_sum(cell,
                                     kernel,
                                     position_field,
                                     source_field,
                                     libewald::EwaldCutoffs{
                                         .real_space       = real_space_cutoff,
                                         .reciprocal_space = reciprocal_space_cutoff,
                                     },
                                     zero_mode_context);
    }
    return scalar_field_to_numpy(result);
}

#ifdef LIBEWALD_HAS_FFTW
template <std::size_t Order = 1, class Kernel, class PositionField, class SourceField>
auto particle_mesh_ewald_sum_with_spline_order(
    const libewald::PeriodicCell&                  cell,
    const Kernel&                                  kernel,
    const PositionField&                           positions,
    const SourceField&                             sources,
    libewald::EwaldCutoffs                         cutoffs,
    libewald::GridShape                            grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    std::size_t                                    spline_order,
    std::size_t fft_threads) -> libewald::detail::field_for_tensor_t<typename Kernel::result_type>
{
    if (spline_order == Order)
    {
        return libewald::particle_mesh_ewald_sum(cell,
                                                 kernel,
                                                 positions,
                                                 sources,
                                                 cutoffs,
                                                 grid,
                                                 zero_mode_context,
                                                 libewald::FftwBackend{fft_threads},
                                                 libewald::BSplineMeshInterpolation<Order>{});
    }
    if constexpr (Order < 8)
    {
        return particle_mesh_ewald_sum_with_spline_order<Order + 1>(cell,
                                                                    kernel,
                                                                    positions,
                                                                    sources,
                                                                    cutoffs,
                                                                    grid,
                                                                    zero_mode_context,
                                                                    spline_order,
                                                                    fft_threads);
    }
    throw std::invalid_argument("spline_order must be between 1 and 8");
}

template <class Kernel, class SourceField>
py::array_t<double> particle_mesh_ewald_sum_from_fields(
    const libewald::PeriodicCell&                     cell,
    const Kernel&                                     kernel,
    const libewald::TensorFieldView<const double, 3>& positions,
    const SourceField&                                sources,
    double                                            real_space_cutoff,
    double                                            reciprocal_space_cutoff,
    libewald::GridShape                               grid,
    const typename Kernel::zero_mode_context_type&    zero_mode_context,
    std::size_t                                       spline_order,
    std::size_t                                       fft_threads)
{
    if (spline_order < 1 || spline_order > 8)
    {
        throw py::value_error("spline_order must be between 1 and 8");
    }
    libewald::detail::field_for_tensor_t<typename Kernel::result_type> result;
    {
        py::gil_scoped_release release;
        result = particle_mesh_ewald_sum_with_spline_order(
            cell,
            kernel,
            positions,
            sources,
            libewald::EwaldCutoffs{
                .real_space       = real_space_cutoff,
                .reciprocal_space = reciprocal_space_cutoff,
            },
            grid,
            zero_mode_context,
            spline_order,
            fft_threads);
    }
    return result_field_to_numpy(result);
}

template <class Kernel>
py::array_t<double> scalar_particle_mesh_ewald_sum_from_buffers(
    const libewald::PeriodicCell&                  cell,
    const Kernel&                                  kernel,
    const py::buffer&                              positions,
    const py::buffer&                              sources,
    double                                         real_space_cutoff,
    double                                         reciprocal_space_cutoff,
    libewald::GridShape                            grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    std::size_t                                    spline_order,
    std::size_t                                    fft_threads,
    std::string_view                               source_argument_name)
{
    const auto position_buffer = checked_buffer(positions, "positions");
    const auto source_buffer   = checked_buffer(sources, source_argument_name);
    const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
    const auto source_field    = scalar_field_from_buffer(source_buffer, source_argument_name);
    return particle_mesh_ewald_sum_from_fields(cell,
                                               kernel,
                                               position_field,
                                               source_field,
                                               real_space_cutoff,
                                               reciprocal_space_cutoff,
                                               grid,
                                               zero_mode_context,
                                               spline_order,
                                               fft_threads);
}

template <class Kernel>
py::array_t<double> vector_particle_mesh_ewald_sum_from_buffers(
    const libewald::PeriodicCell&                  cell,
    const Kernel&                                  kernel,
    const py::buffer&                              positions,
    const py::buffer&                              sources,
    double                                         real_space_cutoff,
    double                                         reciprocal_space_cutoff,
    libewald::GridShape                            grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    std::size_t                                    spline_order,
    std::size_t                                    fft_threads,
    std::string_view                               source_argument_name)
{
    const auto position_buffer = checked_buffer(positions, "positions");
    const auto source_buffer   = checked_buffer(sources, source_argument_name);
    const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
    const auto source_field    = vector_field_from_buffer(source_buffer, source_argument_name);
    return particle_mesh_ewald_sum_from_fields(cell,
                                               kernel,
                                               position_field,
                                               source_field,
                                               real_space_cutoff,
                                               reciprocal_space_cutoff,
                                               grid,
                                               zero_mode_context,
                                               spline_order,
                                               fft_threads);
}

template <class Kernel>
py::array_t<double> matrix_particle_mesh_ewald_sum_from_buffers(
    const libewald::PeriodicCell&                  cell,
    const Kernel&                                  kernel,
    const py::buffer&                              positions,
    const py::buffer&                              sources,
    double                                         real_space_cutoff,
    double                                         reciprocal_space_cutoff,
    libewald::GridShape                            grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    std::size_t                                    spline_order,
    std::size_t                                    fft_threads,
    std::string_view                               source_argument_name)
{
    const auto position_buffer = checked_buffer(positions, "positions");
    const auto source_buffer   = checked_buffer(sources, source_argument_name);
    const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
    const auto source_field    = matrix_field_from_buffer(source_buffer, source_argument_name);
    return particle_mesh_ewald_sum_from_fields(cell,
                                               kernel,
                                               position_field,
                                               source_field,
                                               real_space_cutoff,
                                               reciprocal_space_cutoff,
                                               grid,
                                               zero_mode_context,
                                               spline_order,
                                               fft_threads);
}
#endif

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

    module.def("hello", &libewald::hello, "Print a greeting and return 42.");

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

    py::class_<libewald::CoulombChargeKernel>(
        module, "CoulombChargeKernel", "Gaussian Ewald splitting for scalar charges.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::CoulombChargeKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::CoulombChargeKernel::alpha);

    py::class_<libewald::DipoleDipoleKernel>(
        module, "DipoleDipoleKernel", "Gaussian Ewald splitting for point dipoles.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::DipoleDipoleKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::DipoleDipoleKernel::alpha);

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

    py::class_<libewald::QuadrupoleQuadrupoleKernel>(
        module, "QuadrupoleQuadrupoleKernel", "Gaussian Ewald splitting for Cartesian quadrupoles.")
        .def(py::init(
                 [](double alpha)
                 {
                     validate_alpha(alpha);
                     return libewald::QuadrupoleQuadrupoleKernel(alpha);
                 }),
             py::arg("alpha"))
        .def_property_readonly("alpha", &libewald::QuadrupoleQuadrupoleKernel::alpha);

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

    using DipoleZeroModeContext = libewald::DipoleDipoleKernel::zero_mode_context_type;
    py::class_<DipoleZeroModeContext>(
        module,
        "DipoleZeroModeContext",
        "Total dipole and boundary conditions for the dipole reciprocal zero mode.")
        .def(py::init(
                 [](const py::buffer& total_dipole, double volume, double external_permittivity)
                 {
                     validate_volume(volume);
                     validate_external_permittivity(external_permittivity);
                     return DipoleZeroModeContext{vector_from_buffer(total_dipole, "total_dipole"),
                                                  volume,
                                                  external_permittivity};
                 }),
             py::arg("total_dipole"),
             py::arg("volume"),
             py::arg("external_permittivity") = std::numeric_limits<double>::infinity())
        .def_property(
            "total_dipole",
            [](const DipoleZeroModeContext& context)
            { return vector_to_numpy(context.total_dipole); },
            [](DipoleZeroModeContext& context, const py::buffer& total_dipole)
            { context.total_dipole = vector_from_buffer(total_dipole, "total_dipole"); })
        .def_property(
            "volume",
            [](const DipoleZeroModeContext& context) { return context.volume; },
            [](DipoleZeroModeContext& context, double volume)
            {
                validate_volume(volume);
                context.volume = volume;
            })
        .def_property(
            "external_permittivity",
            [](const DipoleZeroModeContext& context) { return context.external_permittivity; },
            [](DipoleZeroModeContext& context, double external_permittivity)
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

    module.def(
        "ewald_sum",
        [](const libewald::PeriodicCell&        cell,
           const libewald::CoulombChargeKernel& kernel,
           const py::buffer&                    positions,
           const py::buffer&                    charges,
           double                               real_space_cutoff,
           double                               reciprocal_space_cutoff)
        {
            const libewald::CoulombChargeKernel::zero_mode_context_type zero_mode_context;
            return scalar_ewald_sum_from_buffers(cell,
                                                 kernel,
                                                 positions,
                                                 charges,
                                                 real_space_cutoff,
                                                 reciprocal_space_cutoff,
                                                 zero_mode_context,
                                                 "charges");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("charges"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        R"doc(Evaluate the complete Coulomb Ewald sum and return shape ``(N,)``.)doc");

    module.def(
        "ewald_sum",
        [](const libewald::PeriodicCell&       cell,
           const libewald::YukawaChargeKernel& kernel,
           const py::buffer&                   positions,
           const py::buffer&                   charges,
           double                              real_space_cutoff,
           double                              reciprocal_space_cutoff,
           const YukawaZeroModeContext&        zero_mode_context)
        {
            return scalar_ewald_sum_from_buffers(cell,
                                                 kernel,
                                                 positions,
                                                 charges,
                                                 real_space_cutoff,
                                                 reciprocal_space_cutoff,
                                                 zero_mode_context,
                                                 "charges");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("charges"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("zero_mode_context"),
        R"doc(Evaluate the complete Yukawa Ewald sum and return shape ``(N,)``.)doc");

    module.def(
        "ewald_sum",
        [](const libewald::PeriodicCell&       cell,
           const libewald::DipoleDipoleKernel& kernel,
           const py::buffer&                   positions,
           const py::buffer&                   dipoles,
           double                              real_space_cutoff,
           double                              reciprocal_space_cutoff,
           const DipoleZeroModeContext&        zero_mode_context)
        {
            // Keep each exported buffer acquired while the GIL is released and
            // the C++ views borrow its storage.
            const auto position_buffer = checked_buffer(positions, "positions");
            const auto dipole_buffer   = checked_buffer(dipoles, "dipoles");
            const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
            const auto dipole_field    = vector_field_from_buffer(dipole_buffer, "dipoles");

            libewald::TensorField<double, 3> result;
            {
                py::gil_scoped_release release;
                result = libewald::ewald_sum(cell,
                                             kernel,
                                             position_field,
                                             dipole_field,
                                             libewald::EwaldCutoffs{
                                                 .real_space       = real_space_cutoff,
                                                 .reciprocal_space = reciprocal_space_cutoff,
                                             },
                                             zero_mode_context);
            }
            return vector_field_to_numpy(result);
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("dipoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("zero_mode_context"),
        R"doc(Evaluate the complete dipole Ewald sum and return shape ``(N, 3)``.)doc");

    module.def(
        "ewald_sum",
        [](const libewald::PeriodicCell&              cell,
           const libewald::DipoleFieldGradientKernel& kernel,
           const py::buffer&                          positions,
           const py::buffer&                          dipoles,
           double                                     real_space_cutoff,
           double                                     reciprocal_space_cutoff)
        {
            const auto position_buffer = checked_buffer(positions, "positions");
            const auto dipole_buffer   = checked_buffer(dipoles, "dipoles");
            const auto position_field  = vector_field_from_buffer(position_buffer, "positions");
            const auto dipole_field    = vector_field_from_buffer(dipole_buffer, "dipoles");
            const libewald::DipoleFieldGradientKernel::zero_mode_context_type zero_mode_context;

            libewald::TensorField<double, 3, 3> result;
            {
                py::gil_scoped_release release;
                result = libewald::ewald_sum(cell,
                                             kernel,
                                             position_field,
                                             dipole_field,
                                             libewald::EwaldCutoffs{
                                                 .real_space       = real_space_cutoff,
                                                 .reciprocal_space = reciprocal_space_cutoff,
                                             },
                                             zero_mode_context);
            }
            return matrix_field_to_numpy(result);
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("dipoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        R"doc(Evaluate the dipole field gradient and return shape ``(N, 3, 3)``.)doc");

    module.def(
        "ewald_sum",
        [](const libewald::PeriodicCell&               cell,
           const libewald::QuadrupoleQuadrupoleKernel& kernel,
           const py::buffer&                           positions,
           const py::buffer&                           quadrupoles,
           double                                      real_space_cutoff,
           double                                      reciprocal_space_cutoff)
        {
            const auto position_buffer   = checked_buffer(positions, "positions");
            const auto quadrupole_buffer = checked_buffer(quadrupoles, "quadrupoles");
            const auto position_field    = vector_field_from_buffer(position_buffer, "positions");
            const auto quadrupole_field =
                matrix_field_from_buffer(quadrupole_buffer, "quadrupoles");
            const libewald::QuadrupoleQuadrupoleKernel::zero_mode_context_type zero_mode_context;

            libewald::TensorField<double, 3, 3> result;
            {
                py::gil_scoped_release release;
                result = libewald::ewald_sum(cell,
                                             kernel,
                                             position_field,
                                             quadrupole_field,
                                             libewald::EwaldCutoffs{
                                                 .real_space       = real_space_cutoff,
                                                 .reciprocal_space = reciprocal_space_cutoff,
                                             },
                                             zero_mode_context);
            }
            return matrix_field_to_numpy(result);
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("quadrupoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        R"doc(Evaluate the complete quadrupole Ewald sum and return shape ``(N, 3, 3)``.)doc");

#ifdef LIBEWALD_HAS_FFTW
    module.def(
        "particle_mesh_ewald_sum",
        [](const libewald::PeriodicCell&        cell,
           const libewald::CoulombChargeKernel& kernel,
           const py::buffer&                    positions,
           const py::buffer&                    charges,
           double                               real_space_cutoff,
           double                               reciprocal_space_cutoff,
           libewald::GridShape                  grid,
           std::size_t                          spline_order,
           std::size_t                          fft_threads)
        {
            const libewald::CoulombChargeKernel::zero_mode_context_type zero_mode_context;
            return scalar_particle_mesh_ewald_sum_from_buffers(cell,
                                                               kernel,
                                                               positions,
                                                               charges,
                                                               real_space_cutoff,
                                                               reciprocal_space_cutoff,
                                                               grid,
                                                               zero_mode_context,
                                                               spline_order,
                                                               fft_threads,
                                                               "charges");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("charges"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("grid"),
        py::arg("spline_order") = 4,
        py::arg("fft_threads")  = 1,
        R"doc(Evaluate the complete Coulomb particle-mesh Ewald sum with B-spline interpolation.)doc");

    module.def(
        "particle_mesh_ewald_sum",
        [](const libewald::PeriodicCell&       cell,
           const libewald::YukawaChargeKernel& kernel,
           const py::buffer&                   positions,
           const py::buffer&                   charges,
           double                              real_space_cutoff,
           double                              reciprocal_space_cutoff,
           libewald::GridShape                 grid,
           const YukawaZeroModeContext&        zero_mode_context,
           std::size_t                         spline_order,
           std::size_t                         fft_threads)
        {
            return scalar_particle_mesh_ewald_sum_from_buffers(cell,
                                                               kernel,
                                                               positions,
                                                               charges,
                                                               real_space_cutoff,
                                                               reciprocal_space_cutoff,
                                                               grid,
                                                               zero_mode_context,
                                                               spline_order,
                                                               fft_threads,
                                                               "charges");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("charges"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("grid"),
        py::arg("zero_mode_context"),
        py::arg("spline_order") = 4,
        py::arg("fft_threads")  = 1,
        R"doc(Evaluate the complete Yukawa particle-mesh Ewald sum with B-spline interpolation.)doc");

    module.def(
        "particle_mesh_ewald_sum",
        [](const libewald::PeriodicCell&       cell,
           const libewald::DipoleDipoleKernel& kernel,
           const py::buffer&                   positions,
           const py::buffer&                   dipoles,
           double                              real_space_cutoff,
           double                              reciprocal_space_cutoff,
           libewald::GridShape                 grid,
           const DipoleZeroModeContext&        zero_mode_context,
           std::size_t                         spline_order,
           std::size_t                         fft_threads)
        {
            return vector_particle_mesh_ewald_sum_from_buffers(cell,
                                                               kernel,
                                                               positions,
                                                               dipoles,
                                                               real_space_cutoff,
                                                               reciprocal_space_cutoff,
                                                               grid,
                                                               zero_mode_context,
                                                               spline_order,
                                                               fft_threads,
                                                               "dipoles");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("dipoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("grid"),
        py::arg("zero_mode_context"),
        py::arg("spline_order") = 4,
        py::arg("fft_threads")  = 1,
        R"doc(Evaluate the complete dipole particle-mesh Ewald sum with B-spline interpolation.)doc");

    module.def(
        "particle_mesh_ewald_sum",
        [](const libewald::PeriodicCell&              cell,
           const libewald::DipoleFieldGradientKernel& kernel,
           const py::buffer&                          positions,
           const py::buffer&                          dipoles,
           double                                     real_space_cutoff,
           double                                     reciprocal_space_cutoff,
           libewald::GridShape                        grid,
           std::size_t                                spline_order,
           std::size_t                                fft_threads)
        {
            const libewald::DipoleFieldGradientKernel::zero_mode_context_type zero_mode_context;
            return vector_particle_mesh_ewald_sum_from_buffers(cell,
                                                               kernel,
                                                               positions,
                                                               dipoles,
                                                               real_space_cutoff,
                                                               reciprocal_space_cutoff,
                                                               grid,
                                                               zero_mode_context,
                                                               spline_order,
                                                               fft_threads,
                                                               "dipoles");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("dipoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("grid"),
        py::arg("spline_order") = 4,
        py::arg("fft_threads")  = 1,
        R"doc(Evaluate a dipole field gradient with particle-mesh Ewald and B-spline interpolation.)doc");

    module.def(
        "particle_mesh_ewald_sum",
        [](const libewald::PeriodicCell&               cell,
           const libewald::QuadrupoleQuadrupoleKernel& kernel,
           const py::buffer&                           positions,
           const py::buffer&                           quadrupoles,
           double                                      real_space_cutoff,
           double                                      reciprocal_space_cutoff,
           libewald::GridShape                         grid,
           std::size_t                                 spline_order,
           std::size_t                                 fft_threads)
        {
            const libewald::QuadrupoleQuadrupoleKernel::zero_mode_context_type zero_mode_context;
            return matrix_particle_mesh_ewald_sum_from_buffers(cell,
                                                               kernel,
                                                               positions,
                                                               quadrupoles,
                                                               real_space_cutoff,
                                                               reciprocal_space_cutoff,
                                                               grid,
                                                               zero_mode_context,
                                                               spline_order,
                                                               fft_threads,
                                                               "quadrupoles");
        },
        py::arg("cell"),
        py::arg("kernel"),
        py::arg("positions"),
        py::arg("quadrupoles"),
        py::arg("real_space_cutoff"),
        py::arg("reciprocal_space_cutoff"),
        py::arg("grid"),
        py::arg("spline_order") = 4,
        py::arg("fft_threads")  = 1,
        R"doc(Evaluate the complete quadrupole particle-mesh Ewald sum with B-spline interpolation.)doc");
#else
    module.def(
        "particle_mesh_ewald_sum",
        [](const py::args&, const py::kwargs&)
        {
            throw std::runtime_error(
                "particle_mesh_ewald_sum requires a libewald build with FFTW enabled");
        },
        R"doc(Raise an error because this libewald build has no FFT backend.)doc");
#endif
}
