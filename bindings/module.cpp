/** @file module.cpp
 * @brief Python ownership and buffer conversion over the public C API.
 * No numerical C++ implementation headers or kernel templates belong here.
 */
#include <libewald/c/api.h>
#include <libewald/c/kernels/multipole.h>
#include <libewald/c/kernels/scalar.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef LIBEWALD_PYTHON_HAS_SCALAR
#define LIBEWALD_PYTHON_HAS_SCALAR 0
#endif
#ifndef LIBEWALD_PYTHON_HAS_CARTESIAN
#define LIBEWALD_PYTHON_HAS_CARTESIAN 0
#endif
#ifndef LIBEWALD_PYTHON_HAS_SYMMETRIC
#define LIBEWALD_PYTHON_HAS_SYMMETRIC 0
#endif
#ifndef LIBEWALD_PYTHON_HAS_TESSERAL
#define LIBEWALD_PYTHON_HAS_TESSERAL 0
#endif

namespace py = pybind11;
namespace
{
void check(ew_status status)
{
    if (status == EW_OK) return;
    const std::string message = ew_last_error();
    if (status == EW_INVALID_ARGUMENT) throw py::value_error(message);
    if (status == EW_UNSUPPORTED)
    {
        PyErr_SetString(PyExc_NotImplementedError, message.c_str());
        throw py::error_already_set();
    }
    throw std::runtime_error(message);
}
[[noreturn]] void unsupported(const char* message)
{
    PyErr_SetString(PyExc_NotImplementedError, message);
    throw py::error_already_set();
}
ew_backend backend(const std::string& value)
{
    if (value == "openmp") return EW_OPENMP;
    if (value == "cuda") return EW_CUDA;
    throw py::value_error("backend must be 'openmp' or 'cuda'");
}
py::object default_dtype(py::object value, const std::string& backend_name)
{
    if (!value.is_none()) return value;
    return backend_name == "cuda" ? py::object(py::dtype::of<float>())
                                  : py::object(py::dtype::of<double>());
}
ew_scalar_type precision(const py::object& value)
{
    const auto dtype = py::dtype::from_args(value);
    if (dtype.is(py::dtype::of<float>())) return EW_FLOAT32;
    if (dtype.is(py::dtype::of<double>())) return EW_FLOAT64;
    throw py::type_error("dtype must be native float32 or float64");
}
py::dtype dtype(ew_scalar_type value)
{
    return value == EW_FLOAT32 ? py::dtype::of<float>() : py::dtype::of<double>();
}

struct Executor
{
    std::shared_ptr<ew_executor> handle;
    ew_backend                   backend;
    int                          device;
    std::uintptr_t               stream;
    Executor(const std::string& name,
             std::size_t        threads,
             py::object         device_id,
             std::uintptr_t     stream_address)
        : backend(::backend(name)),
          device(device_id.is_none() ? (backend == EW_CUDA ? 0 : -1) : device_id.cast<int>()),
          stream(stream_address)
    {
        ew_executor* value = nullptr;
        check(
            ew_executor_create(backend, threads, device, reinterpret_cast<void*>(stream), &value));
        handle = {value, ew_executor_destroy};
    }
    void synchronize() const { check(ew_executor_synchronize(handle.get())); }
};

struct Kernel
{
    // owner must outlive handle destruction (members are destroyed in reverse order).
    py::object                 owner;
    std::shared_ptr<ew_kernel> handle;
    ew_kernel_info             info{};
    Kernel(ew_kernel* pointer, py::object module = py::none()) : owner(std::move(module))
    {
        if (!pointer) throw py::value_error("null kernel handle");
        handle = {pointer, ew_kernel_destroy};
        check(ew_kernel_get_info(handle.get(), &info));
    }
};
struct Context
{
    py::object                  owner;
    std::shared_ptr<ew_context> handle;
    explicit Context(ew_context* pointer, py::object module = py::none()) : owner(std::move(module))
    {
        if (!pointer) throw py::value_error("null context handle");
        handle = {pointer, ew_context_destroy};
    }
};
struct MultipoleContext : Context
{
    MultipoleContext(const std::array<double, 3>& dipole,
                     double                       volume,
                     double                       permittivity,
                     const py::object&            scalar)
        : Context(create(dipole, volume, permittivity, scalar))
    {
    }
    static ew_context* create(const std::array<double, 3>& dipole,
                              double                       volume,
                              double                       eps,
                              const py::object&            scalar)
    {
        ew_context* result = nullptr;
#if LIBEWALD_PYTHON_HAS_CARTESIAN || LIBEWALD_PYTHON_HAS_SYMMETRIC || LIBEWALD_PYTHON_HAS_TESSERAL
        check(ew_multipole_context_create(precision(scalar), dipole.data(), volume, eps, &result));
#else
        unsupported("No multipole C API extension is enabled");
#endif
        return result;
    }
    void update(const std::array<double, 3>& dipole, double volume, double eps)
    {
#if LIBEWALD_PYTHON_HAS_CARTESIAN || LIBEWALD_PYTHON_HAS_SYMMETRIC || LIBEWALD_PYTHON_HAS_TESSERAL
        check(ew_multipole_context_update(handle.get(), dipole.data(), volume, eps));
#else
        unsupported("No multipole C API extension is enabled");
#endif
    }
};
struct YukawaContext : Context
{
    YukawaContext(double total, double volume, const py::object& scalar)
        : Context(create(total, volume, scalar))
    {
    }
    static ew_context* create(double total, double volume, const py::object& scalar)
    {
        ew_context* result = nullptr;
#if LIBEWALD_PYTHON_HAS_SCALAR
        check(ew_yukawa_context_create(precision(scalar), total, volume, &result));
#else
        unsupported("The scalar C API extension is disabled");
#endif
        return result;
    }
    void update(double total, double volume)
    {
#if LIBEWALD_PYTHON_HAS_SCALAR
        check(ew_yukawa_context_update(handle.get(), total, volume));
#else
        unsupported("The scalar C API extension is disabled");
#endif
    }
};

/** Borrow both values and buffer exports until evaluation has synchronized. */
struct Buffer
{
    py::object                       owner;
    std::unique_ptr<py::buffer_info> export_info;
    std::vector<std::size_t>         shape;
    std::vector<std::ptrdiff_t>      strides;
    void*                            data   = nullptr;
    ew_scalar_type                   scalar = EW_FLOAT64;
    ew_memory_space                  memory;
    int                              device;
    std::size_t                      itemsize;

    Buffer(py::object      object,
           const Executor& executor,
           bool            writable         = false,
           bool            indices          = false,
           std::size_t     index_components = 1)
        : owner(std::move(object)),
          memory(executor.backend == EW_CUDA ? EW_DEVICE_MEMORY : EW_HOST_MEMORY),
          device(executor.device)
    {
        py::dtype type;
        bool      readonly;
        if (executor.backend == EW_OPENMP)
        {
            if (!PyObject_CheckBuffer(owner.ptr()))
                throw py::type_error("expected a buffer object");
            export_info = std::make_unique<py::buffer_info>(
                py::reinterpret_borrow<py::buffer>(owner).request());
            const auto& b = *export_info;
            if (b.view() && b.view()->suboffsets)
                for (int i = 0; i < b.ndim; ++i)
                    if (b.view()->suboffsets[i] >= 0)
                        throw py::value_error("indirect buffers are unsupported");
            type = py::dtype(b);
            for (auto extent : b.shape) shape.push_back(static_cast<std::size_t>(extent));
            strides.assign(b.strides.begin(), b.strides.end());
            data     = b.ptr;
            readonly = b.readonly;
        }
        else
        {
            const auto interface = owner.attr("__cuda_array_interface__").cast<py::dict>();
            type                 = py::dtype::from_args(interface["typestr"]);
            shape                = interface["shape"].cast<std::vector<std::size_t>>();
            const auto pointer   = interface["data"].cast<std::pair<std::uintptr_t, bool>>();
            data                 = reinterpret_cast<void*>(pointer.first);
            readonly             = pointer.second;
            int actual_device;
            if (py::hasattr(owner, "__dlpack_device__"))
            {
                const auto where = owner.attr("__dlpack_device__")().cast<std::pair<int, int>>();
                if (where.first != 2) throw py::value_error("expected a CUDA device array");
                actual_device = where.second;
            }
            else
                actual_device = owner.attr("device").attr("id").cast<int>();
            if (actual_device != device)
                throw py::value_error("CUDA array and executor devices differ");
            if (interface.contains("stream") && !interface["stream"].is_none())
            {
                auto producer = interface["stream"].cast<std::uintptr_t>();
                if (producer == 1) producer = 0;  // Protocol's legacy default-stream sentinel.
                if (producer != executor.stream)
                    throw py::value_error("CUDA producer stream must match the executor stream");
            }
            if (interface.contains("strides") && !interface["strides"].is_none())
                strides = interface["strides"].cast<std::vector<std::ptrdiff_t>>();
            else
            {
                strides.resize(shape.size());
                std::ptrdiff_t stride = type.itemsize();
                for (std::size_t i = shape.size(); i-- > 0;)
                {
                    strides[i] = stride;
                    stride *= static_cast<std::ptrdiff_t>(shape[i]);
                }
            }
        }
        itemsize = static_cast<std::size_t>(type.itemsize());
        if (shape.size() != strides.size()) throw py::value_error("shape/stride rank mismatch");
        if (indices)
        {
            if (!type.is(py::dtype::of<std::size_t>()) || shape.size() != index_components)
                throw py::type_error("neighbor index arrays must use native uintp");
            for (std::size_t axis = 0; axis < shape.size(); ++axis)
                if (shape[0] != 0 &&
                    strides[axis] != static_cast<std::ptrdiff_t>(itemsize) *
                                         static_cast<std::ptrdiff_t>(
                                             axis + 1 == shape.size() ? 1 : shape[axis + 1]))
                    throw py::value_error("neighbor index arrays must be contiguous");
        }
        else
            scalar = precision(type);
        if (writable)
        {
            if (readonly) throw py::value_error("output buffer is read-only");
            std::vector<std::pair<std::size_t, std::size_t>> axes;
            for (std::size_t i = 0; i < shape.size(); ++i)
                if (shape[i] > 1) axes.emplace_back(std::abs(strides[i]), shape[i]);
            std::sort(axes.begin(), axes.end());
            std::size_t span = itemsize;
            for (auto [stride, extent] : axes)
            {
                if (stride < span) throw py::value_error("output components overlap");
                span += (extent - 1) * stride;
            }
        }
    }
    ew_tensor_view view() const
    {
        return {data, scalar, shape.size(), shape.data(), strides.data(), memory, device};
    }
};

bool overlaps(const Buffer& a, const Buffer& b)
{
    if (a.memory == EW_HOST_MEMORY)
    {
        // NumPy inspects arbitrary buffer strides without copying the data.
        const auto numpy = py::module_::import("numpy");
        return numpy
            .attr("shares_memory")(numpy.attr("asarray")(a.owner), numpy.attr("asarray")(b.owner))
            .cast<bool>();
    }
    const auto bounds = [](const Buffer& buffer)
    {
        auto lo = reinterpret_cast<std::intptr_t>(buffer.data), hi = lo;
        for (std::size_t i = 0; i < buffer.shape.size(); ++i)
        {
            if (buffer.shape[i] == 0) return std::pair{lo, lo};
            const auto delta = static_cast<std::ptrdiff_t>(buffer.shape[i] - 1) * buffer.strides[i];
            lo += std::min<std::ptrdiff_t>(0, delta);
            hi += std::max<std::ptrdiff_t>(0, delta);
        }
        return std::pair{lo, hi + static_cast<std::intptr_t>(buffer.itemsize)};
    };
    const auto x = bounds(a), y = bounds(b);
    return x.first < y.second && y.first < x.second;
}
ew_cell cell(const py::object& value)
{
    auto array = py::array_t<double, py::array::forcecast>::ensure(value);
    if (!array || array.ndim() != 2 || array.shape(0) != 3 || array.shape(1) != 3)
        throw py::value_error("cell must be a 3x3 matrix with lattice vectors in columns");
    ew_cell    result{};
    const auto values = array.unchecked<2>();
    for (py::ssize_t a = 0; a < 3; ++a)
        for (py::ssize_t b = 0; b < 3; ++b) result.lattice[3 * a + b] = values(a, b);
    return result;
}
struct VerletNeighbors
{
    std::shared_ptr<ew_neighbor_list> handle;
    VerletNeighbors(const py::object& scalar, const std::string& name)
    {
        ew_neighbor_list* result = nullptr;
        check(ew_neighbor_list_create(
            precision(default_dtype(scalar, name)), backend(name), &result));
        handle = {result, ew_neighbor_list_destroy};
    }
    void rebuild(const py::object& lattice,
                 const py::object& positions,
                 double            cutoff,
                 double            skin,
                 const Executor&   executor)
    {
        const auto c = cell(lattice);
        Buffer     p(positions, executor);
        const auto v = p.view();
        check(ew_neighbor_list_rebuild(handle.get(), &c, &v, cutoff, skin, executor.handle.get()));
    }
    bool needs_rebuild(const py::object& lattice,
                       const py::object& positions,
                       double            cutoff,
                       const Executor&   executor) const
    {
        const auto c = cell(lattice);
        Buffer     p(positions, executor);
        const auto v      = p.view();
        int        result = 0;
        check(ew_neighbor_list_needs_rebuild(
            handle.get(), &c, &v, cutoff, executor.handle.get(), &result));
        return result != 0;
    }
};
struct Workspace
{
    std::vector<std::shared_ptr<Kernel>> kernels;
    std::shared_ptr<ew_workspace>        handle;
};
/** Owns one C-API prepared plan and keeps its kernel owners alive. */
struct PreparedPlanHandle
{
    std::vector<std::shared_ptr<Kernel>> kernels;
    std::shared_ptr<ew_plan>             handle;
    PreparedPlanHandle(const py::object&                    lattice,
                       std::vector<std::shared_ptr<Kernel>> fields,
                       double                               real_cutoff,
                       double                               reciprocal_cutoff,
                       const Executor&                      executor,
                       const py::object&                    grid,
                       std::size_t                          order,
                       std::size_t                          fft_threads,
                       ew_fft_transform                     transform,
                       ew_mesh_differentiation              differentiation)
        : kernels(std::move(fields))
    {
        if (kernels.empty()) throw py::value_error("kernel list is empty");
        ew_plan_options options{};
        options.abi_version       = EW_ABI_VERSION;
        options.scalar_type       = kernels.front()->info.scalar_type;
        options.method            = grid.is_none() ? EW_DIRECT : EW_PME;
        options.real_cutoff       = real_cutoff;
        options.reciprocal_cutoff = reciprocal_cutoff;
        options.spline_order      = order;
        options.fft_threads       = fft_threads;
        options.transform         = transform;
        options.differentiation   = differentiation;
        if (!grid.is_none())
        {
            auto sizes = grid.cast<std::array<std::size_t, 3>>();
            std::copy(sizes.begin(), sizes.end(), options.grid);
        }
        std::vector<ew_kernel*> pointers;
        for (const auto& k : kernels) pointers.push_back(k->handle.get());
        const auto geometry = cell(lattice);
        ew_plan*   result   = nullptr;
        check(ew_plan_create(
            &geometry, &options, pointers.data(), pointers.size(), executor.handle.get(), &result));
        handle = {result, ew_plan_destroy};
    }
    Workspace make_workspace(const Executor& executor) const
    {
        ew_workspace* result = nullptr;
        check(ew_workspace_create(handle.get(), executor.handle.get(), &result));
        return {kernels, {result, ew_workspace_destroy}};
    }
    void assign_source_spectrum(const py::object& positions,
                                const py::object& sources,
                                Workspace&        workspace,
                                const Executor&   executor) const
    {
        Buffer                 p(positions, executor), values(sources, executor);
        const auto             pv = p.view(), sv = values.view();
        py::gil_scoped_release release;
        const auto             status = ew_plan_assign_source_spectrum(
            handle.get(), &pv, &sv, workspace.handle.get(), executor.handle.get());
        const std::string      message      = status == EW_OK ? "" : ew_last_error();
        const auto             synchronized = ew_executor_synchronize(executor.handle.get());
        py::gil_scoped_acquire acquire;
        if (status != EW_OK)
        {
            if (status == EW_INVALID_ARGUMENT) throw py::value_error(message);
            throw std::runtime_error(message);
        }
        check(synchronized);
    }
    void update_cell(const py::object& lattice, const Executor& executor, Workspace* workspace)
    {
        const auto geometry = cell(lattice);
        if (workspace)
            check(ew_plan_update_cell_with_workspace(
                handle.get(), &geometry, workspace->handle.get(), executor.handle.get()));
        else
            check(ew_plan_update_cell(handle.get(), &geometry, executor.handle.get()));
    }
    void evaluate(const py::object&              positions,
                  const py::object&              sources,
                  const std::vector<py::object>& output_objects,
                  Workspace&                     workspace,
                  const Executor&                executor,
                  const py::object&              context_objects,
                  const py::object&              neighbors,
                  ew_stage                       stage,
                  ew_write_mode                  write) const
    {
        if (output_objects.size() != kernels.size())
            throw py::value_error("one output is required per kernel");
        std::vector<std::shared_ptr<Context>> contexts(kernels.size());
        if (!context_objects.is_none())
        {
            const auto entries = context_objects.cast<std::vector<py::object>>();
            if (entries.size() != kernels.size())
                throw py::value_error("one context entry is required per kernel");
            for (std::size_t i = 0; i < entries.size(); ++i)
                if (!entries[i].is_none())
                    contexts[i] = entries[i].cast<std::shared_ptr<Context>>();
        }
        Buffer p(positions, executor), s(sources, executor);
        if (p.shape.empty()) throw py::value_error("positions need a particle axis");
        std::vector<Buffer> buffers;
        buffers.reserve(kernels.size());
        for (const auto& value : output_objects)
        {
            buffers.emplace_back(value, executor, true);
            const auto& target = buffers.back();
            if (overlaps(target, p) || overlaps(target, s))
                throw py::value_error("outputs must not overlap inputs");
            for (std::size_t i = 0; i + 1 < buffers.size(); ++i)
                if (overlaps(target, buffers[i]))
                    throw py::value_error("outputs must not overlap each other");
        }
        std::vector<ew_output> outputs;
        for (std::size_t i = 0; i < buffers.size(); ++i)
            outputs.push_back(
                {buffers[i].view(), contexts[i] ? contexts[i]->handle.get() : nullptr});
        ew_neighbor_view        rows{EW_ALL_PAIRS,
                                     p.shape[0],
                                     nullptr,
                                     0,
                                     nullptr,
                                     0,
                                     nullptr,
                                     0,
                                     nullptr,
                                     0,
                                     EW_FLOAT64,
                                     p.memory,
                                     p.device};
        std::unique_ptr<Buffer> offsets, images, translations;
        if (py::isinstance<VerletNeighbors>(neighbors))
        {
            check(ew_neighbor_list_get_view(neighbors.cast<const VerletNeighbors&>().handle.get(),
                                            &rows));
        }
        else if (!neighbors.is_none())
        {
            const auto triple = neighbors.cast<std::array<py::object, 3>>();
            offsets           = std::make_unique<Buffer>(triple[0], executor, false, true);
            images            = std::make_unique<Buffer>(triple[1], executor, false, true, 2);
            translations      = std::make_unique<Buffer>(triple[2], executor);
            if (offsets->shape[0] != p.shape[0] + 1)
                throw py::value_error("CSR offsets must have particle_count+1 entries");
            if (images->shape[1] != 2)
                throw py::value_error("neighbor images must have shape (M,2)");
            if (translations->shape.size() != 2 || translations->shape[1] != 3)
                throw py::value_error("neighbor translations must have shape (T,3)");
            if (translations->scalar != p.scalar)
                throw py::value_error("neighbor translations must match the field dtype");
            if (translations->shape[0] != 0 &&
                (translations->strides[1] != static_cast<std::ptrdiff_t>(translations->itemsize) ||
                 (translations->shape[0] > 1 &&
                  translations->strides[0] !=
                      static_cast<std::ptrdiff_t>(3 * translations->itemsize))))
                throw py::value_error("neighbor translations must be contiguous packed xyz rows");
            rows.kind           = EW_CSR_IMAGE_NEIGHBORS;
            rows.offsets        = static_cast<const std::size_t*>(offsets->data);
            rows.offsets_stride = offsets->strides[0];
            rows.source_indices = static_cast<const std::size_t*>(images->data);
            rows.source_stride  = images->strides[0];
            rows.translation_indices =
                images->shape[0] ? static_cast<const std::size_t*>(images->data) + 1 : nullptr;
            rows.translation_stride      = images->strides[0];
            rows.translations            = translations->data;
            rows.translation_count       = translations->shape[0];
            rows.translation_scalar_type = translations->scalar;
            if (p.memory == EW_HOST_MEMORY)
            {
                const auto offset_stride = offsets->strides[0] / sizeof(std::size_t);
                bool       valid_offsets = rows.offsets[0] == 0;
                for (std::size_t i = 0; i < p.shape[0] && valid_offsets; ++i)
                    valid_offsets =
                        rows.offsets[i * offset_stride] <= rows.offsets[(i + 1) * offset_stride];
                if (!valid_offsets || rows.offsets[p.shape[0] * offset_stride] != images->shape[0])
                    throw py::value_error("invalid CSR offsets");
                const auto translation_stride = images->strides[0] / sizeof(std::size_t);
                for (std::size_t i = 0; i < images->shape[0]; ++i)
                    if (rows.source_indices[i * translation_stride] >= p.shape[0] ||
                        rows.translation_indices[i * translation_stride] >= rows.translation_count)
                        throw py::value_error("invalid neighbor image entry");
            }
        }
        const auto pv = p.view(), sv = s.view();
        // Python exporters and contexts above survive until the stream completes.
        // As in C, callers must not mutate plans/contexts or reuse a workspace
        // concurrently with evaluation. Independent plans/workspaces may run together.
        py::gil_scoped_release release;
        const auto             status       = ew_evaluate(handle.get(),
                                                          stage,
                                                          &pv,
                                                          &sv,
                                                          outputs.data(),
                                                          outputs.size(),
                                                          &rows,
                                                          workspace.handle.get(),
                                                          executor.handle.get(),
                                                          write);
        const std::string      message      = status == EW_OK ? "" : ew_last_error();
        const auto             synchronized = ew_executor_synchronize(executor.handle.get());
        py::gil_scoped_acquire acquire;
        if (status != EW_OK)
        {
            if (status == EW_INVALID_ARGUMENT) throw py::value_error(message);
            throw std::runtime_error(message);
        }
        check(synchronized);
    }
};
/** Keeps extension code alive until the reduction scratch has been destroyed. */
struct ReciprocalStrainWorkspace
{
    std::shared_ptr<Kernel>                         kernel;
    std::shared_ptr<ew_reciprocal_strain_workspace> handle;
};
/** Global contraction of retained PME spectra; no particle strain arrays. */
struct ReciprocalStrainHandle
{
    std::shared_ptr<Kernel>               kernel;
    std::shared_ptr<ew_reciprocal_strain> handle;
    ReciprocalStrainHandle(const py::object&          lattice,
                           std::shared_ptr<Kernel>    k,
                           double                     cutoff,
                           const Executor&            executor,
                           std::array<std::size_t, 3> grid,
                           std::size_t                order,
                           const py::object&          weights,
                           ew_fft_transform           transform)
        : kernel(std::move(k))
    {
        ew_plan_options options{};
        options.abi_version       = EW_ABI_VERSION;
        options.scalar_type       = kernel->info.scalar_type;
        options.method            = EW_PME;
        options.real_cutoff       = 1;
        options.transform         = transform;
        options.reciprocal_cutoff = cutoff;
        options.spline_order      = order;
        std::copy(grid.begin(), grid.end(), options.grid);
        const auto geometry = cell(lattice);
        // Preparation weights are host metadata even for a CUDA reduction.
        std::unique_ptr<Buffer> buffer;
        ew_tensor_view          view{};
        if (!weights.is_none())
        {
            Executor host("openmp", 1, py::none(), 0);
            buffer = std::make_unique<Buffer>(weights, host);
            view   = buffer->view();
        }
        ew_reciprocal_strain* result = nullptr;
        check(ew_reciprocal_strain_create(&geometry,
                                          &options,
                                          kernel->handle.get(),
                                          buffer ? &view : nullptr,
                                          executor.handle.get(),
                                          &result));
        handle = {result, ew_reciprocal_strain_destroy};
    }
    ReciprocalStrainWorkspace make_workspace(const Executor& e) const
    {
        ew_reciprocal_strain_workspace* result = nullptr;
        check(ew_reciprocal_strain_workspace_create(handle.get(), e.handle.get(), &result));
        return {kernel, {result, ew_reciprocal_strain_workspace_destroy}};
    }
    void evaluate(const PreparedPlanHandle&  source,
                  const Workspace&           sw,
                  const PreparedPlanHandle&  target,
                  const Workspace&           tw,
                  const py::object&          output,
                  ReciprocalStrainWorkspace& work,
                  const Executor&            e) const
    {
        Buffer                 buffer(output, e, true);
        const auto             view = buffer.view();
        py::gil_scoped_release release;
        const auto             status       = ew_reciprocal_strain_evaluate(handle.get(),
                                                                            source.handle.get(),
                                                                            sw.handle.get(),
                                                                            target.handle.get(),
                                                                            tw.handle.get(),
                                                                            &view,
                                                                            work.handle.get(),
                                                                            e.handle.get());
        const std::string      message      = status == EW_OK ? "" : ew_last_error();
        const auto             synchronized = ew_executor_synchronize(e.handle.get());
        py::gil_scoped_acquire acquire;
        if (status != EW_OK)
        {
            if (status == EW_INVALID_ARGUMENT) throw py::value_error(message);
            throw std::runtime_error(message);
        }
        check(synchronized);
    }
};
py::tuple shape(std::size_t rank, const std::size_t* extents)
{
    py::tuple result(rank);
    for (std::size_t i = 0; i < rank; ++i) result[i] = extents[i];
    return result;
}
using MultipoleFactory = ew_status (*)(const ew_multipole_kernel_options*, ew_kernel**);

std::shared_ptr<Kernel> make_multipole(MultipoleFactory   factory,
                                       double             alpha,
                                       unsigned           order,
                                       unsigned           derivative,
                                       py::object         scalar,
                                       const std::string& backend_name,
                                       bool               strain,
                                       const std::string& convention,
                                       const std::string& result_convention)
{
    scalar = default_dtype(std::move(scalar), backend_name);
    if (convention != "physical_potential" && convention != "raw_derivative")
        throw py::value_error("unknown multipole convention");
    if (result_convention != "potential_derivative" && result_convention != "electric_field")
        throw py::value_error("unknown multipole result convention");
    const unsigned flags = (result_convention == "electric_field" ? EW_KERNEL_ELECTRIC_FIELD : 0) |
                           (strain ? EW_KERNEL_STRAIN : 0) |
                           (convention == "raw_derivative" ? EW_KERNEL_RAW_DERIVATIVE : 0);
    ew_multipole_kernel_options options{EW_ABI_VERSION,
                                        sizeof(options),
                                        alpha,
                                        order,
                                        derivative,
                                        precision(scalar),
                                        backend(backend_name),
                                        flags};
    ew_kernel*                  pointer = nullptr;
    check(factory(&options, &pointer));
    return std::make_shared<Kernel>(pointer);
}

}  // namespace

PYBIND11_MODULE(_core, m)
{
    if (ew_abi_version() != EW_ABI_VERSION) throw std::runtime_error("libewald C ABI mismatch");
    m.doc() = "Prepared Ewald evaluation through the public C API.";
    py::enum_<ew_fft_transform>(m, "FftTransform")
        .value("complex", EW_FFT_COMPLEX)
        .value("real", EW_FFT_REAL);
    py::enum_<ew_mesh_differentiation>(m, "MeshDifferentiation")
        .value("spectral", EW_DIFFERENTIATION_SPECTRAL)
        .value("mesh_weights", EW_DIFFERENTIATION_MESH_WEIGHTS);
    py::enum_<ew_stage>(m, "Stage")
        .value("complete", EW_COMPLETE)
        .value("real_space", EW_REAL_SPACE)
        .value("reciprocal_space", EW_RECIPROCAL_SPACE)
        .value("self_correction", EW_SELF_CORRECTION)
        .value("zero_mode", EW_ZERO_MODE);
    py::enum_<ew_write_mode>(m, "WriteMode").value("overwrite", EW_OVERWRITE).value("add", EW_ADD);
    py::class_<Executor>(m, "Executor")
        .def(py::init<const std::string&, std::size_t, py::object, std::uintptr_t>(),
             py::arg("backend") = "openmp",
             py::kw_only(),
             py::arg("threads") = 0,
             py::arg("device")  = py::none(),
             py::arg("stream")  = 0)
        .def("synchronize", &Executor::synchronize)
        .def_property_readonly(
            "backend", [](const Executor& e) { return e.backend == EW_CUDA ? "cuda" : "openmp"; })
        .def_readonly("device", &Executor::device)
        .def_readonly("stream", &Executor::stream);
    py::class_<ew_kernel_capabilities>(m, "KernelCapabilities")
        .def_readonly("minimum_mesh_weight_spline_order",
                      &ew_kernel_capabilities::minimum_mesh_weight_spline_order)
        .def_readonly("maximum_spline_order", &ew_kernel_capabilities::maximum_spline_order)
        .def_property_readonly("spatial_derivative_bundles",
                               [](const ew_kernel_capabilities& c)
                               { return bool(c.spatial_derivative_bundles); })
        .def_property_readonly("reciprocal_strain",
                               [](const ew_kernel_capabilities& c)
                               { return bool(c.reciprocal_strain); })
        .def_property_readonly(
            "differentiation_modes",
            [](const ew_kernel_capabilities& c)
            {
                py::tuple modes(c.minimum_mesh_weight_spline_order &&
                                        c.minimum_mesh_weight_spline_order <= c.maximum_spline_order
                                    ? 2
                                    : 1);
                modes[0] = py::cast(EW_DIFFERENTIATION_SPECTRAL);
                if (modes.size() == 2) modes[1] = py::cast(EW_DIFFERENTIATION_MESH_WEIGHTS);
                return modes;
            });
    py::class_<Kernel, std::shared_ptr<Kernel>>(m, "Kernel")
        .def_property_readonly("capabilities",
                               [](const Kernel& k)
                               {
                                   ew_kernel_capabilities result{};
                                   check(ew_kernel_get_capabilities(k.handle.get(), &result));
                                   return result;
                               })
        .def_static(
            "from_address",
            [](std::uintptr_t address, py::object owner)
            {
                return std::make_shared<Kernel>(reinterpret_cast<ew_kernel*>(address),
                                                std::move(owner));
            },
            py::arg("address"),
            py::kw_only(),
            py::arg("owner"),
            "Transfer one ew_kernel reference from a compiled factory; owner keeps its module "
            "loaded.")
        .def_property_readonly("dtype", [](const Kernel& k) { return dtype(k.info.scalar_type); })
        .def_property_readonly("backend",
                               [](const Kernel& k)
                               { return k.info.backend == EW_CUDA ? "cuda" : "openmp"; })
        .def_property_readonly("source_shape",
                               [](const Kernel& k)
                               { return shape(k.info.source_rank, k.info.source_shape); })
        .def_property_readonly("result_shape",
                               [](const Kernel& k)
                               { return shape(k.info.result_rank, k.info.result_shape); })
        .def(
            "spatial_derivative_bundle",
            [](const Kernel& base, std::size_t order)
            {
                ew_kernel* pointer = nullptr;
                check(
                    ew_kernel_spatial_derivative_bundle_create(base.handle.get(), order, &pointer));
                return std::make_shared<Kernel>(pointer, base.owner);
            },
            py::arg("order") = 1);
    m.def(
        "MultipoleKernel",
        [](double             alpha,
           unsigned           order,
           unsigned           derivative,
           const std::string& representation,
           py::object         scalar,
           const std::string& backend_name,
           bool               strain,
           const std::string& convention,
           const std::string& result_convention)
        {
            MultipoleFactory factory = nullptr;
            if (representation == "cartesian")
#if LIBEWALD_PYTHON_HAS_CARTESIAN
                factory = ew_cartesian_multipole_create;
#else
                unsupported("The Cartesian multipole C API extension is disabled");
#endif
            else if (representation == "symmetric")
#if LIBEWALD_PYTHON_HAS_SYMMETRIC
                factory = ew_symmetric_multipole_create;
#else
                unsupported("The symmetric multipole C API extension is disabled");
#endif
            else if (representation == "tesseral")
#if LIBEWALD_PYTHON_HAS_TESSERAL
                factory = ew_tesseral_multipole_create;
#else
                unsupported("The tesseral multipole C API extension is disabled");
#endif
            else
                throw py::value_error("unknown multipole representation");
            return make_multipole(factory,
                                  alpha,
                                  order,
                                  derivative,
                                  scalar,
                                  backend_name,
                                  strain,
                                  convention,
                                  result_convention);
        },
        py::arg("alpha"),
        py::arg("multipole_order")  = 1,
        py::arg("derivative_order") = 0,
        py::kw_only(),
        py::arg("representation")    = "symmetric",
        py::arg("dtype")             = py::none(),
        py::arg("backend")           = "openmp",
        py::arg("strain")            = false,
        py::arg("convention")        = "physical_potential",
        py::arg("result_convention") = "potential_derivative",
        "Multipole potential or its Cartesian derivatives. Order 0 is scalar; "
        "order 1 is grad(phi). result_convention='electric_field' negates "
        "all results and requires order >= 1; order 2 then returns grad(E). "
        "Symmetric/tesseral results are packed for positive orders.");
    m.def(
        "CoulombPotentialKernel",
        [](double alpha, py::object scalar, const std::string& name, bool strain)
        {
            scalar = default_dtype(std::move(scalar), name);
#if !LIBEWALD_PYTHON_HAS_SCALAR
            unsupported("The scalar C API extension is disabled");
#else
            ew_kernel*                pointer = nullptr;
            ew_coulomb_kernel_options options{
                EW_ABI_VERSION,
                sizeof(options),
                alpha,
                precision(scalar),
                backend(name),
                strain ? static_cast<unsigned>(EW_KERNEL_STRAIN) : 0u};
            check(ew_coulomb_create(&options, &pointer));
            return std::make_shared<Kernel>(pointer);
#endif
        },
        py::arg("alpha"),
        py::kw_only(),
        py::arg("dtype")   = py::none(),
        py::arg("backend") = "openmp",
        py::arg("strain")  = false);
    m.def(
        "YukawaChargeKernel",
        [](double alpha, double kappa, py::object scalar, const std::string& name, bool strain)
        {
            scalar = default_dtype(std::move(scalar), name);
#if !LIBEWALD_PYTHON_HAS_SCALAR
            unsupported("The scalar C API extension is disabled");
#else
            ew_kernel*               pointer = nullptr;
            ew_yukawa_kernel_options options{EW_ABI_VERSION,
                                             sizeof(options),
                                             alpha,
                                             kappa,
                                             precision(scalar),
                                             backend(name),
                                             strain ? static_cast<unsigned>(EW_KERNEL_STRAIN) : 0u};
            check(ew_yukawa_create(&options, &pointer));
            return std::make_shared<Kernel>(pointer);
#endif
        },
        py::arg("alpha"),
        py::arg("kappa"),
        py::kw_only(),
        py::arg("dtype")   = py::none(),
        py::arg("backend") = "openmp",
        py::arg("strain")  = false);
    m.def(
        "spatial_derivative_channel_count",
        [](std::size_t order) { return ew_spatial_derivative_channel_count(order); },
        py::arg("max_derivative_order"));
    m.def(
        "spatial_derivative_channel",
        [](std::size_t max_order, const std::array<std::size_t, 3>& index)
        {
            std::size_t channel = 0;
            check(ew_spatial_derivative_channel(max_order, index.data(), &channel));
            return channel;
        },
        py::arg("max_derivative_order"),
        py::arg("index"));
    py::class_<Context, std::shared_ptr<Context>>(m, "Context")
        .def_static(
            "from_address",
            [](std::uintptr_t address, py::object owner)
            {
                return std::make_shared<Context>(reinterpret_cast<ew_context*>(address),
                                                 std::move(owner));
            },
            py::arg("address"),
            py::kw_only(),
            py::arg("owner"),
            "Transfer an ew_context pointer and retain its factory module.");
    py::class_<MultipoleContext, Context, std::shared_ptr<MultipoleContext>>(
        m, "MultipoleZeroModeContext")
        .def(py::init<const std::array<double, 3>&, double, double, const py::object&>(),
             py::arg("total_dipole"),
             py::arg("volume"),
             py::arg("external_permittivity") = std::numeric_limits<double>::infinity(),
             py::kw_only(),
             py::arg("dtype") = "float64")
        .def("update",
             &MultipoleContext::update,
             py::arg("total_dipole"),
             py::arg("volume"),
             py::arg("external_permittivity") = std::numeric_limits<double>::infinity());
    py::class_<YukawaContext, Context, std::shared_ptr<YukawaContext>>(m, "YukawaZeroModeContext")
        .def(py::init<double, double, const py::object&>(),
             py::arg("total_charge"),
             py::arg("volume"),
             py::kw_only(),
             py::arg("dtype") = "float64")
        .def("update", &YukawaContext::update, py::arg("total_charge"), py::arg("volume"));
    m.def(
        "minimum_particle_mesh_grid",
        [](const py::object& lattice, double cutoff)
        {
            const auto                 c = cell(lattice);
            std::array<std::size_t, 3> result{};
            check(ew_minimum_particle_mesh_grid(&c, cutoff, result.data()));
            return py::make_tuple(result[0], result[1], result[2]);
        },
        py::arg("cell"),
        py::arg("reciprocal_cutoff"));
    py::class_<VerletNeighbors>(m, "VerletNeighborList")
        .def(py::init<const py::object&, const std::string&>(),
             py::kw_only(),
             py::arg("dtype")   = py::none(),
             py::arg("backend") = "openmp")
        .def("rebuild",
             &VerletNeighbors::rebuild,
             py::arg("cell"),
             py::arg("positions"),
             py::arg("cutoff"),
             py::arg("skin"),
             py::arg("executor"))
        .def("needs_rebuild",
             &VerletNeighbors::needs_rebuild,
             py::arg("cell"),
             py::arg("positions"),
             py::arg("cutoff"),
             py::arg("executor"));
    py::class_<Workspace>(
        m, "Workspace", "Reusable scratch; create with plan.make_workspace(executor).");
    py::class_<ReciprocalStrainWorkspace>(m, "ReciprocalStrainWorkspace");
    py::class_<ReciprocalStrainHandle>(m, "PreparedReciprocalStrain")
        .def(py::init<const py::object&,
                      std::shared_ptr<Kernel>,
                      double,
                      const Executor&,
                      std::array<std::size_t, 3>,
                      std::size_t,
                      const py::object&,
                      ew_fft_transform>(),
             py::arg("cell"),
             py::arg("kernel"),
             py::arg("reciprocal_cutoff"),
             py::arg("executor"),
             py::kw_only(),
             py::arg("grid"),
             py::arg("spline_order") = 4,
             py::arg("weights")      = py::none(),
             py::arg("transform")    = EW_FFT_COMPLEX)
        .def("make_workspace", &ReciprocalStrainHandle::make_workspace, py::arg("executor"))
        .def("evaluate_into",
             &ReciprocalStrainHandle::evaluate,
             py::arg("source_plan"),
             py::arg("source_workspace"),
             py::arg("target_plan"),
             py::arg("target_workspace"),
             py::arg("output"),
             py::arg("workspace"),
             py::arg("executor"),
             "Overwrite a (3,3) global strain contraction. No energy prefactor, sign or transpose "
             "is applied.");
    py::class_<PreparedPlanHandle>(m, "PreparedPlan")
        .def(py::init<const py::object&,
                      std::vector<std::shared_ptr<Kernel>>,
                      double,
                      double,
                      const Executor&,
                      const py::object&,
                      std::size_t,
                      std::size_t,
                      ew_fft_transform,
                      ew_mesh_differentiation>(),
             py::arg("cell"),
             py::arg("kernels"),
             py::arg("real_cutoff"),
             py::arg("reciprocal_cutoff"),
             py::arg("executor"),
             py::kw_only(),
             py::arg("grid")            = py::none(),
             py::arg("spline_order")    = 4,
             py::arg("fft_threads")     = 1,
             py::arg("transform")       = EW_FFT_COMPLEX,
             py::arg("differentiation") = EW_DIFFERENTIATION_SPECTRAL)
        .def("assign_source_spectrum",
             &PreparedPlanHandle::assign_source_spectrum,
             py::arg("positions"),
             py::arg("sources"),
             py::arg("workspace"),
             py::arg("executor"),
             "Assign and forward-transform only. Retain the spectrum for a global reduction.")
        .def("make_workspace", &PreparedPlanHandle::make_workspace, py::arg("executor"))
        .def("update_cell",
             &PreparedPlanHandle::update_cell,
             py::arg("cell"),
             py::arg("executor"),
             py::kw_only(),
             py::arg("workspace") = nullptr)
        .def("evaluate_into",
             &PreparedPlanHandle::evaluate,
             py::arg("positions"),
             py::arg("sources"),
             py::arg("outputs"),
             py::arg("workspace"),
             py::arg("executor"),
             py::kw_only(),
             py::arg("contexts")  = py::none(),
             py::arg("neighbors") = py::none(),
             py::arg("stage")     = EW_COMPLETE,
             py::arg("write")     = EW_OVERWRITE,
             "Borrow buffers and evaluate ordered fields. CUDA is synchronized before returning.")
        .def_property_readonly("dtype",
                               [](const PreparedPlanHandle& p)
                               { return dtype(p.kernels.front()->info.scalar_type); })
        .def_property_readonly("source_shape",
                               [](const PreparedPlanHandle& p)
                               {
                                   const auto& i = p.kernels.front()->info;
                                   return shape(i.source_rank, i.source_shape);
                               })
        .def_property_readonly("result_shapes",
                               [](const PreparedPlanHandle& p)
                               {
                                   py::tuple result(p.kernels.size());
                                   for (std::size_t n = 0; n < p.kernels.size(); ++n)
                                   {
                                       const auto& i = p.kernels[n]->info;
                                       result[n]     = shape(i.result_rank, i.result_shape);
                                   }
                                   return result;
                               });
}
