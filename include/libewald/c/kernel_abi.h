#ifndef LIBEWALD_KERNEL_ABI_H
#define LIBEWALD_KERNEL_ABI_H
/** @file c/kernel_abi.h
 * @brief Versioned extension boundary. Kernel authors normally use export.hpp.
 * Only C descriptors and opaque state pointers cross this interface. The module
 * providing callbacks must remain loaded until every derived plan/workspace is
 * destroyed. Callbacks return status codes and must never propagate exceptions.
 */
#include <libewald/c/api.h>
#ifdef __cplusplus
extern "C"
{
#endif
    /** @brief Type-erased kernel implementation descriptor. */
    typedef struct ew_kernel_implementation ew_kernel_implementation;
    /** @brief Report an extension error on the calling thread. */
    ew_status ew_report_error(ew_status status, const char* message);
    /** @brief Nonthrowing destruction in the module that allocated the object. */
    typedef void (*ew_destroy_fn)(void*);
    /** @brief Adopt custom context state on success; type_id is an application-defined schema name.
     * Schema identifiers must distinguish incompatible layouts, precision, and versions.
     * On failure ownership remains with the caller. On success destruction runs in
     * the module that supplied the callback. Context data stays on the host.
     */
    ew_status ew_context_adopt(
        const char* type_id, void* data, size_t size, ew_destroy_fn destroy, ew_context** result);
    /** @brief Borrow mutable context data after checking its schema and object size. */
    ew_status ew_context_data(ew_context* context, const char* type_id, size_t size, void** result);
    /** @brief Execution data passed to compiled stage implementations. */
    typedef struct
    {
        ew_backend backend;    ///< Execution backend.
        size_t     threads;    ///< OpenMP thread count; zero for CUDA.
        int        device_id;  ///< CUDA device ordinal; -1 for host storage.
        void*      stream;     ///< Borrowed CUDA stream, or NULL for the default stream/CPU.
    } ew_execution;
    /** @brief Internal field descriptor; tensor shape excludes particles, strides count scalar
     * elements. */
    typedef struct
    {
        void*            data;     ///< Borrowed logical-origin pointer.
        size_t           count;    ///< Number of particle tensors.
        size_t           rank;     ///< Tensor rank excluding the particle axis.
        const size_t*    shape;    ///< Host tensor extents, excluding particles.
        const ptrdiff_t* strides;  ///< Host scalar-element strides, including the particle axis.
    } ew_kernel_field;
    /** @brief Borrowed component-major FFT storage.
     * For EW_K_MODES and retained spectra, size counts interleaved complex values.
     * For EW_K_SCATTER/EW_K_GATHER, size counts logical spatial values, excluding
     * padding. geometry.transform selects interleaved complex storage or real
     * rows padded to 2*(grid[2]/2+1) scalars. Spatial components each contain
     * grid[0]*grid[1]*grid[2] logical values.
     */
    typedef struct
    {
        void*  data;  ///< Borrowed logical-origin pointer.
        size_t size;  ///< Logical spatial or complex spectral count, as specified by the operation.
    } ew_kernel_mesh;
    /** @brief Shared prepared geometry; arrays of vectors are packed xyz in the kernel precision.
     */
    typedef struct
    {
        ew_cell cell;          ///< Periodic lattice geometry.
        double  real_cutoff;   ///< Positive real-space truncation radius.
        size_t  grid[3];       ///< PME grid extents along the three fractional axes.
        size_t  spline_order;  ///< B-spline order 1..8; order 2 is trilinear.
        const void*
            host_wavevectors;  ///< Host packed xyz wavevectors; available only during preparation.
        size_t host_mode_count;  ///< Number of host wavevectors.
        const void*
            host_corrections;  ///< Host mesh correction factors; available only during preparation.
        size_t      host_correction_count;  ///< Number of host correction factors.
        const void* wavevectors;   ///< Executor-accessible packed xyz direct reciprocal vectors.
        size_t      mode_count;    ///< Number of direct reciprocal vectors.
        const void* translations;  ///< Executor-accessible packed xyz periodic image translations.
        size_t      translation_count;            ///< Number of periodic translations.
        const void* corrections;                  ///< Executor-accessible mesh correction factors.
        size_t      correction_count;             ///< Number of mesh correction factors.
        ew_fft_transform        transform;        ///< FFT storage and spectral extent.
        ew_mesh_differentiation differentiation;  ///< PME derivative strategy.
    } ew_kernel_geometry;
    /** @brief Coarse stage operations; never called once per particle or mesh point. */
    typedef enum
    {
        EW_K_PREPARE,
        EW_K_SCRATCH,
        EW_K_VALIDATE,
        EW_K_VALIDATE_SCRATCH,
        EW_K_STRUCTURE,
        EW_K_DIRECT,
        EW_K_SCATTER,
        EW_K_MODES,
        EW_K_GATHER,
        EW_K_LOCAL
    } ew_kernel_operation;
    /** @brief Arguments valid only for the duration of a callback. */
    typedef struct
    {
        const ew_kernel_geometry* geometry;   ///< Borrowed shared geometry for this call.
        const ew_execution*       execution;  ///< Explicit execution context for this call.
        void* prepared;  ///< Opaque prepared kernel state, NULL for a prototype call.
        void* scratch;   ///< Opaque per-workspace scratch state.
        int   mesh;      ///< Nonzero selects PME during preparation.
        int   first;     ///< Nonzero identifies the field owning shared structure-factor storage.
        ew_kernel_field positions;    ///< Borrowed Cartesian positions.
        ew_kernel_field sources;      ///< Borrowed source tensors.
        ew_kernel_field output;       ///< Borrowed writable output tensors.
        ew_kernel_mesh  input_mesh;   ///< Shared source FFT storage.
        ew_kernel_mesh  output_mesh;  ///< This field's contiguous component grids.
        const void*     factors;  ///< Shared source factors in the layout defined by export_kernel.
        const void*     context;  ///< Borrowed host zero-mode context.
        ew_neighbor_view neighbors;  ///< Explicit candidate rows for a real-space stage.
        ew_stage         stage;      ///< Requested local contribution.
        ew_write_mode    write;      ///< Overwrite or accumulation.
        void* result_object;  ///< Callback output: newly allocated preparation/scratch object.
        const void* result_factors;  ///< Callback output: borrowed shared structure-factor pointer.
    } ew_kernel_call;
    /** @brief Dispatch one whole stage and return a status without propagating exceptions. */
    typedef ew_status (*ew_kernel_invoke_fn)(void*, ew_kernel_operation, ew_kernel_call*);
    /** @brief Construct a derived spatial-derivative bundle from an exported kernel. */
    typedef ew_status (*ew_kernel_spatial_derivative_fn)(const ew_kernel_implementation*,
                                                         size_t      derivative_order,
                                                         ew_kernel** result);
    /** @brief Borrowed retained Fourier coefficients and their assignment metadata. */
    typedef struct
    {
        ew_kernel_mesh          coefficients;
        ew_cell                 cell;
        size_t                  grid[3];
        size_t                  components;
        size_t                  spline_order;
        ew_scalar_type          scalar_type;
        ew_backend              backend;
        int                     device_id;
        ew_fft_transform        transform;
        ew_mesh_differentiation differentiation;
    } ew_kernel_spectrum;
    /** @brief Compiled reduction state; all callbacks operate on whole reductions. */
    typedef struct
    {
        void*         object;
        ew_destroy_fn destroy;
        ew_status (*workspace)(const void*, const ew_execution*, void**);
        ew_destroy_fn destroy_workspace;
        ew_status (*evaluate)(const void*,
                              const ew_kernel_spectrum*,
                              const ew_kernel_spectrum*,
                              void*,
                              void*,
                              const ew_execution*);
    } ew_kernel_strain_implementation;
    typedef ew_status (*ew_kernel_strain_create_fn)(const void*,
                                                    const ew_cell*,
                                                    const ew_plan_options*,
                                                    const ew_tensor_view*,
                                                    const ew_execution*,
                                                    ew_kernel_strain_implementation*);
    /** @brief Preparation-only differential mesh channel metadata.
     * Query with NULL signature buffers and zero capacities to obtain sizes.
     * A second call copies signatures into caller-owned host buffers in the
     * kernel precision. Counts measure scalars. Signatures describe channel
     * meaning and must compare equal before two kernels can share assignment.
     */
    typedef struct
    {
        size_t source_components;
        size_t result_components;
        void*  source_signature;
        size_t source_capacity;
        size_t source_size;
        void*  result_signature;
        size_t result_capacity;
        size_t result_size;
    } ew_kernel_mesh_layout;
    typedef ew_status (*ew_kernel_mesh_layout_fn)(const void*,
                                                  ew_mesh_differentiation,
                                                  ew_kernel_mesh_layout*);
    /** @brief Factory-produced kernel implementation descriptor, copied by adoption. */
    struct ew_kernel_implementation
    {
        uint32_t       abi_version;  ///< Set to EW_ABI_VERSION.
        size_t         struct_size;  ///< Set to sizeof(ew_kernel_implementation).
        ew_kernel_info info;  ///< Precision, executor and tensor shapes of the compiled kernel.
        const char* context_type;  ///< Stable context schema name, including precision and version.
        size_t      context_size;  ///< Size in bytes of the context object.
        size_t context_alignment;  ///< Required context pointer alignment, a nonzero power of two.
        int    empty_context;      ///< Nonzero permits a NULL context.
        void*  object;  ///< Owned kernel prototype, transferred only on successful adoption.
        ew_kernel_invoke_fn invoke;  ///< Whole-stage dispatch callback; must catch all exceptions.
        ew_destroy_fn
            destroy_object;  ///< Destroy the prototype in its originating module; must not throw.
        ew_destroy_fn destroy_prepared;  ///< Destroy prepared state in its originating module; must
                                         ///< not throw.
        ew_destroy_fn
            destroy_scratch;  ///< Destroy scratch state in its originating module; must not throw.
        ew_kernel_spatial_derivative_fn
            spatial_derivative_bundle;  ///< Optional derivative-bundle constructor.
        ew_kernel_strain_create_fn
                                 reciprocal_strain;  ///< Optional global Fourier reduction factory.
        ew_kernel_mesh_layout_fn mesh_layout;        ///< Optional for spectral-only kernels.
        size_t
            mesh_weight_min_spline_order;  ///< Zero if unsupported; otherwise minimum spline order.
    };
    /** @brief Adopt compiled kernel state on success; on failure the caller retains ownership. */
    ew_status ew_kernel_adopt(const ew_kernel_implementation* implementation, ew_kernel** result);
    /** @brief Borrow the copied implementation descriptor while retaining its kernel handle. */
    ew_status ew_kernel_implementation_get(const ew_kernel*          kernel,
                                           ew_kernel_implementation* result);
#ifdef __cplusplus
}
#endif
#endif
