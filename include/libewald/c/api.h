#ifndef LIBEWALD_C_API_H
#define LIBEWALD_C_API_H
/** @file c/api.h
 * @brief C interface for prepared Ewald fields and individual contributions.
 * All descriptors and contexts are host objects. Tensor/neighbor values may be
 * host or CUDA memory as explicitly declared. No implicit transfers occur.
 * Built-in kernel constructors live in optional headers under
 * ``libewald/c/kernels``; this header contains only the generic evaluator ABI.
 */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C"
{
#endif
/** @brief Version of the C descriptor and kernel extension ABI. */
#define EW_ABI_VERSION 9u
    /** @brief Result of a C operation; details are available through ew_last_error(). */
    typedef enum
    {
        EW_OK               = 0,
        EW_INVALID_ARGUMENT = 1,
        EW_UNSUPPORTED      = 2,
        EW_FAILURE          = 3
    } ew_status;
    /** @brief Scalar representation. */
    typedef enum
    {
        EW_FLOAT32 = 0,
        EW_FLOAT64 = 1
    } ew_scalar_type;
    /** @brief Numerical execution backend. */
    typedef enum
    {
        EW_OPENMP = 0,
        EW_CUDA   = 1
    } ew_backend;
    /** @brief Reciprocal evaluation method. */
    typedef enum
    {
        EW_DIRECT = 0,
        EW_PME    = 1
    } ew_method;
    /** @brief PME FFT storage; zero preserves full complex transforms. */
    typedef enum
    {
        EW_FFT_COMPLEX = 0,
        EW_FFT_REAL    = 1
    } ew_fft_transform;
    /** @brief How PME spatial derivatives are evaluated. */
    typedef enum
    {
        EW_DIFFERENTIATION_SPECTRAL     = 0,
        EW_DIFFERENTIATION_MESH_WEIGHTS = 1
    } ew_mesh_differentiation;
    /** @brief Contribution to evaluate. */
    typedef enum
    {
        EW_COMPLETE         = 0,
        EW_REAL_SPACE       = 1,
        EW_RECIPROCAL_SPACE = 2,
        EW_SELF_CORRECTION  = 3,
        EW_ZERO_MODE        = 4
    } ew_stage;
    /** @brief How to combine results with existing output. */
    typedef enum
    {
        EW_OVERWRITE = 0,
        EW_ADD       = 1
    } ew_write_mode;
    /** @brief Memory address space. */
    typedef enum
    {
        EW_HOST_MEMORY   = 0,
        EW_DEVICE_MEMORY = 1
    } ew_memory_space;
    /** @brief Candidate-row representation. */
    typedef enum
    {
        EW_ALL_PAIRS           = 0,
        EW_CSR_IMAGE_NEIGHBORS = 1
    } ew_neighbor_kind;
    /** @brief Reference-counted immutable compiled kernel. */
    typedef struct ew_kernel ew_kernel;
    /** @brief Owned host boundary context. */
    typedef struct ew_context ew_context;
    /** @brief Immutable prepared numerical data, except explicit cell updates. */
    typedef struct ew_plan ew_plan;
    /** @brief Independent mutable evaluation scratch. */
    typedef struct ew_workspace ew_workspace;
    /** @brief Prepared global reciprocal field-strain contraction. */
    typedef struct ew_reciprocal_strain ew_reciprocal_strain;
    /** @brief Independent scratch for one reciprocal strain reduction. */
    typedef struct ew_reciprocal_strain_workspace ew_reciprocal_strain_workspace;
    /** @brief Explicit execution backend, device and borrowed stream. */
    typedef struct ew_executor ew_executor;
    /** @brief Owned executor-specific Verlet candidate storage. */
    typedef struct ew_neighbor_list ew_neighbor_list;
    /** @brief Row-major matrix whose columns are lattice vectors. */
    typedef struct
    {
        double lattice[9];  ///< Row-major lattice matrix; columns are lattice vectors.
    } ew_cell;
    /** @brief Borrowed tensor storage; shape includes the particle axis and strides are bytes.
     * Metadata need only survive the call. Values must survive synchronization.
     * Inputs are read-only despite the shared descriptor's void* member. Outputs must
     * have distinct component addresses and must not overlap inputs/other outputs.
     */
    typedef struct
    {
        void*            data;          ///< Borrowed logical-origin pointer.
        ew_scalar_type   scalar_type;   ///< Scalar precision of numerical storage.
        size_t           rank;          ///< Number of axes, including particles.
        const size_t*    shape;         ///< Host array of rank extents, including particles.
        const ptrdiff_t* strides;       ///< Host array of rank signed byte strides.
        ew_memory_space  memory_space;  ///< Address space containing the numerical values.
        int              device_id;     ///< CUDA device ordinal; -1 for host storage.
    } ew_tensor_view;
    /** @brief Pair an output with its kernel-specific host context, in kernel order. */
    typedef struct
    {
        ew_tensor_view    field;    ///< Writable output descriptor.
        const ew_context* context;  ///< Borrowed host zero-mode context.
    } ew_output;
    /** @brief Explicit all-pairs or full directed image-aware candidate rows.
     * Row offsets has particle_count+1 entries. Source and translation indices
     * are separate borrowed buffers and their signed strides are measured in
     * bytes, so interleaved or reversed caller-owned layouts are supported. The
     * translation table must cover the candidate cutoff used to build the list,
     * normally real cutoff plus skin. Device data is not downloaded or scanned.
     */
    typedef struct
    {
        ew_neighbor_kind kind;            ///< All-pairs or image-aware rows.
        size_t           particle_count;  ///< Number of particles and target rows.
        const size_t*    offsets;         ///< Borrowed row offsets at offsets[i*offsets_stride].
        ptrdiff_t        offsets_stride;  ///< Signed byte stride between row offsets.
        const size_t*    source_indices;  ///< Borrowed source indices for each image entry.
        ptrdiff_t        source_stride;   ///< Signed byte stride between source indices.
        const size_t*    translation_indices;  ///< Borrowed translation index for each entry.
        ptrdiff_t        translation_stride;   ///< Signed byte stride between translation indices.
        const void*      translations;         ///< Packed xyz Cartesian translations.
        size_t           translation_count;
        ew_scalar_type   translation_scalar_type;
        ew_memory_space  memory_space;    ///< Address space containing numerical values.
        int              device_id;       ///< CUDA device ordinal; -1 for host storage.
        const void* reference_positions;  ///< Optional packed xyz build positions, in translation
                                          ///< precision.
    } ew_neighbor_view;
    /** @brief Precision, cutoffs, and reciprocal algorithm fixed during preparation. */
    typedef struct
    {
        uint32_t         abi_version;        ///< Set to EW_ABI_VERSION.
        ew_scalar_type   scalar_type;        ///< Scalar precision of numerical storage.
        ew_method        method;             ///< Direct reciprocal sum or particle mesh.
        double           real_cutoff;        ///< Positive real-space truncation radius.
        double           reciprocal_cutoff;  ///< Positive reciprocal-space truncation radius.
        size_t           grid[3];            ///< PME grid extents along the three fractional axes.
        size_t           spline_order;       ///< B-spline order 1..8; order 2 is trilinear.
        size_t           fft_threads;  ///< Positive FFTW thread count for PME; ignored by CUDA.
        ew_fft_transform transform;    ///< PME FFT storage; ignored for direct sums.
        ew_mesh_differentiation differentiation;  ///< PME derivative strategy.
    } ew_plan_options;
    /** @brief Kernel metadata; returned shape pointers remain valid while the kernel lives. */
    typedef struct
    {
        ew_scalar_type scalar_type;   ///< Scalar precision of numerical storage.
        ew_backend     backend;       ///< Execution backend.
        size_t         source_rank;   ///< Source tensor rank, excluding the particle axis.
        size_t         result_rank;   ///< Result tensor rank, excluding the particle axis.
        const size_t*  source_shape;  ///< Source tensor extents; empty for a scalar.
        const size_t*  result_shape;  ///< Result tensor extents; empty for a scalar.
    } ew_kernel_info;
    /** @brief Optional kernel features, inspectable without preparing a plan.
     * Spectral differentiation is always supported. Mesh weights require a nonzero
     * minimum not exceeding maximum_spline_order, and an adequate selected order.
     */
    typedef struct
    {
        size_t minimum_mesh_weight_spline_order;  ///< Zero if no mesh decomposition.
        size_t maximum_spline_order;              ///< Maximum supported by the C plan API.
        int    spatial_derivative_bundles;
        int    reciprocal_strain;
    } ew_kernel_capabilities;
    /** @brief Last error on this host thread; valid until a subsequent error changes it. */
    const char* ew_last_error(void);
    /** @brief Return this library's extension ABI version. */
    uint32_t ew_abi_version(void);
    /** @brief Create an explicit execution context. CUDA stream is borrowed, not destroyed.
     * OpenMP requires device_id=-1 and stream=NULL. CUDA requires threads=0.
     */
    ew_status ew_executor_create(
        ew_backend backend, size_t threads, int device_id, void* stream, ew_executor** result);
    /** @brief Wait for all work on the supplied executor and report asynchronous failures. */
    ew_status ew_executor_synchronize(const ew_executor* executor);
    /** @brief Destroy the executor descriptor; does not destroy its borrowed stream. */
    void ew_executor_destroy(ew_executor* executor);
    /** @brief Retain/release immutable kernel handles; plans retain their own references. */
    void ew_kernel_retain(ew_kernel* kernel);
    /** @brief Release one kernel reference; NULL is accepted. */
    void ew_kernel_destroy(ew_kernel* kernel);
    /** @brief Borrow precision, backend and tensor-shape metadata. */
    ew_status ew_kernel_get_info(const ew_kernel* kernel, ew_kernel_info* result);
    /** @brief Query optional features and interpolation requirements. */
    ew_status ew_kernel_get_capabilities(const ew_kernel* kernel, ew_kernel_capabilities* result);
    /** @brief Construct a spatial-derivative bundle from a kernel that supports it. */
    ew_status ew_kernel_spatial_derivative_bundle_create(const ew_kernel* base,
                                                         size_t           derivative_order,
                                                         ew_kernel**      result);
    /** @brief Number of packed spatial derivative channels through ``order``; zero on overflow. */
    size_t ew_spatial_derivative_channel_count(size_t order);
    /** @brief Map an unordered Cartesian derivative index to a packed channel.
     * ``index[0..2]`` contains the x, y, and z derivative counts.  The result
     * is ``EW_INVALID_ARGUMENT`` when the requested order exceeds ``max_order``.
     */
    ew_status ew_spatial_derivative_channel(size_t       max_order,
                                            const size_t index[3],
                                            size_t*      channel);
    /** @brief Destroy a host context; NULL is accepted. */
    void ew_context_destroy(ew_context* context);
    /** @brief Create an empty list; rebuild explicitly before borrowing its rows. */
    ew_status ew_neighbor_list_create(ew_scalar_type     precision,
                                      ew_backend         backend,
                                      ew_neighbor_list** result);
    /** @brief Build full directed candidate rows for cutoff + skin, using the executor. */
    ew_status ew_neighbor_list_rebuild(ew_neighbor_list*     list,
                                       const ew_cell*        cell,
                                       const ew_tensor_view* positions,
                                       double                cutoff,
                                       double                skin,
                                       const ew_executor*    executor);
    /** @brief Check motion, geometry and cutoff using an explicit executor; CUDA synchronizes. */
    ew_status ew_neighbor_list_needs_rebuild(const ew_neighbor_list* list,
                                             const ew_cell*          cell,
                                             const ew_tensor_view*   positions,
                                             double                  cutoff,
                                             const ew_executor*      executor,
                                             int*                    result);
    /** @brief Borrow rows until the next rebuild or destruction; finish evaluations first. */
    ew_status ew_neighbor_list_get_view(const ew_neighbor_list* list, ew_neighbor_view* result);
    /** @brief Release owned neighbor storage after outstanding uses have completed. */
    void ew_neighbor_list_destroy(ew_neighbor_list* list);
    /** @brief Smallest odd PME grid representing all modes through the cutoff. */
    ew_status ew_minimum_particle_mesh_grid(const ew_cell* cell,
                                            double         reciprocal_cutoff,
                                            size_t         result[3]);
    /** @brief Prepare a runtime-sized list. The plan retains kernels, not the executor. */
    ew_status ew_plan_create(const ew_cell*         cell,
                             const ew_plan_options* options,
                             ew_kernel* const*      kernels,
                             size_t                 kernel_count,
                             const ew_executor*     executor,
                             ew_plan**              result);
    /** @brief Release a plan after outstanding work has completed; NULL is accepted. */
    void ew_plan_destroy(ew_plan* plan);
    /** @brief Transactional cell update. Finish outstanding uses first; recreate workspaces and
     * neighbors afterwards. */
    ew_status ew_plan_update_cell(ew_plan* plan, const ew_cell* cell, const ew_executor* executor);
    /** @brief Update the cell and refresh one workspace, retaining its FFT buffers.
     * Other workspaces and retained spectra become stale. Failure leaves the plan unchanged.
     */
    ew_status ew_plan_update_cell_with_workspace(ew_plan*           plan,
                                                 const ew_cell*     cell,
                                                 ew_workspace*      workspace,
                                                 const ew_executor* executor);
    /** @brief Allocate independent scratch for this preparation state. */
    ew_status ew_workspace_create(const ew_plan*     plan,
                                  const ew_executor* executor,
                                  ew_workspace**     result);
    /** @brief Release scratch after outstanding work has completed; NULL is accepted. */
    void ew_workspace_destroy(ew_workspace* workspace);
    /** @brief Assign and forward-transform sources without field inverse transforms.
     * Requires a PME plan. Retains the spectrum in workspace for subsequent global
     * reductions. A later assignment replaces it; cell updates invalidate it.
     * CUDA queues work on executor's stream without synchronizing.
     */
    ew_status ew_plan_assign_source_spectrum(const ew_plan*        plan,
                                             const ew_tensor_view* positions,
                                             const ew_tensor_view* sources,
                                             ew_workspace*         workspace,
                                             const ew_executor*    executor);
    /** @brief Prepare R_ab = sum_p target_p : d(field_p)/d(epsilon_ab) in Fourier space.
     * kernel is the ordinary field kernel, not its strain wrapper. options must
     * select PME. weights is a host tensor of kernel result shape (no particle
     * axis), copied during creation; NULL means all ones. Include target tensor
     * multiplicities and coupling prefactors exactly once in these weights or
     * the targets. No virial minus sign, half factor, or transpose is applied.
     * Recreate the preparation after a cell, kernel, cutoff, or mesh change.
     */
    ew_status ew_reciprocal_strain_create(const ew_cell*         cell,
                                          const ew_plan_options* options,
                                          const ew_kernel*       kernel,
                                          const ew_tensor_view*  weights,
                                          const ew_executor*     executor,
                                          ew_reciprocal_strain** result);
    void      ew_reciprocal_strain_destroy(ew_reciprocal_strain* reduction);
    ew_status ew_reciprocal_strain_workspace_create(const ew_reciprocal_strain*      reduction,
                                                    const ew_executor*               executor,
                                                    ew_reciprocal_strain_workspace** result);
    void      ew_reciprocal_strain_workspace_destroy(ew_reciprocal_strain_workspace* workspace);
    /** @brief Reduce retained source/target spectra directly into a (3,3) tensor.
     * Both PME workspaces must have current spectra from reciprocal evaluation or
     * ew_plan_assign_source_spectrum. Target plan source shape must match kernel
     * result shape. Both plans must match the preparation's cell/grid/spline order.
     * Output is contiguous, in executor memory, and overwritten. No inverse FFT,
     * particle interpolation, self, zero-mode, or real-space contribution occurs.
     * CUDA inputs, scratch, and output must outlive queued work; use the same stream
     * as assignment or establish ordering explicitly before reduction.
     */
    ew_status ew_reciprocal_strain_evaluate(const ew_reciprocal_strain*     reduction,
                                            const ew_plan*                  source_plan,
                                            const ew_workspace*             source_workspace,
                                            const ew_plan*                  target_plan,
                                            const ew_workspace*             target_workspace,
                                            const ew_tensor_view*           output,
                                            ew_reciprocal_strain_workspace* workspace,
                                            const ew_executor*              executor);
    /** @brief Submit complete evaluation or one contribution using reusable scratch.
     * CUDA execution is asynchronous. All metadata is validated before submission;
     * asynchronous failures are reported by ew_executor_synchronize(). Outputs are
     * bound in kernel order. Contexts are needed only for complete/zero-mode stages.
     * Neighbors are needed only for complete/real-space stages (NULL is allowed for
     * other stages). No numerical or descriptor allocation occurs during evaluation.
     */
    ew_status ew_evaluate(const ew_plan*          plan,
                          ew_stage                stage,
                          const ew_tensor_view*   positions,
                          const ew_tensor_view*   sources,
                          const ew_output*        outputs,
                          size_t                  output_count,
                          const ew_neighbor_view* neighbors,
                          ew_workspace*           workspace,
                          const ew_executor*      executor,
                          ew_write_mode           write_mode);
#ifdef __cplusplus
}
#endif
#endif
