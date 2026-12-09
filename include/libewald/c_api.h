#ifndef LIBEWALD_C_API_H
#define LIBEWALD_C_API_H
/** @file c_api.h
 * @brief C interface for prepared Ewald fields and individual contributions.
 * All descriptors and contexts are host objects. Tensor/neighbor values may be
 * host or CUDA memory as explicitly declared. No implicit transfers occur.
 */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C"
{
#endif
/** @brief Version of the C descriptor and kernel extension ABI. */
#define EW_ABI_VERSION 3u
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
        EW_ALL_PAIRS     = 0,
        EW_CSR_NEIGHBORS = 1
    } ew_neighbor_kind;
    /** @brief Reference-counted immutable compiled kernel. */
    typedef struct ew_kernel ew_kernel;
    /** @brief Owned host boundary context. */
    typedef struct ew_context ew_context;
    /** @brief Immutable prepared numerical data, except explicit cell updates. */
    typedef struct ew_plan ew_plan;
    /** @brief Independent mutable evaluation scratch. */
    typedef struct ew_workspace ew_workspace;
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
    /** @brief Explicit all-pairs or full directed CSR candidate rows, including self images.
     * CSR offsets has particle_count+1 entries; indices are source particle indices.
     * Rows must be duplicate-free and contain every candidate required by the cutoff.
     * Device CSR data is not downloaded or scanned. Storage is borrowed.
     */
    typedef struct
    {
        ew_neighbor_kind kind;            ///< All-pairs enumeration or explicit CSR rows.
        size_t           particle_count;  ///< Number of particles and target rows.
        const size_t*    offsets;         ///< Borrowed CSR row offsets; particle_count + 1 entries.
        const size_t*    indices;  ///< Borrowed source indices; offsets[particle_count] entries.
        ew_memory_space  memory_space;  ///< Address space containing the numerical values.
        int              device_id;     ///< CUDA device ordinal; -1 for host storage.
    } ew_neighbor_view;
    /** @brief Precision, cutoffs, and reciprocal algorithm fixed during preparation. */
    typedef struct
    {
        uint32_t       abi_version;        ///< Set to EW_ABI_VERSION.
        ew_scalar_type scalar_type;        ///< Scalar precision of numerical storage.
        ew_method      method;             ///< Direct reciprocal sum or particle mesh.
        double         real_cutoff;        ///< Positive real-space truncation radius.
        double         reciprocal_cutoff;  ///< Positive reciprocal-space truncation radius.
        size_t         grid[3];            ///< PME grid extents along the three fractional axes.
        size_t         spline_order;       ///< B-spline order 1..8; order 2 is trilinear.
        size_t         fft_threads;        ///< Positive FFTW thread count for PME; ignored by CUDA.
    } ew_plan_options;
    /** @brief Built-in kernel options, combined with bitwise OR. */
    typedef enum
    {
        EW_KERNEL_DEFAULT        = 0,
        EW_KERNEL_STRAIN         = 1,  ///< Append two cell-deformation axes to the result.
        EW_KERNEL_RAW_DERIVATIVE = 2   ///< Multipoles only: unsigned Cartesian derivatives.
    } ew_kernel_flags;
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
    /** @brief Built-in full Cartesian multipole field, with source order from
     * zero through the configured built-in maximum and spatial order 0..1. */
    ew_status ew_cartesian_multipole_kernel_create(double         alpha,
                                                   unsigned       source_order,
                                                   unsigned       derivative_order,
                                                   ew_scalar_type precision,
                                                   ew_backend     backend,
                                                   unsigned       flags,
                                                   ew_kernel**    result);
    /** @brief Built-in packed symmetric Cartesian multipole field, with source
     * order from zero through the configured built-in maximum and spatial order
     * 0..1. */
    ew_status ew_symmetric_multipole_kernel_create(double         alpha,
                                                   unsigned       source_order,
                                                   unsigned       derivative_order,
                                                   ew_scalar_type precision,
                                                   ew_backend     backend,
                                                   unsigned       flags,
                                                   ew_kernel**    result);
    /** @brief Built-in real tesseral multipole field with ``2*l+1`` source
     * components, for source order from zero through the configured built-in
     * maximum and spatial order 0..1. */
    ew_status ew_tesseral_multipole_kernel_create(double         alpha,
                                                  unsigned       source_order,
                                                  unsigned       derivative_order,
                                                  ew_scalar_type precision,
                                                  ew_backend     backend,
                                                  unsigned       flags,
                                                  ew_kernel**    result);
    /** @brief Create a zero-average Coulomb potential kernel; inputs must be neutral. */
    ew_status ew_coulomb_kernel_create(double         alpha,
                                       ew_scalar_type precision,
                                       ew_backend     backend,
                                       unsigned       flags,
                                       ew_kernel**    result);
    /** @brief Create a screened Coulomb potential kernel with positive alpha and kappa. */
    ew_status ew_yukawa_kernel_create(double         alpha,
                                      double         kappa,
                                      ew_scalar_type precision,
                                      ew_backend     backend,
                                      unsigned       flags,
                                      ew_kernel**    result);
    /** @brief Create/update multipole boundary data without reallocating on update. */
    ew_status ew_multipole_context_create(ew_scalar_type precision,
                                          const double   total_dipole[3],
                                          double         volume,
                                          double         permittivity,
                                          ew_context**   result);
    /** @brief Replace multipole boundary data without allocating. */
    ew_status ew_multipole_context_update(ew_context*  context,
                                          const double total_dipole[3],
                                          double       volume,
                                          double       permittivity);
    /** @brief Create Yukawa boundary data from total source and positive volume. */
    ew_status ew_yukawa_context_create(ew_scalar_type precision,
                                       double         total_source,
                                       double         volume,
                                       ew_context**   result);
    /** @brief Replace Yukawa boundary data without allocating. */
    ew_status ew_yukawa_context_update(ew_context* context, double total_source, double volume);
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
    /** @brief Allocate independent scratch for this preparation state. */
    ew_status ew_workspace_create(const ew_plan*     plan,
                                  const ew_executor* executor,
                                  ew_workspace**     result);
    /** @brief Release scratch after outstanding work has completed; NULL is accepted. */
    void ew_workspace_destroy(ew_workspace* workspace);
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
