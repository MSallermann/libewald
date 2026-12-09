#pragma once
#include <libewald/c_api/kernel_abi.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

struct ew_kernel
{
    std::atomic<std::size_t> references{1};
    ew_kernel_implementation implementation{};
    std::vector<std::size_t> source_shape, result_shape;
    std::string              context_type;
    ~ew_kernel()
    {
        if (implementation.object) implementation.destroy_object(implementation.object);
    }
};
struct ew_context
{
    std::string   schema;
    void*         data    = nullptr;
    std::size_t   size    = 0;
    ew_destroy_fn destroy = nullptr;
    ~ew_context()
    {
        if (destroy) destroy(data);
    }
};
struct ew_executor
{
    ew_execution execution;
};
struct ew_workspace
{
    virtual ~ew_workspace() = default;
};
struct ew_plan
{
    virtual ~ew_plan()                                                                = default;
    virtual std::unique_ptr<ew_workspace> workspace(const ew_execution&) const        = 0;
    virtual void                          update(const ew_cell&, const ew_execution&) = 0;
    virtual void                          evaluate(ew_stage,
                                                   const ew_tensor_view&,
                                                   const ew_tensor_view&,
                                                   const ew_output*,
                                                   std::size_t,
                                                   const ew_neighbor_view*,
                                                   ew_workspace&,
                                                   const ew_execution&,
                                                   ew_write_mode) const               = 0;
};
struct ew_neighbor_list
{
    virtual ~ew_neighbor_list() = default;
    virtual void rebuild(
        const ew_cell&, const ew_tensor_view&, double, double, const ew_execution&) = 0;
    virtual bool             needs_rebuild(const ew_cell&,
                                           const ew_tensor_view&,
                                           double,
                                           const ew_execution&) const               = 0;
    virtual ew_neighbor_view view() const                                           = 0;
};
std::unique_ptr<ew_neighbor_list> make_cpu_neighbors(ew_scalar_type);
std::unique_ptr<ew_plan>          make_cpu_plan(
    const ew_cell&, const ew_plan_options&, ew_kernel* const*, std::size_t, const ew_execution&);
ew_status cpu_kernel(unsigned kind,
                     double   alpha,
                     double   kappa,
                     unsigned order,
                     unsigned derivative,
                     ew_scalar_type,
                     unsigned flags,
                     ew_kernel**);
ew_status cpu_cartesian_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_symmetric_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_tesseral_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_scalar_kernel(unsigned, double, double, ew_scalar_type, unsigned, ew_kernel**);
#ifdef LIBEWALD_C_API_CUDA
std::unique_ptr<ew_neighbor_list> make_cuda_neighbors(ew_scalar_type);
std::unique_ptr<ew_plan>          make_cuda_plan(
    const ew_cell&, const ew_plan_options&, ew_kernel* const*, std::size_t, const ew_execution&);
ew_status cuda_kernel(unsigned kind,
                      double   alpha,
                      double   kappa,
                      unsigned order,
                      unsigned derivative,
                      ew_scalar_type,
                      unsigned flags,
                      ew_kernel**);
ew_status cuda_cartesian_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_symmetric_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_tesseral_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_scalar_kernel(unsigned, double, double, ew_scalar_type, unsigned, ew_kernel**);
void      validate_cuda(const ew_execution&);
void      synchronize_cuda(const ew_execution&);
#endif
