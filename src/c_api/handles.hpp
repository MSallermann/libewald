#pragma once
#include <libewald/c/kernel_abi.h>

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
    virtual ~ew_plan()                                                                  = default;
    virtual std::unique_ptr<ew_workspace> workspace(const ew_execution&) const          = 0;
    virtual void                          update(const ew_cell&, const ew_execution&)   = 0;
    virtual void                          assign_spectrum(const ew_tensor_view&,
                                                          const ew_tensor_view&,
                                                          ew_workspace&,
                                                          const ew_execution&) const    = 0;
    virtual ew_kernel_spectrum spectrum(const ew_workspace&, const ew_execution&) const = 0;
    virtual void               evaluate(ew_stage,
                                        const ew_tensor_view&,
                                        const ew_tensor_view&,
                                        const ew_output*,
                                        std::size_t,
                                        const ew_neighbor_view*,
                                        ew_workspace&,
                                        const ew_execution&,
                                        ew_write_mode) const                            = 0;
};
struct ew_reciprocal_strain
{
    std::shared_ptr<const int>      identity = std::make_shared<const int>(0);
    std::shared_ptr<ew_kernel>      kernel;
    ew_kernel_strain_implementation implementation{};
    ~ew_reciprocal_strain()
    {
        if (implementation.object && implementation.destroy)
            implementation.destroy(implementation.object);
    }
};
struct ew_reciprocal_strain_workspace
{
    std::shared_ptr<const int> identity;
    std::shared_ptr<ew_kernel> kernel;
    void*                      state   = nullptr;
    ew_destroy_fn              destroy = nullptr;
    ~ew_reciprocal_strain_workspace()
    {
        if (state) destroy(state);
    }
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
#ifdef LIBEWALD_C_API_CUDA
std::unique_ptr<ew_neighbor_list> make_cuda_neighbors(ew_scalar_type);
std::unique_ptr<ew_plan>          make_cuda_plan(
    const ew_cell&, const ew_plan_options&, ew_kernel* const*, std::size_t, const ew_execution&);
void validate_cuda(const ew_execution&);
void synchronize_cuda(const ew_execution&);
#endif
