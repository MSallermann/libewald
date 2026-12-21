#pragma once
#include "common.hpp"

namespace libewald::detail::c_api
{
/** Compile the existing executor-specific Verlet implementation behind a C handle. */
template <class R, class E>
class Neighbors final : public ew_neighbor_list
{
    VerletNeighborList<R, E> list_;
    int                      device_ = -1;
    bool                     built_  = false;
    static auto              positions(const ew_tensor_view& p, const ew_execution& e)
    {
        if (p.scalar_type != precision<R> || p.rank != 2 || !p.shape || !p.strides ||
            p.shape[1] != 3)
            throw std::invalid_argument(
                "Neighbor positions must have shape (N,3) and matching precision");
        memory(p.memory_space, p.device_id, e);
        if (reinterpret_cast<std::uintptr_t>(p.data) % alignof(R) || (p.shape[0] && !p.data) ||
            p.shape[0] > PTRDIFF_MAX)
            throw std::invalid_argument("Invalid position storage");
        std::array<std::ptrdiff_t, 2> strides{};
        for (std::size_t i = 0; i < 2; ++i)
        {
            if (p.strides[i] % sizeof(R)) throw std::invalid_argument("Invalid position stride");
            strides[i] = p.strides[i] / static_cast<std::ptrdiff_t>(sizeof(R));
        }
        return TensorFieldView<const R, 3>(static_cast<const R*>(p.data), p.shape[0], strides);
    }

   public:
    void rebuild(const ew_cell&        c,
                 const ew_tensor_view& p,
                 double                cutoff,
                 double                skin,
                 const ew_execution&   x) override
    {
        const auto e = executor<E>(x);
        list_.rebuild(cell<R>(c), positions(p, x), static_cast<R>(cutoff), static_cast<R>(skin), e);
        device_ = x.device_id;
        built_  = true;
    }
    bool needs_rebuild(const ew_cell&        c,
                       const ew_tensor_view& p,
                       double                cutoff,
                       const ew_execution&   x) const override
    {
        const auto e = executor<E>(x);
        return list_.needs_rebuild(cell<R>(c), positions(p, x), static_cast<R>(cutoff), e);
    }
    ew_neighbor_view view() const override
    {
        if (!built_) throw std::invalid_argument("Neighbor list has not been rebuilt");
        const auto v = list_.view();
        return {EW_CSR_IMAGE_NEIGHBORS,
                list_.particle_count(),
                v.offsets(),
                v.offset_stride() * static_cast<std::ptrdiff_t>(sizeof(std::size_t)),
                v.source_indices(),
                v.source_stride() * static_cast<std::ptrdiff_t>(sizeof(std::size_t)),
                v.translation_indices(),
                v.translation_stride() * static_cast<std::ptrdiff_t>(sizeof(std::size_t)),
                v.translations(),
                v.translation_count(),
                precision<R>,
                std::same_as<E, OpenMPExecutor> ? EW_HOST_MEMORY : EW_DEVICE_MEMORY,
                device_,
                v.reference_positions()};
    }
};
}  // namespace libewald::detail::c_api
