// What the kernels of both integrators share: ray tracing types and queue compaction.
//
// SORA_MOTION = 0 is the variant for scenes in which nothing moves while the shutter is open. It
// traverses an acceleration structure without motion, which is about 1.5 times faster.
#include <metal_stdlib>
#include <metal_raytracing>

#include "hal/metal/metal_types.h"

using namespace sora;
using metal::atomic_fetch_add_explicit;
using metal::atomic_load_explicit;
using metal::atomic_store_explicit;
using metal::atomic_uint;
using metal::memory_order_relaxed;

#if SORA_MOTION
typedef metal::raytracing::acceleration_structure<metal::raytracing::instancing, metal::raytracing::instance_motion>
    Tlas;
typedef metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing,
                                       metal::raytracing::instance_motion>
    Intersector;
#define SORA_AT_TIME(t) , t
#else
typedef metal::raytracing::acceleration_structure<metal::raytracing::instancing> Tlas;
typedef metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> Intersector;
#define SORA_AT_TIME(t)
#endif

static Intersector make_intersector(bool any_hit) {
    Intersector i;
    i.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    i.force_opacity(metal::raytracing::forced_opacity::opaque);
    i.accept_any_intersection(any_hit);
    return i;
}

static metal::raytracing::ray make_ray(Vec3 o, Vec3 d, float t_max) {
    return metal::raytracing::ray(metal::float3(o.x, o.y, o.z), metal::float3(d.x, d.y, d.z), 0.0f, t_max);
}

// Appends to a queue in two stages, so that a whole threadgroup touches the contended counter once:
// SIMD lanes are numbered by a prefix sum and added to a threadgroup counter, then one thread moves
// the queue by the total of the group. Every thread of the group must call this.
struct Appender {
    threadgroup atomic_uint* total;
    threadgroup u32* base;
    u32 lane;  // index of the thread in its threadgroup
};
static u32 append(Appender a, device atomic_uint* queue, u32 wanted) {
    if (a.lane == 0) atomic_store_explicit(a.total, 0u, memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const u32 before = metal::simd_prefix_exclusive_sum(wanted);
    const u32 sum = metal::simd_sum(wanted);
    u32 first = 0;
    if (metal::simd_is_first()) first = atomic_fetch_add_explicit(a.total, sum, memory_order_relaxed);
    first = metal::simd_broadcast_first(first);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (a.lane == 0) {
        const u32 all = atomic_load_explicit(a.total, memory_order_relaxed);
        *a.base = all > 0 ? atomic_fetch_add_explicit(queue, all, memory_order_relaxed) : 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return *a.base + first + before;
}
// The same without the threadgroup: only the SIMD group touches the counter together. For threadgroups of which few
// threads still have something to do, as the others need not stay for it.
static u32 append_simd(device atomic_uint* queue, u32 wanted) {
    const u32 before = metal::simd_prefix_exclusive_sum(wanted), sum = metal::simd_sum(wanted);
    u32 first = 0;
    if (metal::simd_is_first() && sum > 0) first = atomic_fetch_add_explicit(queue, sum, memory_order_relaxed);
    return metal::simd_broadcast_first(first) + before;
}
