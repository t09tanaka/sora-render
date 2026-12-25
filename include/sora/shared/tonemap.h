// AgX display transform. The transform is by Troy Sobotka; matrices and the polynomial fit of
// the default contrast curve follow the widely used minimal formulation by Benjamin Wrensch
// (Copyright (c) 2024 Missing Deadlines, MIT License; see THIRD-PARTY-NOTICES).
#ifndef SORA_SHARED_TONEMAP_H
#define SORA_SHARED_TONEMAP_H

#include "sora/shared/vec.h"

namespace sora {

SORA_HD float agx_contrast(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 +
           0.1191f * x - 0.00232f;
}

SORA_HD float agx_encode(float x) {
    const float min_ev = -12.47393f;
    const float max_ev = 4.026069f;
    float ev = f_clamp(f_log2(f_max(x, 1e-10f)), min_ev, max_ev);
    return agx_contrast((ev - min_ev) / (max_ev - min_ev));
}

// Linear Rec. 709 scene radiance to display-encoded (sRGB-like) values in [0, 1].
SORA_HD Vec3 tonemap_agx(Vec3 c, float exposure_scale) {
    c = c * exposure_scale;
    Vec3 v = vec3(0.842479062253094f, 0.0423282422610123f, 0.0423756549057051f) * c.x +
             vec3(0.0784335999999992f, 0.878468636469772f, 0.0784336f) * c.y +
             vec3(0.0792237451477643f, 0.0791661274605434f, 0.879142973793104f) * c.z;
    v = vec3(agx_encode(v.x), agx_encode(v.y), agx_encode(v.z));
    Vec3 o = vec3(1.19687900512017f, -0.0528968517574562f, -0.0529716355144438f) * v.x +
             vec3(-0.0980208811401368f, 1.15190312990417f, -0.0980434501171241f) * v.y +
             vec3(-0.0990297440797205f, -0.0989611768448433f, 1.15107367264116f) * v.z;
    return vec3(f_clamp(o.x, 0.0f, 1.0f), f_clamp(o.y, 0.0f, 1.0f), f_clamp(o.z, 0.0f, 1.0f));
}

SORA_HD u32 quantize_unorm8(float x) { return (u32)(f_clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f); }

}  // namespace sora

#endif
