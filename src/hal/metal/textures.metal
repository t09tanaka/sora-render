// The images of a scene as include/sora/shared/texture.h takes them. They are read texel by texel and interpolated by the
// shared code: the filter of the hardware has only 8 bits between two texels, and its sRGB is not that of the CPU.
struct GpuImage {
    metal::texture2d<float> map, spread_map;
    u32 width, height, levels, kind;

    Texel texel(u32 level, u32 x, u32 y) const {
        const metal::float4 v = map.read(metal::uint2(x, y), level);
        if ((kind & kTexelDirection) != 0u) return direction_texel(v.x, v.y);
        Texel t;
        t.color = vec3(v.x, v.y, v.z);
        if ((kind & kTexelSrgb) != 0u) t.color = vec3(srgb_to_linear(v.x), srgb_to_linear(v.y), srgb_to_linear(v.z));
        t.alpha = v.w;
        return t;
    }
    float spread(u32 level, u32 x, u32 y) const { return spread_map.read(metal::uint2(x, y), level - 1u).x; }
};
struct GpuImages {
    device const GpuTexture* list;
    GpuImage image(u32 i) const {
        const GpuTexture t = list[i];
        return {t.image, t.spread, t.width, t.height, t.levels, t.kind};
    }
};

// The image itself, at a point.
static Texel sample_texture(device const GpuTexture* textures, u32 index, Vec2 uv, bool clamp_rows) {
    return sample_level(GpuImages{textures}.image(index), 0u, uv, clamp_rows);
}

static Vec2 surface_uv(device const GpuInstance& in, u32 primitive, float b1, float b2) {
    if (!in.uvs) return vec2(0.0f, 0.0f);
    return Vec2(in.uvs[in.indices[primitive * 3]]) * (1.0f - b1 - b2) +
           Vec2(in.uvs[in.indices[primitive * 3 + 1]]) * b1 + Vec2(in.uvs[in.indices[primitive * 3 + 2]]) * b2;
}

// Only its alpha, for which the hardware fetches all four texels at once. The point that it gets is the corner between
// them, so that there is no doubt about which they are.
static float surface_alpha(device const GpuTexture* textures, u32 index, device const GpuInstance& in, u32 primitive, float b1,
                           float b2) {
    if ((textures[index].kind & kTexelOpaque) != 0u) return 1.0f;
    constexpr metal::sampler corners(metal::coord::normalized, metal::address::repeat, metal::filter::nearest);
    const GpuTexture texture = textures[index];
    const BilinearTap t = bilinear_tap(surface_uv(in, primitive, b1, b2), texture.width, texture.height, false);
    const metal::float2 corner = metal::float2(float(t.right), float(t.bottom)) / metal::float2(texture.width, texture.height);
    const metal::float4 a = texture.image.gather(corners, corner, metal::int2(0), metal::component::w);
    return f_lerp(f_lerp(a.w, a.z, t.fx), f_lerp(a.x, a.y, t.fx), t.fy);
}

// How the texture coordinates of a triangle change along its edges in the world.
static TriangleMap triangle_map(device const GpuInstance& in, u32 primitive, Vec3 edge1, Vec3 edge2) {
    TriangleMap t;
    t.edge1 = edge1;
    t.edge2 = edge2;
    t.uv1 = t.uv2 = vec2(0.0f, 0.0f);
    if (in.uvs) {
        const Vec2 uv0 = Vec2(in.uvs[in.indices[primitive * 3]]) * -1.0f;
        t.uv1 = Vec2(in.uvs[in.indices[primitive * 3 + 1]]) + uv0;
        t.uv2 = Vec2(in.uvs[in.indices[primitive * 3 + 2]]) + uv0;
    }
    return t;
}
