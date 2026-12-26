// A narrow street on a rainy night: street lamps in fog, wet cobbles with puddles, a lit shop behind glass, a tree with
// leaves cut out of their cards that glow in the light behind them, and brick walls. All images are computed here.
#include <algorithm>
#include <cmath>

#include "core/builtin_scenes.hpp"
#include "core/scene_builder.hpp"

namespace sora::scene {

namespace {

float random(std::uint32_t a, std::uint32_t b, std::uint32_t c) { return unit_float(pcg3d(a, b, c).x); }

float smooth(float edge0, float edge1, float x) {
    const float t = f_clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Smooth noise from 0 to 1 that repeats after `period` cells.
float noise(float x, float y, std::uint32_t period, std::uint32_t seed) {
    const float x0 = std::floor(x), y0 = std::floor(y);
    const auto cell = [&](float i, float j) {
        const auto wrap = [&](float v) { return static_cast<std::uint32_t>(static_cast<int>(v) + 1024 * static_cast<int>(period)) % period; };
        return random(wrap(i), wrap(j), seed);
    };
    const float fx = smooth(0, 1, x - x0), fy = smooth(0, 1, y - y0);
    return f_lerp(f_lerp(cell(x0, y0), cell(x0 + 1, y0), fx), f_lerp(cell(x0, y0 + 1), cell(x0 + 1, y0 + 1), fx), fy);
}

template <class Color>  // (u, v) from the lower left corner to a Texel
TextureDesc paint(std::uint32_t width, std::uint32_t height, Color color) {
    TextureDesc t{width, height, {}, {}};
    t.linear.reserve(std::size_t{width} * height * 4);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x) {
            const Texel c = color((static_cast<float>(x) + 0.5f) / static_cast<float>(width),
                                  1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(height));
            t.linear.insert(t.linear.end(), {c.color.x, c.color.y, c.color.z, c.alpha});
        }
    return t;
}

// Blocks in rows, every other one shifted by half a block, that repeat after columns x rows of them.
struct Block {
    float shade;  // random, of the whole block
    float edge;   // distance to the joint, as a fraction of the block's height
};
Block block_at(float u, float v, std::uint32_t columns, std::uint32_t rows, float aspect, std::uint32_t seed) {
    const float y = v * static_cast<float>(rows), row = std::floor(y);
    const auto r = static_cast<std::uint32_t>(row) % rows;
    const float x = u * static_cast<float>(columns) + (r % 2 == 0 ? 0.0f : 0.5f), column = std::floor(x);
    const float fx = x - column, fy = y - row;
    return {random(static_cast<std::uint32_t>(column) % columns, r, seed),
            std::min(std::min(fx, 1 - fx) * aspect, std::min(fy, 1 - fy))};
}

constexpr float kBrickTile = 1.6f;    // metres that one image of bricks covers
constexpr float kStreetTile = 8.0f;   // and one of the street
constexpr std::uint32_t kStones = 40;  // cobbles along that, 20 cm each

// Zero on the stones, one where water stands.
float puddle(float u, float v) {
    const float n = 0.65f * noise(u * 5, v * 5, 5, 71) + 0.35f * noise(u * 13, v * 13, 13, 72);
    return smooth(0.53f, 0.60f, n);
}
Texel street_color(float u, float v) {
    const Block b = block_at(u, v, kStones, kStones, 1.0f, 11);
    const float stone = smooth(0.03f, 0.13f, b.edge) * (0.55f + 0.45f * b.shade);
    const float grain = 0.8f + 0.4f * noise(u * 256, v * 256, 256, 12);
    const Vec3 dry = lerp(vec3(0.018f), vec3(0.15f, 0.145f, 0.14f), stone) * grain;
    return {lerp(dry, dry * 0.35f, puddle(u, v)), 1.0f};
}
Texel street_roughness(float u, float v) {
    const Block b = block_at(u, v, kStones, kStones, 1.0f, 11);
    const float wet = f_lerp(0.62f, 0.26f + 0.16f * b.shade, smooth(0.03f, 0.16f, b.edge));
    return {vec3(f_lerp(wet, 0.05f, puddle(u, v))), 1.0f};
}

// Heights, where one is the top of a stone. The water lies flat over whatever is below it.
Texel street_height(float u, float v) {
    const Block b = block_at(u, v, kStones, kStones, 1.0f, 11);
    const float dome = smooth(0.0f, 0.30f, b.edge) * (0.8f + 0.2f * b.shade);
    const float grain = 0.10f * noise(u * 256, v * 256, 256, 13) + 0.12f * noise(u * 120, v * 120, 120, 14);
    return {vec3(f_lerp(dome + grain, 0.9f, puddle(u, v))), 1.0f};
}

Texel brick_color(float u, float v) {
    const Block b = block_at(u, v, 8, 24, 3.0f, 21);
    const Vec3 clay = lerp(vec3(0.20f, 0.060f, 0.036f), vec3(0.36f, 0.135f, 0.08f), b.shade);
    const float grain = 0.75f + 0.5f * noise(u * 96, v * 96, 96, 22);
    return {lerp(vec3(0.16f, 0.15f, 0.14f), clay, smooth(0.05f, 0.12f, b.edge)) * grain, 1.0f};
}
Texel brick_roughness(float u, float v) {
    const Block b = block_at(u, v, 8, 24, 3.0f, 21);
    return {vec3(f_lerp(0.9f, 0.38f + 0.3f * b.shade, smooth(0.05f, 0.12f, b.edge))), 1.0f};
}

Texel brick_height(float u, float v) {
    const Block b = block_at(u, v, 8, 24, 3.0f, 21);
    const float face = smooth(0.03f, 0.14f, b.edge) * (0.85f + 0.15f * b.shade);
    return {vec3(face + 0.16f * noise(u * 96, v * 96, 96, 23) + 0.10f * noise(u * 192, v * 192, 192, 24)), 1.0f};
}

Texel checker(float u, float v) {
    const bool dark = (u < 0.5f) != (v < 0.5f);
    return {dark ? vec3(0.02f, 0.05f, 0.045f) : vec3(0.42f, 0.40f, 0.34f), 1.0f};
}

// A house front with 6 x 8 windows, some of them lit.
Texel house_light(float u, float v) {
    const float x = u * 6, y = v * 8, fx = x - std::floor(x), fy = y - std::floor(y);
    const auto i = static_cast<std::uint32_t>(x), j = static_cast<std::uint32_t>(y);
    const bool pane = fx > 0.28f && fx < 0.72f && fy > 0.25f && fy < 0.8f && std::abs(fx - 0.5f) > 0.02f;
    const float lit = random(i, j, 33);
    if (!pane || lit < 0.55f) return {vec3(0.0f), 1.0f};
    return {lerp(vec3(1.0f, 0.55f, 0.22f), vec3(0.55f, 0.75f, 1.0f), lit > 0.9f ? 1.0f : 0.0f) * (0.4f + 0.6f * fy), 1.0f};
}

Texel leaf(float u, float v) {
    const float x = std::abs(u - 0.5f), half_width = 0.36f * std::pow(std::sin(kPi * f_clamp(v, 0.0f, 1.0f)), 0.8f) * (1.15f - 0.5f * v);
    const float vein = smooth(0.0f, 0.03f, x) * (0.8f + 0.2f * std::abs(std::sin((v - x) * 40)));
    return {lerp(vec3(0.20f, 0.26f, 0.07f), vec3(0.07f, 0.17f, 0.035f), vein), x < half_width ? 1.0f : 0.0f};
}

// One mesh of many small rectangles, each with the whole image on it.
void add_card(Mesh& m, Vec3 centre, Vec3 half_u, Vec3 half_v) {
    const auto first = static_cast<std::uint32_t>(m.positions.size());
    m.positions.insert(m.positions.end(), {centre - half_u - half_v, centre + half_u - half_v, centre + half_u + half_v,
                                           centre - half_u + half_v});
    m.uvs.insert(m.uvs.end(), {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
    for (std::uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) m.indices.push_back(first + i);
}

Vec3 random_direction(std::uint32_t i, std::uint32_t seed) {
    const float z = 2 * random(i, 1, seed) - 1, phi = 2 * kPi * random(i, 2, seed), r = std::sqrt(1 - z * z);
    return {r * std::cos(phi), z, r * std::sin(phi)};
}

Mesh crown(std::uint32_t leaves) {
    Mesh m;
    for (std::uint32_t i = 0; i < leaves; ++i) {
        // Clumps around the ends of branches.
        const std::uint32_t branch = i % 23;
        const Vec3 tip = random_direction(branch, 41) * vec3(0.95f, 0.75f, 0.95f) * (0.55f + 0.45f * random(branch, 3, 41));
        const Vec3 at = tip + random_direction(i, 42) * (0.42f * std::cbrt(random(i, 3, 42)));
        const Frame f = make_frame(random_direction(i, 43));
        const float size = 0.055f + 0.035f * random(i, 4, 42);
        add_card(m, at, f.s * size, f.t * (size * 1.5f));
    }
    return m;
}

// Streaks that a drop leaves while the shutter is open, facing the camera.
Mesh rain(std::uint32_t drops, Vec3 low, Vec3 high) {
    Mesh m;
    for (std::uint32_t i = 0; i < drops; ++i) {
        const Vec3 at = low + (high - low) * vec3(random(i, 0, 51), random(i, 1, 51), random(i, 2, 51));
        const float half_length = 0.09f + 0.09f * random(i, 3, 51);
        add_card(m, at, {0.003f, 0, 0}, vec3(0.06f, 1.0f, 0.0f) * half_length);
    }
    return m;
}

}  // namespace

Program make_cinema_rain() {
    Builder b;
    const Mesh box = make_box();
    const auto sphere = b.mesh(make_sphere(3));

    // A box given by two corners, with an image that covers `tile` metres.
    const auto block = [&](Vec3 low, Vec3 high, Handle<MaterialDesc> material, float tile = 1.0f) {
        Mesh m = box_mapped(box, high - low);
        for (Vec2& uv : m.uvs) uv = uv * (1.0f / tile);
        b.instance(b.mesh(std::move(m)), material, translation((low + high) * 0.5f));
    };
    // `relief` is the height of the bumps in metres on an image that covers `tile` metres. `film` is the water on it.
    const auto textured = [&](TextureDesc color, TextureDesc roughness, const TextureDesc& height, float relief,
                              float tile, float film) {
        MaterialDesc m = make_material(vec3(1.0f), 1.0f);
        m.normal_tex = b.texture(normals_from_height(height, relief / tile * static_cast<float>(height.width)));
        m.clearcoat = film;
        m.clearcoat_roughness = 0.12f;
        m.base_color_tex = b.texture(std::move(color));
        m.roughness_tex = b.texture(std::move(roughness));
        return b.material(m);
    };

    const auto street = textured(paint(2048, 2048, street_color), paint(1024, 1024, street_roughness),
                                 paint(2048, 2048, street_height), 0.012f, kStreetTile, 0.6f);
    const auto brick = textured(paint(768, 768, brick_color), paint(384, 384, brick_roughness),
                                paint(768, 768, brick_height), 0.007f, kBrickTile, 0.25f);
    MaterialDesc tile_values = make_material(vec3(1.0f), 0.12f);
    tile_values.base_color_tex = b.texture(paint(64, 64, checker));
    const auto tiles = b.material(tile_values);
    const auto iron = b.material(make_material({0.03f, 0.032f, 0.035f}, 0.3f));
    const auto frame = b.material(make_material({0.05f, 0.11f, 0.09f}, 0.25f));
    const auto plaster = b.material(make_material({0.62f, 0.52f, 0.40f}, 0.9f));
    const auto wood = b.material(make_material({0.30f, 0.15f, 0.07f}, 0.4f));

    block({-9, -0.2f, -18}, {9, 0, 7}, street, kStreetTile);

    // The shop on the left: walls around a window, a room with goods behind it.
    constexpr float kWall = -2.5f, kNear = 0.6f, kFar = -4.0f, kSill = 0.65f, kLintel = 2.75f;
    block({kWall - 0.3f, 0, kNear}, {kWall, 9, 7}, brick, kBrickTile);
    block({kWall - 0.3f, 0, -18}, {kWall, 9, kFar}, brick, kBrickTile);
    block({kWall - 0.3f, kLintel, kFar}, {kWall, 9, kNear}, brick, kBrickTile);
    block({kWall - 0.3f, 0, kFar}, {kWall + 0.02f, kSill, kNear}, tiles, 0.3f);
    MaterialDesc window = make_glass(1.5f, {0.6f, 0.15f, 0.35f});
    window.thin = 1;  // the lamps in the shop shine through it
    block({kWall - 0.16f, kSill, kFar}, {kWall - 0.14f, kLintel, kNear}, b.material(window));
    for (float z : {kNear - 0.05f, -1.7f, kFar + 0.05f})
        block({kWall - 0.2f, kSill, z - 0.05f}, {kWall + 0.03f, kLintel, z + 0.05f}, frame);
    block({kWall - 0.2f, kSill - 0.04f, kFar}, {kWall + 0.12f, kSill + 0.04f, kNear}, frame);
    block({kWall - 0.2f, kLintel - 0.05f, kFar}, {kWall + 0.12f, kLintel + 0.25f, kNear}, frame);
    block({-5.6f, 0, kFar - 0.1f}, {-5.5f, 3.1f, kNear + 0.1f}, plaster);
    block({-5.6f, 0, kNear}, {kWall - 0.3f, 3.1f, kNear + 0.1f}, plaster);
    block({-5.6f, 0, kFar - 0.1f}, {kWall - 0.3f, 3.1f, kFar}, plaster);
    block({-5.6f, 3.0f, kFar}, {kWall - 0.3f, 3.1f, kNear}, plaster);
    block({-5.6f, 0, kFar}, {kWall - 0.3f, 0.1f, kNear}, wood);
    const auto quad = b.mesh(make_quad());
    const Affine down = rotation_x(kPi);
    b.instance(quad, b.material(make_emitter(vec3(1.0f, 0.70f, 0.40f) * 9.0f)),
               translation({-4.0f, 2.98f, -1.7f}) * down * scaling({1.6f, 1, 3.2f}));
    MaterialDesc brass = make_material({0.85f, 0.60f, 0.15f}, 0.25f, 1.0f);
    brass.multiscatter = 1.0f;
    const std::array<Handle<MaterialDesc>, 5> goods = {
        b.material(make_material({0.70f, 0.10f, 0.06f}, 0.3f)), b.material(brass),
        b.material(make_material({0.10f, 0.32f, 0.42f}, 0.35f)), b.material(make_material({0.80f, 0.74f, 0.60f}, 0.5f)),
        b.material(make_glass(1.5f, {0.4f, 2.5f, 4.0f}))};
    for (int shelf = 0; shelf < 3; ++shelf) {
        const float y = 0.75f + 0.62f * static_cast<float>(shelf);
        block({-5.5f, y - 0.04f, kFar + 0.1f}, {-5.05f, y, kNear - 0.1f}, wood);
        for (std::uint32_t i = 0; i < 17; ++i) {
            const auto s = static_cast<std::uint32_t>(shelf);
            const float z = kFar + 0.3f + 0.25f * static_cast<float>(i), size = 0.07f + 0.05f * random(i, s, 61);
            const auto material = goods[pcg3d(i, s, 62).x % 5];
            if (random(i, s, 63) < 0.4f)
                b.instance(sphere, material, translation({-5.25f, y + size + 0.002f, z}) * scaling(vec3(size)));
            else
                block({-5.25f - size, y + 0.002f, z - size}, {-5.25f + size, y + 3.2f * size, z + size}, material);
        }
    }
    // The window display.
    block({-3.75f, 0.1f, -3.6f}, {-3.0f, 0.8f, 0.2f}, wood);
    for (std::uint32_t i = 0; i < 6; ++i)
        b.instance(sphere, goods[i % 5], translation({-3.35f, 0.99f, -3.2f + 0.62f * static_cast<float>(i)}) * scaling(vec3(0.18f)));

    // Houses on the right and at the end of the street.
    block({3.3f, 0.9f, -18}, {3.6f, 9, 7}, brick, kBrickTile);
    block({3.26f, 0, -18}, {3.6f, 0.9f, 7}, tiles, 0.3f);
    Mesh front = box_mapped(make_quad());
    MaterialDesc windows = make_material(vec3(0.05f), 0.7f);
    windows.emission = vec3(1.6f);
    windows.emission_tex = b.texture(paint(384, 512, house_light));
    b.instance(b.mesh(std::move(front)), b.material(windows),
               translation({0.4f, 5.0f, -17.0f}) * rotation_x(kPi / 2) * scaling({6.4f, 1, 10}));

    // Street lamps.
    const auto bulb = b.material(make_emitter(vec3(1.0f, 0.60f, 0.27f) * 190.0f));
    const auto small_sphere = b.mesh(make_sphere(1));
    for (Vec3 at : {Vec3{2.55f, 0, -2.2f}, {-1.75f, 0, -7.6f}, {2.55f, 0, -12.5f}}) {
        const float side = at.x > 0 ? -1.0f : 1.0f, x = at.x + side * 0.55f;
        block(at + vec3(-0.09f, 0, -0.09f), at + vec3(0.09f, 0.5f, 0.09f), iron);
        block(at + vec3(-0.04f, 0.5f, -0.04f), at + vec3(0.04f, 3.75f, 0.04f), iron);
        block({std::min(at.x, x), 3.70f, at.z - 0.025f}, {std::max(at.x, x), 3.75f, at.z + 0.025f}, iron);
        block({x - 0.17f, 3.62f, at.z - 0.17f}, {x + 0.17f, 3.70f, at.z + 0.17f}, iron);
        b.instance(small_sphere, bulb, translation({x, 3.45f, at.z}) * scaling(vec3(0.16f)));
    }

    // A tree beside the first lamp.
    MaterialDesc leaves = make_material(vec3(1.0f), 0.35f);
    leaves.base_color_tex = b.texture(paint(64, 96, leaf));
    leaves.alpha_cutoff = 0.5f;
    leaves.thin = 1;
    leaves.subsurface = 0.45f;
    leaves.subsurface_color = {0.30f, 0.42f, 0.06f};
    leaves.clearcoat = 0.5f;  // wet
    leaves.clearcoat_roughness = 0.1f;
    const auto bark = b.material(make_material({0.07f, 0.05f, 0.035f}, 0.6f));
    b.instance(b.mesh(crown(3400)), b.material(leaves), translation({2.35f, 3.25f, -4.1f}) * scaling({1.05f, 1.2f, 1.05f}));
    block({2.29f, 0, -4.16f}, {2.41f, 3.0f, -4.04f}, bark);

    MaterialDesc water = make_material(vec3(0.9f), 0.3f);
    water.opacity = 0.5f;
    b.instance(b.mesh(rain(2600, {-2.4f, 0, -9}, {3.2f, 6, 3.4f})), b.material(water), identity());

    b.delta.set_environment_map(make_sky({.zenith = {0.012f, 0.017f, 0.030f},
                                          .horizon = {0.030f, 0.026f, 0.028f},
                                          .ground = vec3(0.0f),
                                          .sun_glow = vec3(0.0f),
                                          .overcast = 0.5f}));
    FogDesc fog{};
    fog.density = 0.04f;
    fog.height_falloff = 0.12f;
    fog.scatter_albedo = {0.94f, 0.95f, 0.97f};
    fog.inscatter_radiance = {0.010f, 0.013f, 0.021f};
    fog.anisotropy_g = 0.55f;
    b.delta.set_fog(fog);
    b.delta.set_camera({{0.55f, 1.35f, 5.0f}, {-0.05f, 1.72f, -3.0f}, {0, 1, 0}, 44.0f});
    return b.finish();
}

}  // namespace sora::scene
