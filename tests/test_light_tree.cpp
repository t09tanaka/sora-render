// The tree that chooses lamps: what its nodes say of the lamps below them, that every lamp has exactly the chance that the
// density names, whoever asks for it, and that images keep their mean and lose noise with it.
#include "test_util.hpp"

#include <array>
#include <cstring>
#include <memory>
#include <random>

#include "core/light_tree.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

struct Nodes {
    const std::vector<LightNode>* nodes;
    LightNode node(std::uint32_t i) const { return (*nodes)[i]; }
};

using Random = std::mt19937;
float uniform(Random& r, float low = 0.0f, float high = 1.0f) { return std::uniform_real_distribution<float>(low, high)(r); }
Vec3 direction(Random& r) {
    for (;;) {
        const Vec3 v = {uniform(r, -1, 1), uniform(r, -1, 1), uniform(r, -1, 1)};
        if (dot(v, v) > 0.01f && dot(v, v) < 1.0f) return normalize(v);
    }
}

LightBounds lamp(Vec3 at, float size, Vec3 axis, double power, float normal_angle = 0.0f, float edge_cos = 0.0f) {
    return {at - vec3(size), at + vec3(size), axis, normal_angle, edge_cos, power};
}

enum Layout { kScattered, kOnePlace, kInLine, kEverFarther, kSpots, kLayouts };
std::vector<LightBounds> lamps(Layout layout, std::uint32_t count, Random& r) {
    std::vector<LightBounds> list;
    double total = 0.0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        const double power = std::pow(10.0, uniform(r, -4, 2));
        total += power;
        switch (layout) {
            case kOnePlace: list.push_back(lamp({1, 2, 3}, 0.1f, {0, 1, 0}, power)); break;
            case kInLine: list.push_back(lamp({x * 0.1f, 0, 0}, 0.0f, {0, -1, 0}, power)); break;
            // Splits by place alone would peel off one lamp at a time.
            case kEverFarther: list.push_back(lamp({std::pow(1.8f, std::fmod(x, 60.0f)), 0, x}, 0.01f, direction(r), power)); break;
            case kSpots: list.push_back(lamp(direction(r) * uniform(r, 0, 9), 0.05f, direction(r), power, 0.1f, 0.9f)); break;
            default:
                list.push_back(lamp(direction(r) * uniform(r, 0, 9), uniform(r, 0, 0.3f), direction(r), power,
                                    i % 7 == 0 ? kPi : uniform(r, 0, 1)));
        }
    }
    for (LightBounds& l : list) l.power /= total;
    return list;
}

double angle(Vec3 a, Vec3 b) { return std::atan2(double(length(cross(a, b))), double(dot(a, b))); }

// Returns how many lamps are below a node, whose boxes, normals and power it has to hold.
std::uint32_t check_node(const LightTree& tree, const std::vector<LightBounds>& lights, std::uint32_t index, std::uint32_t depth,
                         std::uint32_t trail, std::vector<std::uint32_t>& found) {
    const LightNode& n = tree.nodes[index];
    if (depth > kLightTreeDepth) return 0;
    if (n.child & kLightLeaf) {
        const std::uint32_t light = n.child & ~kLightLeaf;
        CHECK(light < lights.size() && tree.trails[light] == trail);
        CHECK(n.power == static_cast<float>(lights[light].power));
        found.push_back(light);
        return 1;
    }
    const std::size_t first = found.size();
    CHECK(n.child + 1 < tree.nodes.size());
    const std::uint32_t below = check_node(tree, lights, n.child, depth + 1, trail, found) +
                                check_node(tree, lights, n.child + 1, depth + 1, trail | 1u << depth, found);
    double power = 0.0;
    bool holds = true;
    for (std::size_t k = first; k < found.size(); ++k) {
        const LightBounds& l = lights[found[k]];
        power += l.power;
        double far2 = 0.0;  // to the farthest corner of the box
        for (const auto& [low, high, at] : {std::array{l.low.x, l.high.x, n.middle.x}, std::array{l.low.y, l.high.y, n.middle.y},
                                            std::array{l.low.z, l.high.z, n.middle.z}}) {
            const double off = std::max(std::abs(double(low) - at), std::abs(double(high) - at));
            far2 += off * off;
        }
        holds = holds && std::sqrt(far2) <= n.radius * (1.0 + 1e-6) && n.cos_edge <= l.edge_cos;
        if (n.cos_normals > -1.0f) holds = holds && angle(n.axis, l.axis) + l.normal_angle <= std::acos(n.cos_normals) + 1e-6;
    }
    CHECK(holds);
    CHECK(std::abs(n.power - power) <= 1e-6 * power);
    return below;
}

std::vector<LightQuery> queries(Random& r) {
    std::vector<LightQuery> list;
    for (int i = 0; i < 6; ++i) {
        const Vec3 at = direction(r) * uniform(r, 0, 12);
        list.push_back(light_at_point(at));
        list.push_back(light_on_surface(at, direction(r)));
        const Vec3 normal = direction(r), view = direction(r);
        list.push_back(light_query(light_vertex(at, dot(normal, view) < 0.0f ? -normal : normal, view,
                                                make_material(vec3(0.5f), uniform(r), uniform(r)), false)));
        list.push_back(light_along_segment(at, direction(r), i == 0 ? 1e30f : uniform(r, 0, 20), uniform(r, -0.9f, 0.9f)));
    }
    list.push_back(light_at_point({1, 2, 3}));  // where all lamps of kOnePlace are
    list.push_back(light_along_segment({1, 2, 3}, {0, 1, 0}, 0.0f, 0.5f));
    list.push_back(light_along_segment({-1, 0, 0}, {1, 0, 0}, 1e30f, 0.99f));  // through all lamps of kInLine
    list.push_back(light_along_segment({1e6f, 1e6f, 1e6f}, {0, 1, 0}, 1e30f, 0.0f));
    return list;
}

void test_nodes_and_chances() {
    std::printf("nodes and chances\n");
    Random r(7);
    for (int layout = 0; layout < kLayouts; ++layout)
        for (const std::uint32_t count : {1u, 2u, 3u, 10u, 200u, 3000u}) {
            const auto lights = lamps(static_cast<Layout>(layout), count, r);
            const LightTree tree = build_light_tree(lights);
            CHECK(tree.nodes.size() == light_tree_nodes(count) && tree.trails.size() == count);
            std::vector<std::uint32_t> found;
            CHECK(check_node(tree, lights, 0, 0, 0, found) == count);
            std::sort(found.begin(), found.end());
            CHECK(std::adjacent_find(found.begin(), found.end()) == found.end());

            const Nodes nodes{&tree.nodes};
            double worst = 0.0, worst_share = 0.0;
            for (const LightQuery& q : queries(r)) {
                std::vector<double> pdf(count);
                double sum = 0.0;
                bool positive = true;
                for (std::uint32_t i = 0; i < count; ++i) {
                    pdf[i] = light_tree_pdf(nodes, q, tree.trails[i]);
                    positive = positive && pdf[i] >= 1.17549435e-38;  // not even a subnormal number
                    sum += pdf[i];
                }
                CHECK(positive);
                worst = std::max(worst, std::abs(sum - 1.0));
                // Evenly spaced numbers meet every lamp as often as its density says.
                constexpr std::uint32_t kDraws = 1u << 16;
                std::vector<std::uint32_t> drawn(count);
                bool same = true, inside = true;
                double u = 0.0;
                for (std::uint32_t k = 0; k < kDraws; ++k) {
                    const LightPick pick = sample_light_tree(nodes, q, (float(k) + 0.5f) / float(kDraws));
                    same = same && pick.pdf == light_tree_pdf(nodes, q, tree.trails[pick.light]);
                    inside = inside && pick.u >= 0.0f && pick.u < 1.0f;
                    u += pick.u / kDraws;
                    ++drawn[pick.light];
                }
                CHECK(same);
                CHECK(inside);
                if (count <= 10) CHECK(std::abs(u - 0.5) < 0.001);  // what is left of a number is as good as new
                for (std::uint32_t i = 0; i < count; ++i)
                    worst_share = std::max(worst_share, std::abs(double(drawn[i]) / kDraws - pdf[i]));
                for (const float edge : {0.0f, 0.99999994f}) CHECK(sample_light_tree(nodes, q, edge).pdf > 0.0f);
            }
            CHECK(worst < 1e-5);
            CHECK(worst_share < 3.0 / 65536);
        }
    CHECK(build_light_tree({}).nodes.empty());
}

// Where no lamp of either half can shine, their power decides; without any of that, chance.
void test_nothing_to_go_by() {
    std::printf("no importance at all\n");
    const auto away = [](double left, double right) {
        return build_light_tree({lamp({-1, 0, 0}, 0.01f, {0, 1, 0}, left, 0.0f, 0.9f), lamp({1, 0, 0}, 0.01f, {0, 1, 0}, right, 0.0f, 0.9f)});
    };
    const LightTree tree = away(0.3, 0.7), dark = away(0.0, 0.0);
    for (const LightQuery& q : {light_at_point({0, -9, 0}), light_on_surface({0, -9, 0}, {0, 1, 0}),
                                light_along_segment({0, -9, 0}, {1, 0, 0}, 1.0f, 0.5f)}) {
        CHECK(light_importance(tree.nodes[0], q) == 0.0f);
        CHECK(std::abs(light_tree_pdf(Nodes{&tree.nodes}, q, tree.trails[0]) - 0.3f) < 1e-6f);
        CHECK(std::abs(light_tree_pdf(Nodes{&tree.nodes}, q, tree.trails[1]) - 0.7f) < 1e-6f);
        CHECK(light_tree_pdf(Nodes{&dark.nodes}, q, dark.trails[0]) == 0.5f);
    }
    // Numbers that overflow are no reason to lose a lamp.
    for (const LightQuery& q : {light_at_point(vec3(1e25f)), light_along_segment(vec3(1e25f), {0, 1, 0}, 1e30f, 0.5f)})
        CHECK(std::abs(light_tree_pdf(Nodes{&tree.nodes}, q, tree.trails[0]) +
                       light_tree_pdf(Nodes{&tree.nodes}, q, tree.trails[1]) - 1.0f) < 1e-6f);
}

// What is left out below a node that is far away must not cost much. Samples of the light that arrives from balls of many
// triangles have about as little variance as with a tree whose every node is looked at on its own.
void test_far_away() {
    std::printf("lamps of many triangles\n");
    Random r(11);
    std::vector<LightBounds> lights;
    for (int ball = 0; ball < 6; ++ball) {
        const Vec3 middle = direction(r) * uniform(r, 4, 9);
        for (int i = 0; i < 300; ++i) {
            const Vec3 out = direction(r);
            lights.push_back(lamp(middle + out * 0.1f, 0.005f, out, uniform(r, 0.5f, 1.0f) / 1350.0));
        }
    }
    const LightTree tree = build_light_tree(lights);
    const Nodes nodes{&tree.nodes};
    std::vector<LightNode> leaves(lights.size());
    for (const LightNode& n : tree.nodes)
        if (n.child & kLightLeaf) leaves[n.child & ~kLightLeaf] = n;
    double found[3] = {}, wanted[3] = {};  // second moments, by the kind of the query
    for (int i = 0; i < 100; ++i) {
        const Vec3 at = direction(r) * uniform(r, 0, 2);
        const Vec3 normal = direction(r), view = direction(r);
        for (const LightQuery& q :
             {light_at_point(at), light_along_segment(at, direction(r), uniform(r, 1, 20), 0.5f),
              light_query(light_vertex(at, dot(normal, view) < 0.0f ? -normal : normal, view,
                                       make_material(vec3(0.5f), uniform(r, 0.2f, 1.0f), 0.0f), false))}) {
            double sum = 0.0, far = 0.0, near = 0.0;
            for (std::uint32_t l = 0; l < lights.size(); ++l) {
                double each = 1.0;
                std::uint32_t child = tree.nodes[0].child;
                for (std::uint32_t trail = tree.trails[l]; !(child & kLightLeaf); trail >>= 1) {
                    const LightNode first = tree.nodes[child], second = tree.nodes[child + 1];
                    const float share = first_light_share(first, second, light_importance(first, q), light_importance(second, q));
                    each *= static_cast<double>(trail & 1u ? 1.0f - share : share);
                    child = trail & 1u ? second.child : first.child;
                }
                const double light = static_cast<double>(light_importance(leaves[l], q));
                sum += light;
                far += light * light / static_cast<double>(light_tree_pdf(nodes, q, tree.trails[l]));
                near += light * light / each;
            }
            if (!(sum > 0.0)) continue;
            found[q.kind] += far / (sum * sum);
            wanted[q.kind] += near / (sum * sum);
        }
    }
    const char* const names[] = {"point", "surface", "segment"};
    for (int kind = 0; kind < 3; ++kind) {
        std::printf("  %-8s second moment %.3f, with every node looked at %.3f\n", names[kind], found[kind] / 100, wanted[kind] / 100);
        CHECK(found[kind] < 1.05 * wanted[kind]);
    }
}

// The importance has to know what makes a lamp bright from somewhere.
void test_importance() {
    std::printf("what counts\n");
    const auto first = [](const LightBounds& a, const LightBounds& b, const LightQuery& q) {
        const LightTree tree = build_light_tree({a, b});
        return light_tree_pdf(Nodes{&tree.nodes}, q, tree.trails[0]);
    };
    const Vec3 down = {0, -1, 0}, up = {0, 1, 0};
    const LightQuery point = light_at_point(vec3(0.0f)), segment = light_along_segment({-1, 0, 0}, {1, 0, 0}, 2.0f, 0.0f);
    for (const LightQuery& q : {point, segment, light_on_surface(vec3(0.0f), up)}) {
        CHECK(first(lamp({0, 1, 0}, 0.01f, down, 0.5), lamp({0, 3, 0}, 0.01f, down, 0.5), q) > 0.7f);  // near
        CHECK(first(lamp({0, 1, 0}, 0.01f, down, 0.8), lamp({0, 1, 0.1f}, 0.01f, down, 0.2), q) > 0.7f);  // strong
        CHECK(first(lamp({0, 1, 0}, 0.01f, down, 0.5), lamp({0, 1, 0.1f}, 0.01f, up, 0.5), q) > 0.9f);  // turned this way
        CHECK(first(lamp({0, 1, 0}, 0.01f, down, 0.5, 0, 0.9f), lamp({3, 1, 0}, 0.01f, down, 0.5, 0, 0.9f), q) > 0.9f);  // in a cone
    }
    CHECK(first(lamp({0, 1, 0}, 0.01f, down, 0.5), lamp({0, -1, 0}, 0.01f, up, 0.5), light_on_surface(vec3(0.0f), up)) > 0.9f);
    // A polished surface shows the lamp that it mirrors, though another one is much closer.
    const Vec3 view = normalize(vec3(-1, 0.5f, 0));
    const auto seen = [&](float roughness) {
        return light_query(light_vertex(vec3(0.0f), up, view, make_material(vec3(0.1f), roughness), false));
    };
    const LightBounds ahead = lamp({4, 2, 0}, 0.1f, {-1, 0, 0}, 0.5), close = lamp({0, 1, 0}, 0.1f, down, 0.5);
    CHECK(first(ahead, close, seen(0.1f)) > 0.8f);
    CHECK(first(ahead, close, seen(1.0f)) < 0.3f);
    CHECK(light_query(light_vertex(vec3(0.0f), up, view, make_material(vec3(0.1f)), true)).kind == kLightAtPoint);
    // Fog that scatters forward shows the lamp ahead, not the one behind.
    CHECK(first(lamp({5, 1, 0}, 0.01f, {-1, 0, 0}, 0.5), lamp({-5, 1, 0}, 0.01f, {1, 0, 0}, 0.5),
                light_along_segment({-1, 0, 0}, {1, 0, 0}, 2.0f, 0.7f)) > 0.8f);
}

struct Stage {
    SceneSession session;
    SceneDelta delta;

    Handle<MaterialDesc> add(Mesh m, const MaterialDesc& material, const MotionTransform& at) {
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, std::move(m));
        const auto handle = session.reserve_material();
        delta.set_material(handle, material);
        delta.set_instance(session.reserve_instance(), {mesh, handle, at, true});
        return handle;
    }
    Snapshot commit() { return session.commit(std::exchange(delta, {})); }
};

// Boxes and cones have to hold a lamp at every moment, also where it turns, tumbles and is turned inside out on the way.
void test_motion() {
    std::printf("lamps that move\n");
    Random r(3);
    for (int k = 0; k < 40; ++k) {
        Stage s;
        const Affine open = translation(direction(r) * 5.0f) * rotation_x(uniform(r, -3, 3)) * scaling({1, 1, k % 5 == 0 ? -0.5f : 0.5f});
        const Affine close = k % 4 == 0 ? open : translation(direction(r)) * rotation_x(uniform(r, -1, 1)) * open;
        s.add(make_sphere(1), make_emitter(vec3(1.0f)), {open, close});
        const Snapshot shot = s.commit();
        const DrawList list = build_draw_list(*shot.state);
        const auto bounds = light_bounds(*shot.state, list);
        CHECK(bounds.size() == list.lights.size());
        const Mesh& mesh = *shot.state->meshes[list.instances[0].mesh].value->data;
        bool holds = true, narrow = true;
        for (std::size_t i = 0; i < bounds.size(); ++i) {
            const LightBounds& b = bounds[i];
            if (k % 4 == 0) narrow = narrow && b.normal_angle < 1e-3f;
            for (int step = 0; step <= 16; ++step) {
                const Affine m = lerp(open, close, float(step) / 16.0f);
                Vec3 v[3];
                for (std::size_t c = 0; c < 3; ++c) v[c] = transform_point(m, mesh.positions[mesh.indices[i * 3 + c]]);
                const Vec3 normal = cross(v[1] - v[0], v[2] - v[0]);
                if (!(length(normal) > 0.0f)) continue;
                holds = holds && angle(b.axis, normal) <= b.normal_angle + 1e-3;
                for (const Vec3 corner : v) {
                    const Vec3 p = offset_origin(corner, normalize(normal));
                    constexpr float kSlack = 1e-5f;
                    holds = holds && p.x >= b.low.x - kSlack && p.y >= b.low.y - kSlack && p.z >= b.low.z - kSlack &&
                            p.x <= b.high.x + kSlack && p.y <= b.high.y + kSlack && p.z <= b.high.z + kSlack;
                }
            }
        }
        CHECK(holds);
        CHECK(narrow);
    }
}

enum Kind { kStreet, kMoving, kSpotlights, kWithSun, kOneLamp, kKinds };
const char* const kKindNames[] = {"street", "moving", "spots", "with the sun", "one lamp"};

// Lamps of several kinds in fog over a floor, near and far, some behind a wall.
Snapshot foggy(Kind kind) {
    Stage s;
    s.add(make_quad(), make_material(vec3(0.6f), 0.8f, 0.0f, 0.0f), still(scaling({12, 1, 12})));
    s.add(make_box(), make_material(vec3(0.5f), 0.8f, 0.0f, 0.0f), still(translation({0.8f, 1, 0}) * scaling({0.1f, 1, 1})));
    const auto put = [&](Mesh mesh, Vec3 emission, const Affine& at) {
        const Affine close = kind == kMoving ? translation({0.3f, 0.1f, 0.2f}) * at * rotation_x(0.8f) : at;
        return s.add(std::move(mesh), make_emitter(emission), {at, close});
    };
    if (kind == kOneLamp) {
        s.add({{{-1, 3, -1}, {1, 3, -1}, {0, 3, 1}}, {}, {0, 1, 2}, {}}, make_emitter(vec3(6.0f)), still(identity()));
    } else {
        const auto big = put(make_quad(), {3, 2.5f, 2}, translation({-1.5f, 3, -1}) * rotation_x(kPi));
        const auto bulbs = put(make_sphere(1), {60, 30, 15}, translation({1.6f, 1.2f, 0.4f}) * scaling(vec3(0.12f)));
        put(make_sphere(1), {20, 40, 80}, translation({-0.5f, 0.8f, -4}) * scaling(vec3(0.1f)));
        if (kind == kSpotlights) {
            SpotDesc narrow;
            narrow.beam_angle_deg = 30;
            narrow.falloff_angle_deg = 50;
            s.delta.set_spot(big, narrow);
            SpotDesc bars;
            bars.falloff_angle_deg = 120;
            bars.beam_angle_deg = 100;
            bars.gobo_period = 0.4f;
            s.delta.set_spot(bulbs, bars);
        }
    }
    FogDesc fog{};
    fog.density = 0.12f;
    fog.height_falloff = kind == kWithSun ? 0.4f : 0.0f;
    fog.scatter_albedo = {0.9f, 0.85f, 0.8f};
    fog.anisotropy_g = 0.5f;
    s.delta.set_fog(fog);
    if (kind == kWithSun) s.delta.set_sun({{0.3f, 1, 0.2f}, 0.53f, vec3(20000.0f), true});
    s.delta.set_camera({{0, 1.6f, 6}, {0, 1.2f, 0}, {0, 1, 0}, 50.0f});
    return s.commit();
}

enum Surfaces { kPlain, kMovingLamps, kSheets, kBehindPanes, kSpotlit, kUnderSky, kMirrored, kSurfaces };
const char* const kSurfaceNames[] = {"surfaces", "moving lamps", "leaves and frosted glass", "behind panes",
                                     "spots on surfaces", "sun and map", "mirrors"};

// Lamps of several sizes over surfaces that scatter in every way there is, without fog: light samples and scattered rays
// both find them, and each has to know what chance the other had.
Snapshot lit_surfaces(Surfaces kind) {
    Stage s;
    s.add(make_quad(), make_material(vec3(0.6f), 0.8f, 0.0f), still(scaling({8, 1, 8})));
    s.add(make_quad(), make_material({0.9f, 0.7f, 0.5f}, 0.25f, 1.0f), still(translation({0, 2, -3}) * rotation_x(0.5f * kPi) * scaling({5, 1, 2})));
    s.add(make_sphere(3), make_material({0.3f, 0.5f, 0.8f}, 0.35f, 0.0f), still(translation({1.2f, 0.7f, 0.5f}) * scaling(vec3(0.7f))));
    s.add(make_box(), make_material(vec3(0.5f), 0.9f, 0.0f), still(translation({-1.6f, 0.6f, 0.2f}) * scaling({0.1f, 0.6f, 1})));
    const auto put = [&](Mesh mesh, Vec3 emission, const Affine& at) {
        const Affine close = kind == kMovingLamps ? translation({0.3f, 0.1f, 0.2f}) * at * rotation_x(0.6f) : at;
        return s.add(std::move(mesh), make_emitter(emission), {at, close});
    };
    const auto big = put(make_quad(), {4, 3.5f, 3}, translation({-2.5f, 3, -1}) * rotation_x(kPi));
    put(make_sphere(1), {20, 10, 5}, translation({2.4f, 0.9f, 0.6f}) * scaling(vec3(kind == kMirrored ? 0.03f : 0.25f)));
    const auto bulbs = put(make_sphere(1), {6, 12, 24}, translation({-0.6f, 0.5f, 1.4f}) * scaling(vec3(0.2f)));
    if (kind == kSheets) {
        MaterialDesc leaf = make_material({0.4f, 0.7f, 0.2f}, 0.6f, 0.0f);
        leaf.thin = 1u;
        leaf.subsurface = 0.6f;
        leaf.subsurface_color = {0.5f, 0.9f, 0.3f};
        s.add(make_quad(), leaf, still(translation({-0.6f, 1.1f, 1.2f}) * rotation_x(0.3f) * scaling({0.6f, 1, 0.6f})));
        MaterialDesc frosted = make_material(vec3(0.95f), 0.5f, 0.0f);
        frosted.transmission = 1.0f;
        frosted.transmission_roughness = 0.5f;
        s.add(make_box(), frosted, still(translation({1.9f, 0.7f, 1.6f}) * scaling({0.5f, 0.6f, 0.05f})));
    }
    if (kind == kBehindPanes) {
        MaterialDesc pane = make_material(vec3(0.9f), 0.5f, 0.0f);
        pane.transmission = 0.9f;
        pane.thin = 1u;
        s.add(make_box(), pane, still(translation({-0.6f, 0.6f, 1.75f}) * scaling({0.7f, 0.6f, 0.02f})));
        s.add(make_box(), pane, still(translation({2.0f, 0.9f, 0.6f}) * scaling({0.02f, 0.8f, 0.8f})));
        // Right below the largest lamp, which from there is all that there is to see, unlike from the floor.
        s.add(make_box(), pane, still(translation({-2.5f, 2.9f, -1}) * scaling({1.5f, 0.02f, 1.5f})));
    }
    if (kind == kSpotlit) {
        SpotDesc narrow;
        narrow.beam_angle_deg = 40;
        narrow.falloff_angle_deg = 70;
        s.delta.set_spot(big, narrow);
        s.delta.set_spot(bulbs, narrow);
    }
    if (kind == kUnderSky) s.delta.set_sun({{0.3f, 1, 0.2f}, 4.0f, vec3(200.0f), true});
    s.delta.set_camera({{0, 1.8f, 6}, {0, 0.9f, 0}, {0, 1, 0}, 45.0f});
    return s.commit();
}

hal::RenderConfig settings(std::uint32_t spp, bool tree) {
    hal::RenderConfig c;
    c.width = 64;
    c.height = 48;
    c.spp = spp;
    c.max_bounces = 3;
    c.light_tree = tree;
    return c;
}

// Sum of the variance between images over all but the worst hundredth of the pixels. A point of the fog may lie as close
// to a lamp as it likes, whoever chose that, and one such sample outweighs everything else.
double noise(const test::Replicates& r) {
    std::vector<double> v;
    for (std::size_t i = 0; i < r.images[0].size(); ++i)
        v.push_back(test::estimate(r, [&](const test::Image& image) { return image[i]; }).variance_of_mean);
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (std::size_t i = 0; i < v.size() - v.size() / 100; ++i) sum += v[i];
    return sum;
}

void test_images(hal::RenderBackend& backend, int seeds, std::uint32_t spp) {
    for (int k = 0; k < kKinds; ++k) {
        const Kind kind = static_cast<Kind>(k);
        const Snapshot s = foggy(kind);
        backend.upload_snapshot(s);
        const std::string label = std::string(backend.name()) + ", " + kKindNames[k];
        if (kind == kOneLamp) {  // nothing to choose: the very same image
            const auto a = test::replicate_backend(backend, settings(spp, true), 1, 1), b = test::replicate_backend(backend, settings(spp, false), 1, 1);
            CHECK(a.images == b.images);
            continue;
        }
        const auto with = test::replicate_backend(backend, settings(spp, true), seeds, 1);
        const auto without = test::replicate_backend(backend, settings(spp, false), seeds, 1001);
        test::compare(label + ": tree against power", 64, 48, with, without);
        const double gain = noise(without) / noise(with);
        std::printf("  variance  %.2f times less\n", gain);
        if (kind != kWithSun) CHECK(gain > 1.05);  // the sun has shadow rays and noise of its own
    }
}

hal::RenderConfig surface_settings(Surfaces kind, std::uint32_t spp, bool tree) {
    hal::RenderConfig c = settings(spp, tree);
    c.manifold_nee = kind == kMirrored;
    c.verify = true;
    return c;
}

void test_surfaces(hal::RenderBackend& backend, int seeds, std::uint32_t spp) {
    for (int k = 0; k < kSurfaces; ++k) {
        const Surfaces kind = static_cast<Surfaces>(k);
        backend.upload_snapshot(lit_surfaces(kind));
        const auto with = test::replicate_backend(backend, surface_settings(kind, spp, true), seeds, 1);
        const auto without = test::replicate_backend(backend, surface_settings(kind, spp, false), seeds, 1001);
        test::compare(std::string(backend.name()) + ", " + kSurfaceNames[k] + ": tree against power", 64, 48, with, without);
        const double gain = noise(without) / noise(with);
        std::printf("  variance  %.2f times less\n", gain);
        CHECK(gain > 1.0);
        hal::RenderOutput out;
        backend.render(surface_settings(kind, spp, true), out);
        CHECK(out.stats.light_mismatch_count == 0);
    }
}

#if defined(SORA_HAS_METAL)
// The same lamps on both, path by path.
void test_parity(hal::RenderBackend& metal, hal::RenderBackend& cpu) {
    std::printf("GPU against CPU\n");
    for (int k = 0; k < kKinds; ++k) {
        const Snapshot s = foggy(static_cast<Kind>(k));
        hal::RenderOutput a, b, plain;
        for (auto [backend, out] : {std::pair{&metal, &a}, std::pair{&cpu, &b}}) {
            backend->upload_snapshot(s);
            backend->render(settings(16, true), *out);
        }
        metal.render(settings(16, false), plain);
        const auto apart = [&](const hal::RenderOutput& x) {
            double difference = 0, total = 0;
            for (std::size_t i = 0; i < b.linear.size(); ++i) {
                const Vec3 d = x.linear[i] - b.linear[i];
                difference += std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
                total += b.linear[i].x + b.linear[i].y + b.linear[i].z;
            }
            return difference / total;
        };
        std::printf("  %-13s relative L1 %.2e, without the tree %.2e\n", kKindNames[k], apart(a), apart(plain));
        CHECK(apart(a) < 0.004);
        if (k != kOneLamp) CHECK(apart(plain) > 0.01);  // so it is the tree that both use
    }
    for (int k = 0; k < kSurfaces; ++k) {
        const Surfaces kind = static_cast<Surfaces>(k);
        hal::RenderOutput a, b;
        for (auto [backend, out] : {std::pair{&metal, &a}, std::pair{&cpu, &b}}) {
            backend->upload_snapshot(lit_surfaces(kind));
            backend->render(surface_settings(kind, 16, true), *out);
            CHECK(out->stats.light_mismatch_count == 0);
        }
        double difference = 0, total = 0;
        for (std::size_t i = 0; i < b.linear.size(); ++i) {
            difference += std::abs(luminance(a.linear[i]) - luminance(b.linear[i]));
            total += luminance(b.linear[i]);
        }
        std::printf("  %-24s relative L1 %.2e\n", kSurfaceNames[k], difference / total);
        CHECK(difference < 2e-4 * total);  // a pane that forgot the surface before it would make 7e-4
    }
}
#endif

}  // namespace

int main() {
    test_nodes_and_chances();
    test_nothing_to_go_by();
    test_importance();
    test_far_away();
    test_motion();
    const auto cpu = hal::make_cpu_backend();
#if defined(SORA_HAS_METAL)
    const auto metal = hal::make_metal_backend();
    test_parity(*metal, *cpu);
    test_images(*metal, 32, 64);
    test_surfaces(*metal, 32, 64);
#endif
    test_images(*cpu, 12, 16);
    test_surfaces(*cpu, 12, 16);
    return test::finish();
}
