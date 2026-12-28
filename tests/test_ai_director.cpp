// What is said about a scene before it is rendered: defects of meshes, where the subject is, the six views and the
// sheet that they go on. No GPU.
#include <limits>

#include "core/review.hpp"
#include "core/scene_builder.hpp"
#include "io/contact_sheet.hpp"
#include "test_util.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

const Camera kCamera{{0, 0, 6}, {0, 0, 0}, {0, 1, 0}, 40.0f};

// One visible instance of `mesh`, with a state made by hand so that it may hold what no session accepts.
SceneState one(Mesh mesh, MaterialDesc material = make_material(vec3(0.5f)), Affine transform = identity()) {
    SceneState s;
    s.meshes.push_back({1, MeshState{std::make_shared<const Mesh>(std::move(mesh))}});
    s.materials.push_back({1, material});
    s.instances.push_back({1, Instance{{0, 1}, {0, 1}, still(transform)}});
    s.camera = kCamera;
    return s;
}

const LintIssue* find(const std::vector<LintIssue>& issues, const std::string& code) {
    for (const LintIssue& i : issues)
        if (i.code == code) return &i;
    return nullptr;
}

Mesh box() { return make_box(); }

void test_lint() {
    CHECK(lint(one(box())).empty());
    CHECK(lint(one(make_sphere(2))).empty());
    CHECK(lint(one(make_quad())).empty());  // a sheet is meant to be open
    CHECK(lint(one(box_mapped(box(), vec3(1.0f)))).empty());  // split corners are the same edges

    Mesh open = box();
    open.indices.resize(open.indices.size() - 6);
    CHECK(find(lint(one(open)), "open_edges") && find(lint(one(open)), "open_edges")->count == 4);

    Mesh turned = box();
    std::swap(turned.indices[1], turned.indices[2]);
    CHECK(find(lint(one(turned)), "flipped_winding"));

    Mesh inside = box();
    for (std::size_t i = 0; i < inside.indices.size(); i += 3) std::swap(inside.indices[i + 1], inside.indices[i + 2]);
    CHECK(find(lint(one(inside)), "inside_out"));

    Mesh spoiled = box();
    spoiled.indices.insert(spoiled.indices.end(), {0, 0, 1});
    const auto degenerate = lint(one(spoiled));
    CHECK(find(degenerate, "degenerate_triangles") && !find(degenerate, "degenerate_triangles")->fatal);
    CHECK(!find(degenerate, "nothing_but_degenerate_meshes"));
    const auto lost = lint(one({{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, {}, {0, 1, 2}}));
    CHECK(find(lost, "nothing_but_degenerate_meshes") && find(lost, "nothing_but_degenerate_meshes")->fatal);

    Mesh broken = box();
    broken.positions[0].x = std::numeric_limits<float>::quiet_NaN();
    CHECK(find(lint(one(broken)), "nonfinite_vertices") && find(lint(one(broken)), "nonfinite_vertices")->fatal);

    MaterialDesc textured = make_material(vec3(0.5f));
    textured.base_color_tex = 3;
    const auto missing = lint(one(box(), textured));
    CHECK(find(missing, "missing_texture") && find(missing, "missing_texture")->fatal);
    CHECK(find(missing, "missing_uvs"));

    CHECK(find(lint(one(box(), make_material(vec3(0.5f)), scaling(vec3(1e-5f)))), "extreme_scale"));
    CHECK(find(lint(one(box(), make_material(vec3(0.5f)), scaling(vec3(2e5f)))), "extreme_scale"));

    SceneState hidden = one(broken);
    hidden.instances[0].value->visible = false;
    CHECK(lint(hidden).empty());
}

Framing framing_of(const SceneState& state, FrameRules rules = {}) { return check_framing(state, 160, 90, rules); }

void test_framing() {
    SceneState s = one(box(), make_material(vec3(0.5f)), scaling(vec3(2.5f)));  // large enough to pass
    const Framing centred = framing_of(s);
    CHECK(centred.ok && !centred.behind && !centred.near_clipped);
    CHECK(std::abs(centred.bbox[0] + centred.bbox[2] - 1.0f) < 1e-3f);
    CHECK(std::abs(centred.bbox[1] + centred.bbox[3] - 1.0f) < 1e-3f);
    // The front face, half a unit nearer than the centre, is what reaches farthest.
    CHECK(std::abs((centred.bbox[3] - centred.bbox[1]) - 1.25f / (4.75f * std::tan(20.0f * kPi / 180.0f))) < 1e-3f);

    CHECK(!framing_of(s, {{0.4f, 0.05f, 0.6f, 0.95f}, 0.0f}).ok);
    CHECK(!framing_of(s, {{0.0f, 0.0f, 1.0f, 1.0f}, 0.9f}).ok);  // too small for what is asked

    s.camera.target = {2, 0, 0};  // turns to the right, so the box moves to the left
    const Framing aside = framing_of(s);
    CHECK(!aside.ok && aside.left && !aside.right);
    s.camera.target = {0, 2, 0};
    CHECK(framing_of(s).bottom);

    s.camera = kCamera;
    s.camera.target = {0, 0, 12};  // looks away
    CHECK(framing_of(s).behind && !framing_of(s).ok);
    s.camera = kCamera;
    s.camera.position = {0.2f, 0.7f, 0.3f};
    s.camera.target = {5, 0.7f, 0.3f};
    CHECK(framing_of(s).near_clipped && !framing_of(s).ok);
}

void test_subject() {
    Builder b;
    const auto ball = b.mesh(make_sphere(2));
    const auto quad = b.mesh(make_quad());
    const auto block = b.mesh(make_box());
    const auto grey = b.material(make_material(vec3(0.5f)));
    b.instance(ball, grey, scaling(vec3(1.5f)));                                                             // 0: the subject
    b.instance(quad, grey, translation({0, -1, 0}) * scaling({40, 1, 40}));                         // 1: floor
    b.instance(quad, b.material(make_emitter(vec3(5.0f))), translation({0, 8, 0}));                 // 2: lamp
    b.instance(block, grey, translation({0, -2, 0}) * scaling({40, 0.2f, 40}));                     // 3: slab below
    b.instance(block, grey, scaling(vec3(30.0f)));                                                  // 4: a room
    b.instance(quad, grey, translation({0, 0, -3}) * rotation_x(kPi / 2) * scaling({8, 1, 8}));     // 5: back wall
    b.instance(ball, grey, translation({0, 0, 20}));                                                // 6: behind
    b.delta.set_camera(kCamera);
    const Program program = b.finish();
    const SceneState& s = *program.session.current().state;
    CHECK(subject_instances(s, s.camera) == std::vector<std::uint32_t>{0});
    CHECK(framing_of(s).ok);

    const auto views = review_views(s, 16.0f / 9.0f);
    CHECK(std::string(views[0].label) == "FRONT" && std::string(views[5].label) == "CAMERA");
    CHECK(views[5].camera.position == kCamera.position && views[5].hidden.empty());
    for (int i = 0; i < 5; ++i) {
        SceneState seen = s;
        seen.camera = views[i].camera;
        for (std::size_t k = 1; k < seen.instances.size(); ++k) seen.instances[k].value->visible = false;
        validate(seen.camera);
        // Each view holds the whole ball, large. It stands in front of nothing else that counts.
        const Framing f = check_framing(seen, 160, 90, {{0.0f, 0.0f, 1.0f, 1.0f}, 0.12f});
        CHECK(!f.left && !f.right && !f.top && !f.bottom && f.fill >= 0.12f);
    }
    const auto hides = [&](int view, std::uint32_t slot) {
        return std::count(views[view].hidden.begin(), views[view].hidden.end(), slot) > 0;
    };
    CHECK(hides(2, 5) && !hides(0, 5));  // the back wall only from behind
    CHECK(!hides(3, 1));                 // the floor lies under the subject, seen from above
}

// A building beside the subject counts for the guess, and no longer once the subject is named.
void test_chosen_subject() {
    Builder b;
    const auto ball = b.mesh(make_sphere(2));
    const auto block = b.mesh(make_box());
    const auto quad = b.mesh(make_quad());
    const auto grey = b.material(make_material(vec3(0.5f)));
    b.instance(ball, grey, scaling(vec3(1.5f)));                                        // 0: the subject
    b.instance(block, grey, translation({8, 0, -2}) * scaling({4, 8, 4}));             // 1: a building
    b.instance(quad, b.material(make_emitter(vec3(5.0f))), translation({0, 8, 0}));    // 2: a lamp
    b.delta.set_camera(kCamera);
    const Program program = b.finish();
    SceneState s = *program.session.current().state;
    const std::vector<std::uint32_t> chosen{0}, lamp{2};
    CHECK(!framing_of(s).ok);
    CHECK(check_framing(s, 160, 90, {}, chosen).ok);
    CHECK(check_framing(s, 160, 90, {}, lamp).top);  // what is asked for counts, lamp or not
    const auto width = [](const View& v) { return length(v.camera.position - v.camera.target); };
    CHECK(width(review_views(s, 16.0f / 9.0f, chosen)[0]) < width(review_views(s, 16.0f / 9.0f)[0]));
    s.instances[0].value->visible = false;  // nothing is left to look at, and no guess takes its place
    CHECK(!check_framing(s, 160, 90, {}, chosen).ok);
}

void test_sheet() {
    io::Sheet sheet = io::make_sheet(64, 36, 3, 2);
    CHECK(sheet.width == 192 && sheet.height == 72);
    const std::vector<std::uint8_t> red = [] {
        std::vector<std::uint8_t> v(64 * 36 * 4, 0);
        for (std::size_t i = 0; i < v.size(); i += 4) v[i] = v[i + 3] = 255;
        return v;
    }();
    io::place(sheet, 64, 36, 2, 1, red, "TOP");
    const auto at = [&](std::uint32_t x, std::uint32_t y) { return &sheet.rgba8[(y * 192 + x) * 4]; };
    CHECK(at(191, 71)[0] == 255 && at(191, 71)[1] == 0);  // the image
    CHECK(at(0, 0)[1] == 255);                            // other cells are left alone
    bool black = false, white = false;
    for (std::uint32_t y = 36; y < 50; ++y)
        for (std::uint32_t x = 128; x < 160; ++x) {
            black |= at(x, y)[0] == 0;
            white |= at(x, y)[1] == 255;
        }
    CHECK(black && white);  // the label
    bool refused = false;
    try {
        io::place(sheet, 64, 36, 3, 0, red, "");
    } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
}

}  // namespace

int main() {
    test_lint();
    test_framing();
    test_subject();
    test_chosen_subject();
    test_sheet();
    return test::finish();
}
