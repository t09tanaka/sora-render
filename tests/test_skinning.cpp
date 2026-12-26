// Quaternions, keyframes, the hierarchy and linear blend skinning against hand-computed values.
#include <cmath>

#include "core/skinning.hpp"
#include "test_util.hpp"

using namespace sora;
namespace anim = sora::anim;

namespace {

bool near(float a, float b) { return std::abs(a - b) < 1e-5f; }
bool near(Vec3 a, Vec3 b) { return near(a.x, b.x) && near(a.y, b.y) && near(a.z, b.z); }

const float kHalf = std::sqrt(0.5f);
const anim::Quat kQuarterZ{0, 0, kHalf, kHalf};  // +x to +y

void rotations() {
    const anim::Quat mid = anim::slerp({}, kQuarterZ, 0.5f);
    CHECK(near(mid.z, std::sin(kPi / 8)) && near(mid.w, std::cos(kPi / 8)));
    // -q is the same rotation, so the way to it is the short one too.
    const anim::Quat other = anim::slerp({}, {0, 0, -kHalf, -kHalf}, 0.5f);
    CHECK(near(other.z, mid.z) && near(other.w, mid.w));
    const Affine m = anim::to_affine({{1, 2, 3}, kQuarterZ, {2, 1, 1}});
    CHECK(near(transform_point(m, vec3(1, 0, 0)), vec3(1, 4, 3)));
}

void keyframes() {
    anim::Skeleton s;
    s.joints.resize(2);
    s.joints[0].parent = 1;  // the parent comes after its child
    s.joints[1].rest.translation = vec3(10, 0, 0);
    s.channels.push_back(
        {0, anim::Path::Translation, anim::Interpolation::Linear, {1, 3}, {0, 0, 0, 4, 0, 0}});
    anim::validate(s);
    const auto x = [&](float t) { return anim::evaluate_pose(s, t)[0].t.x; };
    CHECK(near(x(0), 10) && near(x(1), 10) && near(x(2), 12) && near(x(3), 14) && near(x(9), 14));
    s.channels[0].interpolation = anim::Interpolation::Step;
    CHECK(near(x(2.9f), 10) && near(x(3), 14));
    // In-tangent, value, out-tangent for each key; flat tangents give the smoothstep curve.
    s.channels[0] = {0, anim::Path::Translation, anim::Interpolation::CubicSpline, {0, 1},
                     {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0}};
    anim::validate(s);
    CHECK(near(x(0.25f), 10 + 4 * 0.15625f) && near(x(0.5f), 12));

    anim::Skeleton cycle;
    cycle.joints.resize(2);
    cycle.joints[0].parent = 1;
    cycle.joints[1].parent = 0;
    CHECK(test::throws([&] { anim::validate(cycle); }));
    s.channels[0].values.pop_back();
    CHECK(test::throws([&] { anim::validate(s); }));
}

// Two bones: the second one, at x = 1, turns by 90 degrees within one second.
void skinning() {
    anim::Skeleton skeleton;
    skeleton.joints.resize(2);
    skeleton.joints[1].parent = 0;
    skeleton.joints[1].rest.translation = vec3(1, 0, 0);
    skeleton.joints[1].inverse_bind_matrix = scene::translation(vec3(-1, 0, 0));
    skeleton.channels.push_back({1, anim::Path::Rotation, anim::Interpolation::Linear, {0, 1},
                                 {0, 0, 0, 1, 0, 0, kHalf, kHalf}});
    anim::SkinMesh mesh;
    mesh.rest_positions = {vec3(0.5f, 0, 0), vec3(2, 0, 0), vec3(2, 0, 0), vec3(7, 0, 0)};
    mesh.rest_normals = {vec3(0, 1, 0), vec3(0, 1, 0), vec3(0, 1, 0), vec3(0, 1, 0)};
    mesh.joints = {{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 0}};
    mesh.weights = {{1, 0, 0, 0}, {1, 0, 0, 0}, {2, 2, 0, 0}, {0, 0, 0, 0}};
    const anim::Skin skin{{0, 1}, {}};
    anim::validate(skeleton);
    anim::validate(mesh, skin, skeleton);

    const auto rest = anim::evaluate_skin(mesh, skin, skeleton, 0.0f);
    for (std::size_t i = 0; i < mesh.rest_positions.size(); ++i)
        CHECK(near(rest.positions[i], mesh.rest_positions[i]) && near(rest.normals[i], mesh.rest_normals[i]));

    const auto bent = anim::evaluate_skin(mesh, skin, skeleton, 1.0f);
    CHECK(near(bent.positions[0], vec3(0.5f, 0, 0)) && near(bent.normals[0], vec3(0, 1, 0)));
    CHECK(near(bent.positions[1], vec3(1, 1, 0)) && near(bent.normals[1], vec3(-1, 0, 0)));
    // Half of each, after normalising weights that add up to four; the normal stays of length one.
    CHECK(near(bent.positions[2], vec3(1.5f, 0.5f, 0)));
    CHECK(near(bent.normals[2], vec3(-kHalf, kHalf, 0)));
    CHECK(near(bent.positions[3], vec3(7, 0, 0)));  // no weight: stays at rest

    mesh.joints[1][0] = 2;
    CHECK(test::throws([&] { anim::validate(mesh, skin, skeleton); }));
}

}  // namespace

int main() {
    rotations();
    keyframes();
    skinning();
    return test::finish();
}
