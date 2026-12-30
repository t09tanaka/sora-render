#include "core/scene.hpp"

#include "sora/shared/rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace sora::scene {

namespace {

template <class T>
T& require(std::vector<Slot<T>>& slots, std::uint32_t index, std::uint32_t generation, const char* what) {
    if (index >= slots.size() || slots[index].generation != generation || !slots[index].value)
        throw std::invalid_argument(std::string("stale or unknown handle: ") + what);
    return *slots[index].value;
}

// Slot for a reserved handle, growing the table on first use.
template <class T>
Slot<T>& slot_for(std::vector<Slot<T>>& slots, std::uint32_t index, std::uint32_t generation,
                  std::uint32_t reserved, const char* what) {
    if (index >= reserved) throw std::invalid_argument(std::string("handle was never reserved: ") + what);
    if (index >= slots.size()) slots.resize(index + 1);
    if (slots[index].generation != generation)
        throw std::invalid_argument(std::string("stale handle: ") + what);
    return slots[index];
}

// Then only points move, as with set_points().
bool same_topology(const Mesh& a, const Mesh& b) {
    return a.positions.size() == b.positions.size() && a.indices == b.indices &&
           std::equal(a.uvs.begin(), a.uvs.end(), b.uvs.begin(), b.uvs.end(), [](Vec2 u, Vec2 v) { return u.x == v.x && u.y == v.y; });
}

bool finite(Vec2 v) { return std::isfinite(v.x) && std::isfinite(v.y); }
bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

void validate(const MotionTransform& m) {
    for (const Affine& a : {m.open, m.close})
        if (!finite(a.c0) || !finite(a.c1) || !finite(a.c2) || !finite(a.t))
            throw std::invalid_argument("transform contains non-finite values");
}

bool in_unit_range(float x) { return x >= 0.0f && x <= 1.0f; }  // false for NaN
bool not_negative(Vec3 v) { return finite(v) && v.x >= 0.0f && v.y >= 0.0f && v.z >= 0.0f; }

// The older parameters may have any finite value, except for the index of refraction: the Fresnel terms divide by
// ior + 1.
void validate(const MaterialDesc& m) {
    if (!finite(m.base_color) || !finite(m.emission) || !std::isfinite(m.roughness) || !std::isfinite(m.metallic) ||
        !std::isfinite(m.specular))
        throw std::invalid_argument("material contains non-finite values");
    if (!(m.ior > 0.0f && std::isfinite(m.ior)))
        throw std::invalid_argument("the index of refraction must be positive and finite");
    if (!in_unit_range(m.transmission) || !in_unit_range(m.opacity) || !in_unit_range(m.alpha_cutoff))
        throw std::invalid_argument("transmission, opacity and alpha_cutoff must be in [0, 1]");
    if (!not_negative(m.absorption)) throw std::invalid_argument("absorption must be finite and not negative");
    for (float share : {m.clearcoat, m.clearcoat_roughness, m.subsurface, m.subsurface_color.x, m.subsurface_color.y,
                        m.subsurface_color.z, m.sheen, m.anisotropy, m.multiscatter, m.transmission_roughness})
        if (!in_unit_range(share))
            throw std::invalid_argument("clearcoat, subsurface, sheen, anisotropy, multiscatter, transmission_roughness "
                                        "and what belongs to them must be in [0, 1]");
    if (!(m.normal_strength >= 0.0f && std::isfinite(m.normal_strength)))
        throw std::invalid_argument("the strength of a normal map must be finite and not negative");
    if (m.thin > 1u) throw std::invalid_argument("thin must be 0 or 1");
}

void validate(const TextureDesc& t) {
    if (t.width == 0 || t.height == 0 || t.width > kMaxTextureSide || t.height > kMaxTextureSide)
        throw std::invalid_argument("texture width and height must be in [1, " + std::to_string(kMaxTextureSide) + "]");
    const std::size_t values = std::size_t{t.width} * t.height * 4;
    if (t.linear.size() + t.srgb8.size() + t.unorm8.size() != values ||
        std::max({t.linear.size(), t.srgb8.size(), t.unorm8.size()}) != values)
        throw std::invalid_argument("a texture needs four values per texel, in one of linear, srgb8 and unorm8");
    if (!std::all_of(t.linear.begin(), t.linear.end(), [](float v) { return std::isfinite(v) && v >= 0.0f; }))
        throw std::invalid_argument("texture values must be finite and not negative");
}

bool translucent(const TextureDesc& t) {
    for (std::size_t i = 3; i < t.linear.size(); i += 4)
        if (t.linear[i] < 1.0f) return true;
    for (const auto* bytes : {&t.srgb8, &t.unorm8})
        for (std::size_t i = 3; i < bytes->size(); i += 4)
            if ((*bytes)[i] < 255) return true;
    return false;
}

float mean_luminance(const TextureDesc& t) {
    double sum = 0.0;
    const std::vector<Texel> values = texels(t);
    for (const Texel& v : values) sum += static_cast<double>(luminance(v.color));
    return static_cast<float>(sum / static_cast<double>(values.size()));
}

void validate(const FogDesc& f) {
    if (!(f.density >= 0.0f && std::isfinite(f.density)) || !(f.height_falloff >= 0.0f && std::isfinite(f.height_falloff)) ||
        !std::isfinite(f.base_height))
        throw std::invalid_argument("fog density and height falloff must be finite and not negative");
    if (!not_negative(f.scatter_albedo) || max_component(f.scatter_albedo) > 1.0f || !not_negative(f.inscatter_radiance))
        throw std::invalid_argument("fog albedo must be in [0, 1] and its radiance not negative");
    if (!(f.anisotropy_g > -1.0f && f.anisotropy_g < 1.0f))
        throw std::invalid_argument("fog anisotropy must be between -1 and 1");
}

void validate(const SunDesc& s) {
    const float size = length(s.direction);
    if (!(size > 0.0f && std::isfinite(size))) throw std::invalid_argument("the sun needs a direction");
    if (!(s.angular_diameter_deg >= 0.01f && s.angular_diameter_deg <= 180.0f))
        throw std::invalid_argument("the angular diameter of the sun must be from 0.01 to 180 degrees");
    if (!not_negative(s.radiance)) throw std::invalid_argument("the radiance of the sun must be finite and not negative");
}

void validate(const SpotDesc& s) {
    if (!(s.beam_angle_deg >= 0.0f && s.beam_angle_deg <= s.falloff_angle_deg && s.falloff_angle_deg >= 0.1f &&
          s.falloff_angle_deg <= 180.0f))
        throw std::invalid_argument("a spot needs 0 <= beam angle <= falloff angle and a falloff angle from 0.1 to 180");
    if (s.curve.size() == 1 || s.curve.size() > kMaxSpotCurve)
        throw std::invalid_argument("the curve of a spot must have 2 to " + std::to_string(kMaxSpotCurve) + " values");
    if (!std::all_of(s.curve.begin(), s.curve.end(), in_unit_range))
        throw std::invalid_argument("the curve of a spot must stay in [0, 1]");
    if (!(s.gobo_period == 0.0f || (s.gobo_period >= 1e-3f && s.gobo_period <= 1e3f)))
        throw std::invalid_argument("the period of a spot's bars must be 0 or from 0.001 to 1000");
    if (!(s.gobo_open > 0.0f && s.gobo_open < 1.0f) || !in_unit_range(s.gobo_softness) || !std::isfinite(s.gobo_angle_deg))
        throw std::invalid_argument("a spot's bars need an open share between 0 and 1, a softness in [0, 1] and an angle");
}

template <class... F>
struct Overloaded : F... {
    using F::operator()...;
};

}  // namespace

void validate(const Mesh& mesh) {
    if (mesh.positions.empty() || mesh.indices.empty() || mesh.indices.size() % 3 != 0)
        throw std::invalid_argument("mesh needs positions and a multiple of three indices");
    if (!mesh.normals.empty() && mesh.normals.size() != mesh.positions.size())
        throw std::invalid_argument("mesh normals must be empty or match positions");
    if (!mesh.uvs.empty() && mesh.uvs.size() != mesh.positions.size())
        throw std::invalid_argument("mesh uvs must be empty or match positions");
    const auto all_finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](auto v) { return finite(v); });
    };
    if (!all_finite(mesh.positions) || !all_finite(mesh.normals) || !all_finite(mesh.uvs))
        throw std::invalid_argument("mesh contains non-finite values");
    for (auto i : mesh.indices)
        if (i >= mesh.positions.size()) throw std::invalid_argument("mesh index out of range");
}

MaterialDesc make_material(Vec3 base_color, float roughness, float metallic, float specular, float ior) {
    MaterialDesc m{};
    m.base_color = base_color;
    m.roughness = roughness;
    m.metallic = metallic;
    m.specular = specular;
    m.ior = ior;
    return m;
}

MaterialDesc make_emitter(Vec3 radiance) {
    MaterialDesc m = make_material(vec3(0.0f), 1.0f, 0.0f, 0.0f);
    m.emission = radiance;
    return m;
}

MaterialDesc make_glass(float ior, Vec3 absorption) {
    MaterialDesc m = make_material(vec3(1.0f), 0.0f, 0.0f, 1.0f, ior);
    m.transmission = 1.0f;
    m.absorption = absorption;
    return m;
}

Affine identity() { return {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}; }
Affine translation(Vec3 t) {
    Affine m = identity();
    m.t = t;
    return m;
}
Affine scaling(Vec3 s) { return {{s.x, 0, 0}, {0, s.y, 0}, {0, 0, s.z}, {0, 0, 0}}; }
Affine rotation_x(float a) {
    const float c = std::cos(a), s = std::sin(a);
    return {{1, 0, 0}, {0, c, s}, {0, -s, c}, {0, 0, 0}};
}
Affine rotation_y(float a) {
    const float c = std::cos(a), s = std::sin(a);
    return {{c, 0, -s}, {0, 1, 0}, {s, 0, c}, {0, 0, 0}};
}
Affine rotation_z(float a) {
    const float c = std::cos(a), s = std::sin(a);
    return {{c, s, 0}, {-s, c, 0}, {0, 0, 1}, {0, 0, 0}};
}
Affine operator*(const Affine& a, const Affine& b) {
    return {transform_vector(a, b.c0), transform_vector(a, b.c1), transform_vector(a, b.c2),
            transform_point(a, b.t)};
}
MotionTransform still(const Affine& m) { return {m, m}; }

bool is_drawn(const Instance& in) {
    const auto has_inverse = [](const Affine& m) { return std::isfinite(1.0f / dot(m.c0, cross(m.c1, m.c2))); };
    return in.visible && has_inverse(in.transform.open) && has_inverse(in.transform.close);
}

// The negated comparisons also reject cameras that are not finite.
void validate(const Camera& c) {
    for (const CameraPose& p : {pose_of(c), c.end.value_or(pose_of(c))}) {
        const Vec3 forward = p.target - p.position;
        const float scale = length(forward) * length(p.up);
        if (!(scale > 0.0f) || !(length(cross(forward, p.up)) > 1e-6f * scale))
            throw std::invalid_argument("degenerate camera: position equals target, or up is parallel to the view");
    }
    if (!(c.shutter_open >= 0.0f && c.shutter_open <= c.shutter_close && c.shutter_close <= 1.0f))
        throw std::invalid_argument("the camera's shutter needs 0 <= shutter_open <= shutter_close <= 1");
    if (!(c.vfov_deg > 0.0f && c.vfov_deg < 180.0f))
        throw std::invalid_argument("the camera's vfov_deg must be between 0 and 180");
    const auto length_or_zero = [](float v) { return v >= 0.0f && std::isfinite(v); };
    if (!length_or_zero(c.aperture_radius) || !length_or_zero(c.f_stop) || !length_or_zero(c.focus_distance))
        throw std::invalid_argument("the camera's aperture, f_stop and focus_distance must be finite and not negative");
    if (c.aperture_blades != 0 && (c.aperture_blades < 5 || c.aperture_blades > 9))
        throw std::invalid_argument("the camera's aperture_blades must be 0 or from 5 to 9");
    if (!(c.sensor_height_mm >= 1e-3f && c.sensor_height_mm <= 1000.0f))
        throw std::invalid_argument("the camera's sensor height must be from 0.001 to 1000 mm");
    if (!(c.focal_length_mm == 0.0f || (c.focal_length_mm >= 1e-3f && c.focal_length_mm <= 10000.0f)))
        throw std::invalid_argument("the camera's focal length must be 0 or from 0.001 to 10000 mm");
    // Squares of this tangent have to be numbers above zero in single precision.
    if (!(half_height_tan(c) >= 1e-9f)) throw std::invalid_argument("the camera's field of view is too narrow");
    const auto within = [](float v, float lo, float hi) { return v >= lo && v <= hi; };
    if (!within(c.anamorphic_squeeze, 1.0f, 4.0f))
        throw std::invalid_argument("the camera's anamorphic squeeze must be from 1 to 4");
    if (!within(c.catseye, 0.0f, 1.0f)) throw std::invalid_argument("the camera's catseye must be from 0 to 1");
    if (!within(c.distortion_k1, -0.3f, 0.3f) || !within(c.distortion_k2, -0.1f, 0.1f) ||
        !within(c.distortion_k1 + c.distortion_k2, -0.2f, 0.4f))
        throw std::invalid_argument(
            "the camera's distortion needs k1 from -0.3 to 0.3, k2 from -0.1 to 0.1 and k1 + k2 from -0.2 to 0.4");
    // Every point of the picture, out to radius 1, needs a ray: the distorted radius has to reach 1 while it still
    // grows fast enough for Newton's method.
    for (float r = 0.0f;; r += 1.0f / 256.0f) {
        const float r2 = r * r;
        if (r * (1.0f + c.distortion_k1 * r2 + c.distortion_k2 * r2 * r2) >= 1.0f) break;
        if (!(1.0f + 3.0f * c.distortion_k1 * r2 + 5.0f * c.distortion_k2 * r2 * r2 >= 0.2f))
            throw std::invalid_argument("the camera's barrel distortion folds over before the corners of the picture");
    }
    if (!within(c.breathing, 0.0f, 1.0f)) throw std::invalid_argument("the camera's breathing must be from 0 to 1");
}

CameraPose pose_of(const Camera& c) { return {c.position, c.target, c.up}; }

namespace {

// How a camera moves in the time of a whole frame.
CameraMotion frame_motion(const Camera& c) {
    CameraMotion m{};
    if (!c.end || *c.end == pose_of(c)) return m;
    m.travel = c.end->position - c.position;
    const float distance = length(c.target - c.position), end_distance = length(c.end->target - c.end->position);
    m.focus = end_distance - distance;

    const auto axes = [](const CameraPose& p) {
        const Vec3 forward = normalize(p.target - p.position), right = normalize(cross(forward, p.up));
        return std::array<Vec3, 3>{right, cross(right, forward), forward};
    };
    // The rotation that turns the axes of one pose into those of the other, r[row][column], as a unit quaternion.
    const auto a = axes(pose_of(c)), b = axes(*c.end);
    double r[3][3] = {};
    for (std::size_t k = 0; k < 3; ++k) {
        const double from[3] = {a[k].x, a[k].y, a[k].z}, to[3] = {b[k].x, b[k].y, b[k].z};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) r[i][j] += to[i] * from[j];
    }
    double q[4];  // x, y, z, w
    const double trace = r[0][0] + r[1][1] + r[2][2];
    if (trace > 0.0) {
        q[0] = r[2][1] - r[1][2];
        q[1] = r[0][2] - r[2][0];
        q[2] = r[1][0] - r[0][1];
        q[3] = 1.0 + trace;
    } else {  // more than 120 degrees: start from the largest component of the axis
        const std::size_t i = r[0][0] >= r[1][1] && r[0][0] >= r[2][2] ? 0 : r[1][1] >= r[2][2] ? 1 : 2;
        const std::size_t j = (i + 1) % 3, k = (i + 2) % 3;
        q[i] = 1.0 + r[i][i] - r[j][j] - r[k][k];
        q[j] = r[i][j] + r[j][i];
        q[k] = r[i][k] + r[k][i];
        q[3] = r[k][j] - r[j][k];
    }
    const double sign = q[3] < 0.0 ? -1.0 : 1.0;  // the shorter way round
    const double sine = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    const double angle = 2.0 * std::atan2(sine, sign * q[3]);
    if (!(angle > 1e-6)) return m;  // the rounding of two equal directions
    const double scale = sign / sine;
    m.axis = {static_cast<float>(q[0] * scale), static_cast<float>(q[1] * scale), static_cast<float>(q[2] * scale)};
    m.angle = static_cast<float>(angle);
    return m;
}

}  // namespace

Camera camera_at(const Camera& camera, float time) {
    Camera c = camera;
    c.end.reset();
    if (!(time > 0.0f) || !camera.end || *camera.end == pose_of(camera)) return c;
    const CameraMotion m = frame_motion(camera);
    const Vec3 view = camera.target - camera.position;
    const float distance = length(view);
    c.position = camera.position + m.travel * time;
    c.target = c.position + rotate(view * ((distance + m.focus * time) / distance), m.axis, m.angle * time);
    c.up = rotate(camera.up, m.axis, m.angle * time);
    return c;
}

Camera shutter_part(const Camera& camera, float from, float to) {
    Camera c = camera;
    c.shutter_open = f_lerp(camera.shutter_open, camera.shutter_close, from);
    c.shutter_close = f_lerp(camera.shutter_open, camera.shutter_close, to);
    return c;
}

std::vector<float> fewer_cuts(std::vector<float> cuts, std::size_t parts) {
    while (cuts.size() > parts + 1 && cuts.size() > 2) {
        std::size_t least = 1;
        for (std::size_t i = 2; i + 1 < cuts.size(); ++i)
            if (cuts[i + 1] - cuts[i - 1] < cuts[least + 1] - cuts[least - 1]) least = i;
        cuts.erase(cuts.begin() + static_cast<std::ptrdiff_t>(least));
    }
    return cuts;
}

CameraMotion camera_motion(const Camera& c) {
    const float time = c.shutter_close - c.shutter_open;
    if (!(time > 0.0f)) return {};
    CameraMotion m = frame_motion(c);
    m.angle *= time;
    m.travel = m.travel * time;
    m.focus = c.focus_distance > 0.0f ? 0.0f : m.focus * time;
    return m;
}

LensOptics camera_optics(const Camera& c) {
    return {c.anamorphic_squeeze - 1.0f, c.catseye, c.distortion_k1, c.distortion_k2};
}

float framing_tan(const Camera& c) {
    const float tan_half = half_height_tan(c);
    if (c.breathing == 0.0f) return tan_half;
    const float focal = c.sensor_height_mm / 2000.0f / tan_half;  // in metres
    const float focus = c.focus_distance > 0.0f ? c.focus_distance : length(c.target - c.position);
    return tan_half / (1.0f + c.breathing * focal / std::max(focus - focal, focal));
}

Camera handheld_camera(const Camera& camera, float strength, std::uint32_t frame, float later) {
    if (strength == 0.0f) return camera;
    // Smooth value noise, five octaves from 0.7 Hz, each half as strong as the one below.
    const auto noise = [frame, later](std::uint32_t channel) {
        float sum = 0.0f, amplitude = 1.0f, frequency = 0.7f / 24.0f;
        for (std::uint32_t octave = 0; octave < 5; ++octave, amplitude *= 0.5f, frequency *= 2.0f) {
            float x = static_cast<float>(frame) * frequency + 0.37f * static_cast<float>(octave + 1);
            if (later != 0.0f) x += later * frequency;
            const auto i = static_cast<std::uint32_t>(x);
            const float t = x - static_cast<float>(i);
            const float a = unit_float(pcg3d(i, channel, octave).x), b = unit_float(pcg3d(i + 1u, channel, octave).x);
            sum += amplitude * (2.0f * f_lerp(a, b, t * t * (3.0f - 2.0f * t)) - 1.0f);
        }
        return sum / 1.9375f;
    };
    const auto turn = [](Vec3 v, Vec3 axis, float angle) {
        return v * std::cos(angle) + cross(axis, v) * std::sin(angle) + axis * (dot(axis, v) * (1.0f - std::cos(angle)));
    };
    const float step = strength * kPi / 360.0f;  // half a degree
    Vec3 forward = camera.target - camera.position;
    const Vec3 right = normalize(cross(forward, camera.up));
    Vec3 up = normalize(cross(right, forward));
    const float pan = step * noise(0), tilt = step * noise(1), roll = 0.5f * step * noise(2);
    forward = turn(turn(forward, right, tilt), up, pan);
    up = turn(turn(up, right, tilt), up, pan);
    up = turn(up, normalize(forward), roll);
    Camera shaken = camera;
    shaken.target = camera.position + forward;
    shaken.up = up;
    return shaken;
}

float half_height_tan(const Camera& c) {
    if (c.focal_length_mm > 0.0f) return 0.5f * c.sensor_height_mm / c.focal_length_mm;
    return std::tan(c.vfov_deg * kPi / 360.0f);
}

Lens camera_lens(const Camera& c) {
    float radius = c.aperture_radius;
    if (c.f_stop > 0.0f) {
        // In metres. Without a focal length it follows from the field of view and the height of the sensor;
        // 24 mm / 2000 is, to the bit, the 0.012 of full frame.
        const float focal = c.focal_length_mm > 0.0f ? c.focal_length_mm / 1000.0f
                                                     : c.sensor_height_mm / 2000.0f / half_height_tan(c);
        radius = focal / (2.0f * c.f_stop);
    }
    const float focus = c.focus_distance > 0.0f ? c.focus_distance : length(c.target - c.position);
    return {radius, focus, c.aperture_blades, 0u};
}

CameraBasis camera_basis(const Camera& camera, std::uint32_t width, std::uint32_t height) {
    validate(camera);
    const Vec3 forward = normalize(camera.target - camera.position);
    const Vec3 right = normalize(cross(forward, camera.up));
    const Vec3 up = cross(right, forward);
    const float tan_half = framing_tan(camera);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    return {camera.position, forward, right * (tan_half * aspect), up * tan_half};
}

SceneDelta& SceneDelta::set_mesh(Handle<Mesh> h, Mesh mesh) {
    ops_.push_back(SetMesh{h, std::make_shared<const Mesh>(std::move(mesh))});
    return *this;
}
SceneDelta& SceneDelta::set_material(Handle<MaterialDesc> h, MaterialDesc material) {
    ops_.push_back(SetMaterial{h, material});
    return *this;
}
SceneDelta& SceneDelta::set_instance(Handle<Instance> h, Instance instance) {
    ops_.push_back(SetInstance{h, instance});
    return *this;
}
SceneDelta& SceneDelta::set_points(Handle<Mesh> h, std::vector<Vec3> positions, std::vector<Vec3> normals) {
    ops_.push_back(SetPoints{h, std::move(positions), std::move(normals)});
    return *this;
}
SceneDelta& SceneDelta::set_transform(Handle<Instance> h, MotionTransform transform) {
    ops_.push_back(SetTransform{h, transform});
    return *this;
}
SceneDelta& SceneDelta::set_visible(Handle<Instance> h, bool visible) {
    ops_.push_back(SetVisible{h, visible});
    return *this;
}
SceneDelta& SceneDelta::remove_instance(Handle<Instance> h) {
    ops_.push_back(RemoveInstance{h});
    return *this;
}
SceneDelta& SceneDelta::remove_mesh(Handle<Mesh> h) {
    ops_.push_back(RemoveMesh{h});
    return *this;
}
SceneDelta& SceneDelta::set_camera(Camera camera) {
    ops_.push_back(SetCamera{camera});
    return *this;
}
SceneDelta& SceneDelta::set_environment(Vec3 radiance) {
    ops_.push_back(SetEnvironment{radiance});
    return *this;
}

SceneDelta& SceneDelta::set_texture(Handle<TextureDesc> h, TextureDesc texture) {
    ops_.push_back(SetTexture{h, std::make_shared<const TextureDesc>(std::move(texture))});
    return *this;
}
SceneDelta& SceneDelta::set_environment_map(TextureDesc map) {
    ops_.push_back(SetEnvironmentMap{std::make_shared<const TextureDesc>(std::move(map))});
    return *this;
}
SceneDelta& SceneDelta::share_texture(Handle<TextureDesc> h, std::shared_ptr<const TextureDesc> texture) {
    ops_.push_back(SetTexture{h, std::move(texture)});
    return *this;
}
SceneDelta& SceneDelta::share_environment_map(std::shared_ptr<const TextureDesc> map) {
    ops_.push_back(SetEnvironmentMap{std::move(map)});
    return *this;
}
SceneDelta& SceneDelta::remove_environment_map() {
    ops_.push_back(SetEnvironmentMap{});
    return *this;
}
SceneDelta& SceneDelta::set_fog(FogDesc fog) {
    ops_.push_back(SetFog{fog});
    return *this;
}
SceneDelta& SceneDelta::set_sun(SunDesc sun) {
    ops_.push_back(SetSun{sun});
    return *this;
}
SceneDelta& SceneDelta::set_spot(Handle<MaterialDesc> h, SpotDesc spot) {
    ops_.push_back(SetSpot{h, std::move(spot)});
    return *this;
}

SceneDelta& SceneDelta::edit_material(Handle<MaterialDesc> h, MaterialEdit edit) {
    ops_.push_back(EditMaterial{h, edit});
    return *this;
}
SceneDelta& SceneDelta::expect_changes(Handle<MaterialDesc> h, MaterialChanges changes) {
    ops_.push_back(ExpectChanges{h, changes});
    return *this;
}
SceneDelta& SceneDelta::set_camera_visible(Handle<MaterialDesc> h, bool visible) {
    ops_.push_back(SetCameraVisible{h, visible});
    return *this;
}

std::atomic<std::uint64_t> SceneSession::next_version_{1};

SceneSession::SceneSession() { current_.state = std::make_shared<const SceneState>(); }

Handle<Mesh> SceneSession::reserve_mesh() { return {reserved_meshes_++, 1}; }
Handle<MaterialDesc> SceneSession::reserve_material() { return {reserved_materials_++, 1}; }
Handle<Instance> SceneSession::reserve_instance() { return {reserved_instances_++, 1}; }
Handle<TextureDesc> SceneSession::reserve_texture() { return {reserved_textures_++, 1}; }

Snapshot SceneSession::commit(const SceneDelta& delta) {
    // Work on a copy (mesh data is shared, not copied) and publish it only if every edit is valid.
    auto next = std::make_shared<SceneState>(*current_.state);
    DirtyBits dirty = DirtyBits::None;

    for (const auto& op : delta.ops_) {
        std::visit(
            Overloaded{
                [&](const SceneDelta::SetMesh& e) {
                    validate(*e.value);
                    const std::uint64_t version = next_version_++;
                    auto& slot = slot_for(next->meshes, e.h.index, e.h.generation, reserved_meshes_, "mesh");
                    const bool same = slot.value && same_topology(*slot.value->data, *e.value);
                    slot.value = MeshState{e.value, same ? slot.value->topology_version : version, version};
                    dirty |= same ? DirtyBits::Points : DirtyBits::Topology | DirtyBits::Points;
                },
                [&](const SceneDelta::SetMaterial& e) {
                    validate(e.value);
                    slot_for(next->materials, e.h.index, e.h.generation, reserved_materials_, "material").value =
                        e.value;
                    dirty |= DirtyBits::Material;
                },
                [&](const SceneDelta::SetInstance& e) {
                    validate(e.value.transform);
                    slot_for(next->instances, e.h.index, e.h.generation, reserved_instances_, "instance").value =
                        e.value;
                    dirty |= DirtyBits::Transform | DirtyBits::Material | DirtyBits::Visibility;
                },
                [&](const SceneDelta::SetPoints& e) {
                    MeshState& m = require(next->meshes, e.h.index, e.h.generation, "mesh");
                    auto mesh = std::make_shared<Mesh>(*m.data);
                    if (e.positions.size() != mesh->positions.size())
                        throw std::invalid_argument("set_points must keep the vertex count");
                    mesh->positions = e.positions;
                    mesh->normals = e.normals;
                    validate(*mesh);
                    m.data = std::move(mesh);
                    m.points_version = next_version_++;
                    dirty |= DirtyBits::Points;
                },
                [&](const SceneDelta::SetTransform& e) {
                    validate(e.value);
                    require(next->instances, e.h.index, e.h.generation, "instance").transform = e.value;
                    dirty |= DirtyBits::Transform;
                },
                [&](const SceneDelta::SetVisible& e) {
                    require(next->instances, e.h.index, e.h.generation, "instance").visible = e.value;
                    dirty |= DirtyBits::Visibility;
                },
                [&](const SceneDelta::RemoveInstance& e) {
                    require(next->instances, e.h.index, e.h.generation, "instance");
                    next->instances[e.h.index].value.reset();
                    ++next->instances[e.h.index].generation;
                    dirty |= DirtyBits::Visibility;
                },
                [&](const SceneDelta::RemoveMesh& e) {
                    require(next->meshes, e.h.index, e.h.generation, "mesh");
                    next->meshes[e.h.index].value.reset();
                    ++next->meshes[e.h.index].generation;
                    dirty |= DirtyBits::Topology;
                },
                [&](const SceneDelta::SetCamera& e) { next->camera = e.value; },
                [&](const SceneDelta::SetEnvironment& e) {
                    if (!finite(e.value)) throw std::invalid_argument("environment must be finite");
                    next->environment = e.value;
                },
                [&](const SceneDelta::SetTexture& e) {
                    validate(*e.value);
                    slot_for(next->textures, e.h.index, e.h.generation, reserved_textures_, "texture").value =
                        TextureState{e.value, translucent(*e.value), mean_luminance(*e.value)};
                    dirty |= DirtyBits::Texture;
                },
                [&](const SceneDelta::SetEnvironmentMap& e) {
                    if (e.value) validate(*e.value);
                    next->environment_map = e.value;
                    dirty |= DirtyBits::Texture;
                },
                [&](const SceneDelta::SetFog& e) {
                    validate(e.value);
                    next->fog = e.value;
                },
                [&](const SceneDelta::SetSun& e) {
                    validate(e.value);
                    next->sun = e.value;
                    dirty |= DirtyBits::Texture;
                },
                [&](const SceneDelta::SetSpot& e) {
                    validate(e.value);
                    require(next->materials, e.h.index, e.h.generation, "material");
                    if (e.value == SpotDesc{}) next->spots.erase(e.h.index);
                    else next->spots[e.h.index] = e.value;
                    dirty |= DirtyBits::Material;
                },
                [&](const SceneDelta::SetCameraVisible& e) {
                    require(next->materials, e.h.index, e.h.generation, "material");
                    if (e.value) next->hidden_from_camera.erase(e.h.index);
                    else next->hidden_from_camera.insert(e.h.index);
                    dirty |= DirtyBits::Material;
                },
                [&](const SceneDelta::EditMaterial& e) {
                    require(next->materials, e.h.index, e.h.generation, "material");
                    MaterialDesc& m = *next->materials[e.h.index].value;
                    m.base_color = e.value.base_color.value_or(m.base_color);
                    m.emission = e.value.emission.value_or(m.emission);
                    m.opacity = e.value.opacity.value_or(m.opacity);
                    validate(m);
                    dirty |= DirtyBits::Material;
                },
                [&](const SceneDelta::ExpectChanges& e) {
                    require(next->materials, e.h.index, e.h.generation, "material");
                    if (e.value == MaterialChanges{}) next->changing.erase(e.h.index);
                    else next->changing[e.h.index] = e.value;
                    dirty |= DirtyBits::Material;
                },
            },
            op);
    }
    for (const auto& slot : next->instances) {
        if (!slot.value) continue;
        require(next->meshes, slot.value->mesh.index, slot.value->mesh.generation, "mesh used by an instance");
        require(next->materials, slot.value->material.index, slot.value->material.generation,
                "material used by an instance");
    }

    for (const auto& slot : next->materials) {
        if (!slot.value) continue;
        for (std::uint32_t texture : {slot.value->base_color_tex, slot.value->roughness_tex, slot.value->metallic_tex,
                                      slot.value->emission_tex, slot.value->normal_tex})
            if (texture != kNoTexture && (texture >= next->textures.size() || !next->textures[texture].value))
                throw std::invalid_argument("a material uses a texture that does not exist");
    }

    current_ = {std::move(next), current_.revision + 1, dirty, current_.state};
    return current_;
}

bool same_world(const SceneState& a, const SceneState& b) {
    return &a == &b || (a.environment == b.environment && a.meshes == b.meshes && a.materials == b.materials &&
                        a.instances == b.instances && a.textures == b.textures &&
                        a.environment_map == b.environment_map && a.fog == b.fog && a.sun == b.sun &&
                        a.spots == b.spots && a.hidden_from_camera == b.hidden_from_camera && a.changing == b.changing);
}

bool has_holes(const SceneState& state, const MaterialDesc& m) {
    return m.opacity < 1.0f || m.alpha_cutoff > 0.0f ||
           (m.base_color_tex != kNoTexture && state.textures[m.base_color_tex].value->translucent);
}

std::uint32_t features(const SceneState& state) {
    std::uint32_t bits = 0;
    if (state.fog.density > 0.0f) bits |= kFeatureFog;
    const Camera& c = state.camera;
    if (c.end && *c.end != pose_of(c) && c.shutter_close > c.shutter_open) bits |= kFeatureCameraMotion;
    if (state.environment_map) bits |= kFeatureEnvironmentMap;
    if (state.sun.enabled && !is_black(state.sun.radiance)) bits |= kFeatureSun;
    for (const auto& slot : state.instances) {
        if (!slot.value) continue;
        // Also while it is not drawn: the fast mode starts anew when the features change, and lamps go on and off.
        if (state.hidden_from_camera.contains(slot.value->material.index)) bits |= kFeatureHidden;
        if (!is_drawn(*slot.value)) continue;
        const MaterialDesc& m = *state.materials[slot.value->material.index].value;
        const auto change = state.changing.find(slot.value->material.index);
        const MaterialChanges later = change != state.changing.end() ? change->second : MaterialChanges{};
        if (m.transmission > 0.0f) bits |= kFeatureGlass;
        if ((later.emission || !is_black(m.emission)) && state.spots.contains(slot.value->material.index)) bits |= kFeatureSpots;
        if (later.opacity || has_holes(state, m)) bits |= kFeatureCutouts;
        if (m.normal_tex != kNoTexture) bits |= kFeatureNormalMaps;
        if (m.clearcoat > 0.0f || m.subsurface > 0.0f || m.sheen > 0.0f || m.anisotropy > 0.0f || m.multiscatter > 0.0f)
            bits |= kFeatureLayers;
        if (m.clearcoat > 0.0f || m.sheen > 0.0f || m.multiscatter > 0.0f || (m.subsurface > 0.0f && m.thin == 0u))
            bits |= kFeatureCoating;
        if (m.anisotropy > 0.0f) bits |= kFeatureAnisotropy;
        if (lets_light_through(m)) bits |= kFeatureSheets;
        if (rough_glass(m)) bits |= kFeatureRoughGlass;
        if (is_pane(m)) bits |= kFeaturePanes;
        for (std::uint32_t texture : {m.base_color_tex, m.roughness_tex, m.metallic_tex, m.emission_tex, m.normal_tex})
            if (texture != kNoTexture) bits |= kFeatureTextures;
    }
    return bits;
}

bool same_lighting(const SceneState& a, const SceneState& b) {
    if (!(a.environment == b.environment && a.sun == b.sun && a.spots == b.spots)) return false;
    const auto emission = [](const SceneState& s, std::size_t slot) {
        const bool drawn = slot < s.instances.size() && s.instances[slot].value && is_drawn(*s.instances[slot].value);
        return drawn ? s.materials[s.instances[slot].value->material.index].value->emission : vec3(0.0f);
    };
    // The image that colours the light or has the holes in it, or null.
    const auto image = [](const SceneState& s, std::uint32_t texture) -> const TextureDesc* {
        return texture == kNoTexture ? nullptr : s.textures[texture].value->data.get();
    };
    for (std::size_t slot = 0; slot < std::max(a.instances.size(), b.instances.size()); ++slot) {
        const Vec3 light = emission(a, slot);
        if (!(light == emission(b, slot))) return false;
        if (is_black(light)) continue;
        const Instance &x = *a.instances[slot].value, &y = *b.instances[slot].value;
        const MaterialDesc &m = *a.materials[x.material.index].value, &n = *b.materials[y.material.index].value;
        if (m.opacity != n.opacity || m.alpha_cutoff != n.alpha_cutoff) return false;
        if (image(a, m.emission_tex) != image(b, n.emission_tex) || image(a, m.base_color_tex) != image(b, n.base_color_tex)) return false;
        if (!(x.transform == y.transform && a.meshes[x.mesh.index].value == b.meshes[y.mesh.index].value)) return false;
    }
    return true;
}

bool same_light_samples(const SceneState& a, const SceneState& b) {
    if (&a != &b && !(a.materials == b.materials && a.spots == b.spots)) return false;
    const auto light = [](const SceneState& s, std::size_t slot) -> const Instance* {
        if (slot >= s.instances.size() || !s.instances[slot].value || !is_drawn(*s.instances[slot].value)) return nullptr;
        const Instance& in = *s.instances[slot].value;
        return is_black(s.materials[in.material.index].value->emission) ? nullptr : &in;
    };
    for (std::size_t slot = 0; slot < std::max(a.instances.size(), b.instances.size()); ++slot) {
        const Instance *x = light(a, slot), *y = light(b, slot);
        if (!x && !y) continue;
        if (!x || !y || x->material != y->material || !(x->transform == y->transform) ||
            !(y->transform.open == y->transform.close) ||
            !(a.meshes[x->mesh.index].value == b.meshes[y->mesh.index].value))
            return false;
    }
    return true;
}

DrawList build_draw_list(const SceneState& state) {
    DrawList list;
    std::vector<double> weights;
    for (std::uint32_t index = 0; index < state.instances.size(); ++index) {
        const auto& slot = state.instances[index];
        if (!slot.value || !is_drawn(*slot.value)) continue;
        const Instance& in = *slot.value;
        DrawInstance d{in.mesh.index, in.material.index, kNoLight, in.transform, index,
                       !state.hidden_from_camera.contains(in.material.index)};
        const MaterialDesc& material = *state.materials[in.material.index].value;
        const Vec3 emission = material.emission;
        if (!is_black(emission)) {
            // A texture counts with its mean. Any part of it may be brighter, so its light always keeps some chance.
            double power = luminance(emission);
            if (material.emission_tex != kNoTexture)
                power *= std::max(state.textures[material.emission_tex].value->mean, 1e-3f);
            const Mesh& mesh = *state.meshes[in.mesh.index].value->data;
            // Picking probabilities use the mid-shutter area. The area density itself is computed
            // at each path's own time, so moving lights stay unbiased.
            const Affine mid = lerp(in.transform.open, in.transform.close, 0.5f);
            d.first_light = static_cast<std::uint32_t>(list.lights.size());
            for (std::uint32_t p = 0; p * 3 < mesh.indices.size(); ++p) {
                const Vec3 a = transform_point(mid, mesh.positions[mesh.indices[p * 3]]);
                const Vec3 b = transform_point(mid, mesh.positions[mesh.indices[p * 3 + 1]]);
                const Vec3 c = transform_point(mid, mesh.positions[mesh.indices[p * 3 + 2]]);
                const double area = 0.5 * length(cross(b - a, c - a));
                list.lights.push_back({static_cast<std::uint32_t>(list.instances.size()), p, 0.0f, 0.0f});
                weights.push_back(std::max(area, 1e-12) * power);
            }
        }
        list.instances.push_back(d);
    }
    double total = 0.0, running = 0.0;
    for (double w : weights) total += w;
    list.light_power = total;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        running += weights[i];
        list.lights[i].pick_pdf = static_cast<float>(weights[i] / total);
        list.lights[i].cdf = static_cast<float>(running / total);
    }
    if (!list.lights.empty()) list.lights.back().cdf = 1.0f;
    return list;
}

std::vector<AliasEntry> build_alias_table(const std::vector<LightItem>& lights) {
    std::vector<double> weights;
    for (const LightItem& l : lights) weights.push_back(static_cast<double>(l.pick_pdf));
    return build_alias_table(weights);
}

std::vector<AliasEntry> build_alias_table(const std::vector<double>& weights) {
    const auto count = static_cast<std::uint32_t>(weights.size());
    std::vector<AliasEntry> table(count);
    std::vector<double> scaled(count);
    std::vector<std::uint32_t> small, large;
    double total = 0.0;
    for (double w : weights) total += w;
    for (std::uint32_t i = 0; i < count; ++i) {
        scaled[i] = total > 0.0 ? weights[i] / total * count : 1.0;
        (scaled[i] < 1.0 ? small : large).push_back(i);
    }
    while (!small.empty() && !large.empty()) {
        const std::uint32_t s = small.back(), l = large.back();
        small.pop_back();
        table[s] = {static_cast<float>(scaled[s]), l};
        scaled[l] -= 1.0 - scaled[s];
        if (scaled[l] < 1.0) {
            large.pop_back();
            small.push_back(l);
        }
    }
    // What is left differs from one only by rounding.
    for (const auto& rest : {small, large})
        for (std::uint32_t i : rest) table[i] = {1.0f, i};
    return table;
}

}  // namespace sora::scene
