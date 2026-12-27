#include "core/skinning.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sora::anim {

using scene::operator*;

namespace {

Quat scaled(Quat q, float s) { return {q.x * s, q.y * s, q.z * s, q.w * s}; }
Quat added(Quat a, Quat b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }

std::size_t components(Path path) { return path == Path::Rotation ? 4 : 3; }
std::size_t values_per_key(const AnimationChannel& c) {
    return components(c.path) * (c.interpolation == Interpolation::CubicSpline ? 3 : 1);
}

// The value of `c` at `time`, the first 3 or 4 elements of the result.
std::array<float, 4> sample(const AnimationChannel& c, float time) {
    const std::size_t n = components(c.path), stride = values_per_key(c);
    const bool cubic = c.interpolation == Interpolation::CubicSpline;
    // Element `part` of key `k`: 0 in-tangent, 1 value, 2 out-tangent. Without tangents only the value.
    const auto at = [&](std::size_t k, std::size_t part) { return &c.values[k * stride + (cubic ? part * n : 0)]; };
    const auto value = [&](std::size_t k) {
        std::array<float, 4> v{};
        std::copy_n(at(k, 1), n, v.begin());
        return v;
    };
    const auto next = std::upper_bound(c.times.begin(), c.times.end(), time);
    if (next == c.times.begin()) return value(0);
    if (next == c.times.end()) return value(c.times.size() - 1);
    const auto k1 = static_cast<std::size_t>(next - c.times.begin()), k0 = k1 - 1;
    if (c.interpolation == Interpolation::Step) return value(k0);
    const float span = c.times[k1] - c.times[k0], u = (time - c.times[k0]) / span;
    std::array<float, 4> a = value(k0), b = value(k1), r{};
    if (cubic) {  // Hermite spline, glTF 2.0 appendix C
        const float u2 = u * u, u3 = u2 * u;
        for (std::size_t i = 0; i < n; ++i)
            r[i] = (2 * u3 - 3 * u2 + 1) * a[i] + span * (u3 - 2 * u2 + u) * at(k0, 2)[i] +
                   (-2 * u3 + 3 * u2) * b[i] + span * (u3 - u2) * at(k1, 0)[i];
    } else if (c.path == Path::Rotation) {
        const Quat q = slerp({a[0], a[1], a[2], a[3]}, {b[0], b[1], b[2], b[3]}, u);
        r = {q.x, q.y, q.z, q.w};
    } else {
        for (std::size_t i = 0; i < n; ++i) r[i] = a[i] + (b[i] - a[i]) * u;
    }
    return r;
}

}  // namespace

Quat normalize(Quat q) {
    const float length = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return length > 0 ? scaled(q, 1.0f / length) : Quat{};
}

Quat slerp(Quat a, Quat b, float t) {
    a = normalize(a);
    b = normalize(b);
    float cosine = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (cosine < 0) {  // q and -q are the same rotation: take the shorter way
        b = scaled(b, -1);
        cosine = -cosine;
    }
    if (cosine > 0.9995f) return normalize(added(scaled(a, 1 - t), scaled(b, t)));
    const float angle = std::acos(cosine), sine = std::sin(angle);
    return normalize(added(scaled(a, std::sin((1 - t) * angle) / sine), scaled(b, std::sin(t * angle) / sine)));
}

Affine to_affine(const Trs& trs) {
    const Quat q = normalize(trs.rotation);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return {vec3(1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy)) * trs.scale.x,
            vec3(2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx)) * trs.scale.y,
            vec3(2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy)) * trs.scale.z, trs.translation};
}

void validate(const Skeleton& skeleton) {
    const std::size_t count = skeleton.joints.size();
    for (const Joint& joint : skeleton.joints)
        if (joint.parent < -1 || (joint.parent >= 0 && static_cast<std::size_t>(joint.parent) >= count))
            throw std::invalid_argument("skeleton: parent index out of range");
    // 0 unvisited, 1 on the current path, 2 known to reach a root.
    std::vector<std::uint8_t> state(count, 0);
    std::vector<std::size_t> path;
    for (std::size_t i = 0; i < count; ++i) {
        std::int32_t j = static_cast<std::int32_t>(i);
        for (path.clear(); j >= 0 && state[static_cast<std::size_t>(j)] == 0;
             j = skeleton.joints[static_cast<std::size_t>(j)].parent) {
            state[static_cast<std::size_t>(j)] = 1;
            path.push_back(static_cast<std::size_t>(j));
        }
        if (j >= 0 && state[static_cast<std::size_t>(j)] == 1) throw std::invalid_argument("skeleton: cycle");
        for (std::size_t p : path) state[p] = 2;
    }
    for (const AnimationChannel& c : skeleton.channels) {
        if (c.joint >= count) throw std::invalid_argument("animation: joint index out of range");
        if (c.times.empty() || c.values.size() != c.times.size() * values_per_key(c))
            throw std::invalid_argument("animation: times and values do not match");
        for (std::size_t k = 0; k < c.times.size(); ++k)
            if (!std::isfinite(c.times[k]) || (k > 0 && !(c.times[k] > c.times[k - 1])))
                throw std::invalid_argument("animation: times must ascend");
        if (!std::all_of(c.values.begin(), c.values.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("animation: non-finite value");
    }
}

std::vector<Affine> evaluate_pose(const Skeleton& skeleton, float time_sec) {
    return evaluate_pose(skeleton, time_sec, time_sec);
}

std::vector<Affine> evaluate_pose(const Skeleton& skeleton, float time_sec, float step_sec) {
    const std::size_t count = skeleton.joints.size();
    std::vector<Trs> local(count);
    for (std::size_t i = 0; i < count; ++i) local[i] = skeleton.joints[i].rest;
    for (const AnimationChannel& c : skeleton.channels) {
        const std::array<float, 4> v = sample(c, c.interpolation == Interpolation::Step ? step_sec : time_sec);
        Trs& trs = local[c.joint];
        if (c.path == Path::Translation) trs.translation = vec3(v[0], v[1], v[2]);
        else if (c.path == Path::Scale) trs.scale = vec3(v[0], v[1], v[2]);
        else trs.rotation = {v[0], v[1], v[2], v[3]};
    }
    std::vector<Affine> world(count);
    std::vector<bool> done(count, false);
    std::vector<std::size_t> chain;
    for (std::size_t i = 0; i < count; ++i) {
        chain.clear();
        for (std::int32_t j = static_cast<std::int32_t>(i); j >= 0 && !done[static_cast<std::size_t>(j)];
             j = skeleton.joints[static_cast<std::size_t>(j)].parent)
            chain.push_back(static_cast<std::size_t>(j));
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const Joint& joint = skeleton.joints[*it];
            const Affine m = joint.has_matrix ? joint.rest_matrix : to_affine(local[*it]);
            world[*it] = joint.parent < 0 ? m : world[static_cast<std::size_t>(joint.parent)] * m;
            done[*it] = true;
        }
    }
    return world;
}

void validate(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton) {
    const std::size_t count = mesh.rest_positions.size();
    if (mesh.joints.size() != count || mesh.weights.size() != count ||
        (!mesh.rest_normals.empty() && mesh.rest_normals.size() != count))
        throw std::invalid_argument("skin: vertex attributes do not match");
    if (!skin.inverse_bind_matrices.empty() && skin.inverse_bind_matrices.size() != skin.joints.size())
        throw std::invalid_argument("skin: one inverse bind matrix per joint");
    for (std::uint32_t j : skin.joints)
        if (j >= skeleton.joints.size()) throw std::invalid_argument("skin: joint node out of range");
    for (std::size_t v = 0; v < count; ++v)
        for (std::size_t k = 0; k < 4; ++k) {
            const float w = mesh.weights[v][k];
            if (!std::isfinite(w) || w < 0) throw std::invalid_argument("skin: weights must be finite and >= 0");
            if (w > 0 && mesh.joints[v][k] >= skin.joints.size())
                throw std::invalid_argument("skin: vertex joint out of range");
        }
}

std::vector<std::uint32_t> front_faces(std::vector<std::uint32_t> indices, const std::vector<std::uint8_t>& mirrored) {
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3)
        if (mirrored[indices[i]] + mirrored[indices[i + 1]] + mirrored[indices[i + 2]] >= 2)
            std::swap(indices[i + 1], indices[i + 2]);
    return indices;
}

SkinnedPoints skin_points(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton,
                          const std::vector<Affine>& world) {
    std::vector<Affine> palette(skin.joints.size());
    for (std::size_t i = 0; i < palette.size(); ++i) {
        const std::uint32_t node = skin.joints[i];
        palette[i] = world[node] * (skin.inverse_bind_matrices.empty() ? skeleton.joints[node].inverse_bind_matrix
                                                                       : skin.inverse_bind_matrices[i]);
    }
    SkinnedPoints out{mesh.rest_positions, mesh.rest_normals,
                      std::vector<std::uint8_t>(mesh.rest_positions.size(), std::uint8_t{0})};
    for (std::size_t v = 0; v < out.positions.size(); ++v) {
        Affine m{vec3(0.0f), vec3(0.0f), vec3(0.0f), vec3(0.0f)};
        float total = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const float w = mesh.weights[v][k];
            if (w <= 0) continue;
            const Affine& j = palette[mesh.joints[v][k]];
            m = {m.c0 + j.c0 * w, m.c1 + j.c1 * w, m.c2 + j.c2 * w, m.t + j.t * w};
            total += w;
        }
        if (total <= 0) continue;
        const float scale = 1.0f / total;
        m = {m.c0 * scale, m.c1 * scale, m.c2 * scale, m.t * scale};
        out.positions[v] = transform_point(m, mesh.rest_positions[v]);
        out.mirrored[v] = dot(m.c0, cross(m.c1, m.c2)) < 0;
        if (out.normals.empty()) continue;
        // The cofactor matrix flips with a mirroring transform; the normal must not.
        const Vec3 n = transform_normal(m, mesh.rest_normals[v]) * (out.mirrored[v] ? -1.0f : 1.0f);
        const float length2 = dot(n, n);
        if (length2 > 0 && std::isfinite(length2)) out.normals[v] = n / std::sqrt(length2);
    }
    return out;
}

SkinnedPoints evaluate_skin(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton, float time_sec) {
    return skin_points(mesh, skin, skeleton, evaluate_pose(skeleton, time_sec));
}

}  // namespace sora::anim
