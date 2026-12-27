#include "core/bevel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "sora/shared/texture.h"

namespace sora::scene {
namespace {

constexpr std::uint32_t kNone = 0xffffffffu;

// Corner k of triangle t is t * 3 + k. The side after a corner leads to the next corner of its triangle.
std::uint32_t next(std::uint32_t corner) { return corner % 3 == 2 ? corner - 2 : corner + 1; }
std::uint32_t previous(std::uint32_t corner) { return corner % 3 == 0 ? corner + 2 : corner - 1; }

// The corners of adjacent triangles at one point between two edges that are kept apart: they move together.
struct Sector {
    std::vector<std::uint32_t> corners;  // counter-clockwise
    bool sharp_start = false, sharp_end = false;
    Vec3 offset = vec3(0.0f);
};
// All sectors around a point, counter-clockwise. `closed` if the last one borders on the first.
struct Fan {
    std::vector<std::uint32_t> sectors;
    bool closed = false;
};

class Beveler {
public:
    Beveler(const Mesh& mesh, float width, float min_angle_deg) : in_(mesh), width_(width) {
        weld();
        connect(std::cos(min_angle_deg * kPi / 180.0f));
    }

    Mesh run() {
        if (std::none_of(sharp_.begin(), sharp_.end(), [](bool s) { return s; })) return in_;
        for (std::uint32_t corner = 0; corner < point_.size(); ++corner)
            if (sector_[corner] == kNone) walk_around(corner);
        for (Sector& s : sectors_) s.offset = inset(s);
        find_split_vertices();
        make_room();
        emit();
        return std::move(out_);
    }

private:
    Vec3 at(std::uint32_t corner) const { return in_.positions[index_[corner]]; }
    Vec3 moved(std::uint32_t corner) const { return at(corner) + sectors_[sector_[corner]].offset * room_[point_[corner]]; }

    void weld() {
        std::map<std::tuple<float, float, float>, std::uint32_t> known;
        std::vector<std::uint32_t> ids;
        for (Vec3 p : in_.positions)  // adding zero makes one of the two zeros
            ids.push_back(known.try_emplace({p.x + 0.0f, p.y + 0.0f, p.z + 0.0f}, static_cast<std::uint32_t>(known.size()))
                              .first->second);
        for (std::size_t i = 0; i + 2 < in_.indices.size(); i += 3) {
            const std::array<std::uint32_t, 3> v = {in_.indices[i], in_.indices[i + 1], in_.indices[i + 2]};
            const Vec3 p = in_.positions[v[0]], n = cross(in_.positions[v[1]] - p, in_.positions[v[2]] - p);
            const float size = length(n);
            if (!(size > 0.0f)) continue;  // no one can see it
            face_.push_back(n / size);
            for (std::uint32_t k : v) {
                index_.push_back(k);
                point_.push_back(ids[k]);
            }
        }
        room_.assign(known.size(), 1.0f);
        sector_.assign(point_.size(), kNone);
    }

    void connect(float sharp_below) {
        struct Side {
            std::uint32_t corner = kNone, count = 0;
        };
        std::map<std::pair<std::uint32_t, std::uint32_t>, Side> sides;
        for (std::uint32_t c = 0; c < point_.size(); ++c) {
            Side& s = sides[{point_[c], point_[next(c)]}];
            s.corner = c;
            ++s.count;
        }
        opposite_.assign(point_.size(), kNone);
        sharp_.assign(point_.size(), false);
        for (std::uint32_t c = 0; c < point_.size(); ++c) {
            const auto other = sides.find({point_[next(c)], point_[c]});
            if (other == sides.end() || other->second.count != 1 || sides[{point_[c], point_[next(c)]}].count != 1) continue;
            opposite_[c] = other->second.corner;
            sharp_[c] = dot(face_[c / 3], face_[opposite_[c] / 3]) < sharp_below;
        }
    }

    // The corner at the same point in the next triangle, counter-clockwise or clockwise.
    std::uint32_t turn_left(std::uint32_t c) const { return opposite_[previous(c)]; }
    std::uint32_t turn_right(std::uint32_t c) const { return opposite_[c] == kNone ? kNone : next(opposite_[c]); }

    void walk_around(std::uint32_t corner) {
        // Start behind an open side, else behind a sharp edge, else anywhere.
        std::uint32_t first = corner, sharp = kNone;
        bool open = false;
        for (std::uint32_t c = corner;;) {
            if (sharp_[c]) sharp = c;
            const std::uint32_t right = turn_right(c);
            if (right == kNone) {
                first = c;
                open = true;
                break;
            }
            c = right;
            if (c == corner) break;
        }
        if (!open && sharp != kNone) first = sharp;
        Fan fan;
        fan.closed = !open;
        for (std::uint32_t c = first; c != kNone; c = turn_left(c)) {
            if (c == first && !fan.sectors.empty()) break;
            if (fan.sectors.empty() || sharp_[c]) {
                fan.sectors.push_back(static_cast<std::uint32_t>(sectors_.size()));
                sectors_.push_back({{}, sharp_[c], false, vec3(0.0f)});
            }
            sectors_.back().corners.push_back(c);
            sectors_.back().sharp_end = sharp_[previous(c)];
            sector_[c] = fan.sectors.back();
        }
        fans_.push_back(std::move(fan));
    }

    // Where a sector moves to be `width_` away from its sharp edges, and not at all from open ones.
    Vec3 inset(const Sector& s) const {
        if (!s.sharp_start && !s.sharp_end) return vec3(0.0f);
        const std::uint32_t a = s.corners.front(), b = s.corners.back();
        // A single sharp edge that ends in a smooth surface: the strip runs out at its end.
        if (s.sharp_start && s.sharp_end && opposite_[a] == previous(b)) return vec3(0.0f);
        const Vec3 along_a = normalize(at(next(a)) - at(a)), along_b = normalize(at(previous(b)) - at(b));
        const Vec3 in_a = cross(face_[a / 3], along_a), in_b = cross(along_b, face_[b / 3]);  // away from the edges
        const float wa = s.sharp_start ? width_ : 0.0f, wb = s.sharp_end ? width_ : 0.0f, c = dot(in_a, in_b);
        Vec3 offset;
        if (c > 0.999f) offset = wa == wb ? (in_a + in_b) * (wa / (1.0f + c)) : in_a * std::max(wa, wb);
        else {
            const float rest = std::max(1.0f - c * c, 0.02f);  // sharp corners would move without limit
            offset = in_a * ((wa - c * wb) / rest) + in_b * ((wb - c * wa) / rest);
        }
        return offset;
    }

    // Takes back what turns triangles over. Triangles that face the same way as before cannot overlap in their plane. Their
    // sides must keep their direction as well: a face that has shrunk past its centre is turned around, but not over.
    void make_room() {
        for (int round = 0; round < 40; ++round) {
            bool fits = true;
            std::vector<float> next_room = room_;
            for (std::uint32_t c = 0; c < point_.size(); c += 3) {
                const Vec3 before = cross(at(c + 1) - at(c), at(c + 2) - at(c)), v0 = moved(c);
                const Vec3 after = cross(moved(c + 1) - v0, moved(c + 2) - v0);
                bool good = dot(after, face_[c / 3]) >= 0.02f * length(before) && dot(after, face_[c / 3]) >= 0.7f * length(after);
                for (std::uint32_t k = c; k < c + 3; ++k) {
                    const Vec3 side = at(next(k)) - at(k);
                    good = good && dot(moved(next(k)) - moved(k), side) >= 0.05f * dot(side, side);
                }
                if (good) continue;
                fits = false;
                for (std::uint32_t k = c; k < c + 3; ++k) next_room[point_[k]] = round < 30 ? 0.7f * room_[point_[k]] : 0.0f;
            }
            if (fits) return;
            room_ = std::move(next_room);
        }
    }

    // Vertices that corners of several sectors share. Their normals are means over the edges between those.
    void find_split_vertices() {
        split_.assign(in_.positions.size(), false);
        std::vector<std::uint32_t> first(in_.positions.size(), kNone);
        for (std::uint32_t c = 0; c < point_.size(); ++c) {
            std::uint32_t& s = first[index_[c]];
            if (s == kNone) s = sector_[c];
            split_[index_[c]] = split_[index_[c]] || s != sector_[c];
        }
    }

    Vec3 normal_of(std::uint32_t corner) const {
        if (in_.normals.empty()) return face_[corner / 3];
        if (!split_[index_[corner]]) return in_.normals[index_[corner]];
        // Smooth within the sector only: the mean of its triangles at this vertex, by their angles.
        Vec3 sum = vec3(0.0f);
        for (std::uint32_t c : sectors_[sector_[corner]].corners) {
            if (index_[c] != index_[corner]) continue;
            const Vec3 a = at(next(c)) - at(c), b = at(previous(c)) - at(c);
            sum = sum + face_[c / 3] * std::atan2(length(cross(a, b)), dot(a, b));
        }
        const float size = length(sum);
        return size > 1e-6f ? sum / size : face_[corner / 3];
    }

    // (u, v) of the map that triangle of `corner` has, at the position p or below it.
    Vec2 uv_at(std::uint32_t corner, Vec3 p) const {
        if (in_.uvs.empty()) return vec2(0.0f, 0.0f);
        const std::uint32_t t = corner - corner % 3;
        const Vec2 uv0 = in_.uvs[index_[t]] * -1.0f;
        const TriangleMap map{at(t + 1) - at(t), at(t + 2) - at(t), in_.uvs[index_[t + 1]] + uv0, in_.uvs[index_[t + 2]] + uv0};
        return in_.uvs[index_[corner]] + uv_along(map, cross(map.edge1, map.edge2), p - at(corner));
    }

    std::uint32_t vertex(Vec3 p, Vec3 n, Vec2 uv) {
        out_.positions.push_back(p);
        out_.normals.push_back(n);
        if (!in_.uvs.empty()) out_.uvs.push_back(uv);
        return static_cast<std::uint32_t>(out_.positions.size() - 1);
    }
    // The vertex of a corner, shared with other corners that had the same one before and still agree about it.
    std::uint32_t face_vertex(std::uint32_t corner) {
        if (made_[corner] != kNone) return made_[corner];
        const Vec3 n = normal_of(corner);
        for (std::uint32_t c : sectors_[sector_[corner]].corners)
            if (made_[c] != kNone && index_[c] == index_[corner]) {
                const Vec3 other = out_.normals[made_[c]];
                if (dot(other, n) > 0.99999f * length(n) * length(other)) return made_[corner] = made_[c];
            }
        const Vec3 p = moved(corner);
        return made_[corner] = vertex(p, n, uv_at(corner, p));
    }
    // The same point as part of a strip, on which the texture of the triangle at `chart` goes on.
    std::uint32_t strip_vertex(std::uint32_t corner, std::uint32_t chart) {
        const std::uint32_t v = face_vertex(corner);
        if (in_.uvs.empty()) return v;
        const Vec3 p = out_.positions[v];
        return vertex(p, out_.normals[v], uv_at(chart, p));
    }
    void triangle(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        const Vec3 p = out_.positions[a], q = out_.positions[b], r = out_.positions[c];
        if (p == q || q == r || r == p) return;
        out_.indices.insert(out_.indices.end(), {a, b, c});
    }

    void emit() {
        made_.assign(point_.size(), kNone);
        for (std::uint32_t c = 0; c < point_.size(); c += 3) triangle(face_vertex(c), face_vertex(c + 1), face_vertex(c + 2));
        for (std::uint32_t c = 0; c < point_.size(); ++c) {
            const std::uint32_t o = opposite_[c];
            if (!sharp_[c] || o < c) continue;
            // From c to next(c) on this side, and back from o to next(o) on the other one.
            const std::uint32_t a = face_vertex(c), b = face_vertex(next(c));
            const std::uint32_t d = strip_vertex(next(o), c), e = strip_vertex(o, next(c));
            triangle(b, a, d);
            triangle(b, d, e);
        }
        for (const Fan& fan : fans_) {
            if (fan.sectors.size() < 3) continue;
            const std::uint32_t chart = sectors_[fan.sectors[0]].corners[0], hub = face_vertex(chart);
            std::uint32_t last = strip_vertex(sectors_[fan.sectors[1]].corners[0], chart);
            for (std::size_t k = 2; k < fan.sectors.size(); ++k) {
                const std::uint32_t v = strip_vertex(sectors_[fan.sectors[k]].corners[0], chart);
                triangle(hub, last, v);
                last = v;
            }
        }
    }

    const Mesh& in_;
    float width_;
    Mesh out_;
    std::vector<std::uint32_t> index_, point_;  // by corner: vertex of the mesh, and the number of its position
    std::vector<Vec3> face_;                    // unit normals
    std::vector<std::uint32_t> opposite_;       // by side: that of the other triangle, or kNone
    std::vector<bool> sharp_;                   // by side
    std::vector<std::uint32_t> sector_;         // by corner
    std::vector<Sector> sectors_;
    std::vector<bool> split_;                   // by vertex of the mesh
    std::vector<Fan> fans_;
    std::vector<float> room_;                   // by position: share of the offset for which there is room
    std::vector<std::uint32_t> made_;           // by corner: vertex of the result
};

}  // namespace

Mesh bevel_mesh(const Mesh& mesh, float width, float min_angle_deg) {
    if (!(width >= 0.0f && std::isfinite(width)))
        throw std::invalid_argument("the width of a bevel must be finite and not negative");
    if (!(min_angle_deg > 0.0f && min_angle_deg <= 180.0f))
        throw std::invalid_argument("the angle of bevelled edges must be above 0 and at most 180");
    validate(mesh);
    return width > 0.0f ? Beveler(mesh, width, min_angle_deg).run() : mesh;
}

}  // namespace sora::scene
