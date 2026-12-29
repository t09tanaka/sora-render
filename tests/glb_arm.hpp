// A procedural test model: a cylinder "arm" along +y, skinned to a shoulder and an elbow joint. The elbow
// bends by 90 degrees within kBendSeconds, about the z axis. A lamp, a wall behind the arm and a
// camera come with it.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace test::arm {

inline constexpr float kRadius = 0.15f;
inline constexpr float kElbow = 1.0f;  // height of the second joint
inline constexpr float kBendSeconds = 0.5f;
inline constexpr int kSides = 16;
inline constexpr int kRings = 21;  // ring r is at height r / 10
inline constexpr int kVertices = kSides * kRings;

// The share of the elbow joint: a smooth transition from 0 below the elbow to 1 above it.
inline float elbow_weight(float y) { return std::fmin(std::fmax((y - 0.8f) / 0.4f, 0.0f), 1.0f); }

class Glb {
public:
    // Appends `values` as a buffer view with one accessor and returns the accessor's number.
    template <class T>
    int add(const std::vector<T>& values, int component_type, const char* type, int components) {
        while (bin_.size() % 4) bin_.push_back(0);
        const std::size_t offset = bin_.size(), bytes = values.size() * sizeof(T);
        bin_.resize(offset + bytes);
        std::memcpy(bin_.data() + offset, values.data(), bytes);
        const std::string comma = count_ ? "," : "";
        views_ += comma + "{\"buffer\":0,\"byteOffset\":" + std::to_string(offset) +
                  ",\"byteLength\":" + std::to_string(bytes) + "}";
        accessors_ += comma + "{\"bufferView\":" + std::to_string(count_) +
                      ",\"componentType\":" + std::to_string(component_type) +
                      ",\"count\":" + std::to_string(values.size() / static_cast<std::size_t>(components)) +
                      ",\"type\":\"" + type + "\"}";
        return count_++;
    }

    // Appends an accessor of zeros, of which `replaced` are those of the accessor `values`, at the places that the accessor
    // `indices` names. Both have to come from add(), which gives accessors and buffer views the same numbers.
    int add_sparse(int count, int replaced, int indices, int index_type, int values) {
        views_ += ",{\"buffer\":0,\"byteLength\":0}";
        accessors_ += ",{\"componentType\":5126,\"type\":\"VEC3\",\"count\":" + std::to_string(count) +
                      ",\"sparse\":{\"count\":" + std::to_string(replaced) + ",\"indices\":{\"bufferView\":" +
                      std::to_string(indices) + ",\"componentType\":" + std::to_string(index_type) +
                      "},\"values\":{\"bufferView\":" + std::to_string(values) + "}}}";
        return count_++;
    }

    // `body` holds the members of the root object other than asset, buffers, bufferViews and accessors.
    std::vector<std::uint8_t> finish(const std::string& body) const {
        std::string json = "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":" +
                           std::to_string(bin_.size()) + "}],\"bufferViews\":[" + views_ + "],\"accessors\":[" +
                           accessors_ + "]," + body + "}";
        while (json.size() % 4) json += ' ';
        std::vector<std::uint8_t> bin = bin_;
        while (bin.size() % 4) bin.push_back(0);
        std::vector<std::uint8_t> out;
        const auto u32 = [&](std::size_t v) {
            for (int k = 0; k < 4; ++k) out.push_back(static_cast<std::uint8_t>(v >> (8 * k)));
        };
        u32(0x46546c67);  // "glTF"
        u32(2);
        u32(12 + 8 + json.size() + 8 + bin.size());
        u32(json.size());
        u32(0x4e4f534a);  // "JSON"
        out.insert(out.end(), json.begin(), json.end());
        u32(bin.size());
        u32(0x004e4942);  // "BIN"
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }

private:
    std::vector<std::uint8_t> bin_;
    std::string views_, accessors_;
    int count_ = 0;
};

inline std::vector<std::uint8_t> glb() {
    constexpr float kTwoPi = 6.28318530718f;
    std::vector<float> positions, normals, weights;
    std::vector<std::uint8_t> joints;
    std::vector<std::uint16_t> indices;
    for (int r = 0; r < kRings; ++r) {
        const float y = static_cast<float>(r) / 10.0f;
        for (int s = 0; s < kSides; ++s) {
            const float a = kTwoPi * static_cast<float>(s) / kSides;
            positions.insert(positions.end(), {kRadius * std::cos(a), y, kRadius * std::sin(a)});
            normals.insert(normals.end(), {std::cos(a), 0.0f, std::sin(a)});
            joints.insert(joints.end(), {0, 1, 0, 0});
            const float w = elbow_weight(y);
            weights.insert(weights.end(), {1 - w, w, 0, 0});
        }
    }
    const auto vertex = [](int r, int s) { return static_cast<std::uint16_t>(r * kSides + s % kSides); };
    for (int r = 0; r + 1 < kRings; ++r)
        for (int s = 0; s < kSides; ++s)
            indices.insert(indices.end(), {vertex(r, s), vertex(r + 1, s), vertex(r + 1, s + 1),  //
                                           vertex(r, s), vertex(r + 1, s + 1), vertex(r, s + 1)});

    Glb g;
    const int position = g.add(positions, 5126, "VEC3", 3);
    const int normal = g.add(normals, 5126, "VEC3", 3);
    const int joint = g.add(joints, 5121, "VEC4", 4);
    const int weight = g.add(weights, 5126, "VEC4", 4);
    const int index = g.add(indices, 5123, "SCALAR", 1);
    // Inverse bind matrices, column-major: the shoulder sits at the origin, the elbow at (0, kElbow, 0).
    const int bind = g.add(std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,  //
                                              1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -kElbow, 0, 1},
                           5126, "MAT4", 16);
    const int times = g.add(std::vector<float>{0, kBendSeconds}, 5126, "SCALAR", 1);
    const float h = std::sqrt(0.5f);  // quarter turn about z: (0, 0, sin 45, cos 45)
    const int turns = g.add(std::vector<float>{0, 0, 0, 1, 0, 0, h, h}, 5126, "VEC4", 4);
    // A square lamp of side 2 in front of the arm, above the camera, its front facing -z.
    const int lamp = g.add(std::vector<float>{-1, 1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0}, 5126, "VEC3", 3);
    const int lamp_index = g.add(std::vector<std::uint16_t>{0, 2, 1, 0, 3, 2}, 5123, "SCALAR", 1);

    const int wall_index = g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);  // faces +z

    const auto n = [](int v) { return std::to_string(v); };
    return g.finish(
        "\"extensionsUsed\":[\"KHR_materials_emissive_strength\"],"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0,2,3,4,5]}],"
        "\"nodes\":["
        "{\"name\":\"shoulder\",\"children\":[1]},"
        "{\"name\":\"elbow\",\"translation\":[0," + std::to_string(kElbow) + ",0]},"
        "{\"name\":\"arm\",\"mesh\":0,\"skin\":0},"
        "{\"name\":\"lamp\",\"mesh\":1,\"translation\":[0,3,3]},"
        "{\"name\":\"camera\",\"camera\":0,\"translation\":[0,1,4]},"
        "{\"name\":\"wall\",\"mesh\":2,\"translation\":[0,1,-0.5],\"scale\":[3,2,1]}],"
        "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.7,\"znear\":0.1}}],"
        "\"materials\":["
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.8,0.45,0.3,1],\"metallicFactor\":0,"
        "\"roughnessFactor\":0.6}},"
        "{\"emissiveFactor\":[1,1,1],\"extensions\":{\"KHR_materials_emissive_strength\":"
        "{\"emissiveStrength\":8}}},"
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.35,0.4,0.5,1],\"metallicFactor\":0}}],"
        "\"meshes\":["
        "{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(position) + ",\"NORMAL\":" + n(normal) +
        ",\"JOINTS_0\":" + n(joint) + ",\"WEIGHTS_0\":" + n(weight) + "},\"indices\":" + n(index) +
        ",\"material\":0}]},"
        "{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(lamp) + "},\"indices\":" + n(lamp_index) +
        ",\"material\":1}]},"
        "{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(lamp) + "},\"indices\":" + n(wall_index) +
        ",\"material\":2}]}],"
        "\"skins\":[{\"joints\":[0,1],\"inverseBindMatrices\":" + n(bind) + "}],"
        "\"animations\":[{\"samplers\":[{\"input\":" + n(times) + ",\"output\":" + n(turns) + "}],"
        "\"channels\":[{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"rotation\"}}]}]");
}

inline void write(const std::string& path, const std::vector<std::uint8_t>& data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!file) throw std::runtime_error("cannot write " + path);
}

}  // namespace test::arm
