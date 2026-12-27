#include "io/obj.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace sora::io {

namespace {

// The lines of a text file as a keyword and the words after it. Skips comments and empty lines, joins continued ones.
class Lines {
public:
    explicit Lines(std::string path) : path_(std::move(path)), file_(path_) {
        if (!file_) throw std::runtime_error("cannot read " + path_);
    }

    bool next() {
        std::string line, more;
        while (std::getline(file_, line)) {
            ++number_;
            while (trim(line), !line.empty() && line.back() == '\\' && std::getline(file_, more)) {
                ++number_;
                line.back() = ' ';
                line += more;
            }
            if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
            trim(line);
            std::istringstream stream(line);
            if (!(stream >> keyword)) continue;
            words.clear();
            for (std::string word; stream >> word;) words.push_back(word);
            const auto after = line.find_first_not_of(" \t", line.find(keyword) + keyword.size());
            rest = after == std::string::npos ? "" : line.substr(after);
            return true;
        }
        return false;
    }

    [[noreturn]] void fail(const std::string& problem) const {
        throw std::runtime_error(path_ + ":" + std::to_string(number_) + ": " + problem);
    }

    float number(std::size_t i) const {
        if (i >= words.size()) fail(keyword + " needs more numbers");
        char* end = nullptr;
        const float value = std::strtof(words[i].c_str(), &end);
        if (end == words[i].c_str() || *end != '\0' || !std::isfinite(value)) fail("not a number: " + words[i]);
        return value;
    }
    Vec3 triple() const { return {number(0), number(1), number(2)}; }
    Vec3 color() const { return words.size() == 1 ? vec3(number(0)) : triple(); }

    std::string keyword, rest;  // `rest` is everything after the keyword, for names with spaces
    std::vector<std::string> words;

private:
    static void trim(std::string& s) {
        const auto last = s.find_last_not_of(" \t\r");
        s.resize(last == std::string::npos ? 0 : last + 1);
    }

    std::string path_;
    std::ifstream file_;
    int number_ = 0;
};

std::string beside(const std::string& path, std::string name) {
    std::replace(name.begin(), name.end(), '\\', '/');
    return (std::filesystem::path(path).parent_path() / name).string();
}

void load_mtl(const std::string& path, std::map<std::string, ObjMaterial>& materials) {
    Lines line(path);
    ObjMaterial* m = nullptr;
    std::optional<Vec3> filter;
    float dissolve = 1.0f;
    int illumination = 2;
    const auto finish = [&] {
        if (!m) return;
        // Illumination models 4, 6, 7 and 9 are glass; what they let through is then not a hole.
        if (illumination == 4 || illumination == 6 || illumination == 7 || illumination == 9) {
            m->values.transmission = dissolve < 1.0f ? 1.0f - dissolve : 1.0f;
            m->values.base_color = filter.value_or(vec3(1.0f));
        } else {
            m->values.opacity = dissolve;
        }
    };
    while (line.next()) {
        const std::string& k = line.keyword;
        if (k == "newmtl") {
            finish();
            m = &(materials[line.rest] = {scene::make_material(vec3(0.8f)), {}, {}, {}, {}, {}, {}, {}});
            filter.reset();
            dissolve = 1.0f;
            illumination = 2;
            continue;
        }
        if (!m) line.fail(k + " before newmtl");
        const auto map = [&] {
            if (line.words.empty()) line.fail(k + " needs a file");
            return beside(path, line.words[0][0] == '-' ? line.words.back() : line.rest);  // options come first
        };
        const auto unit = [&](float v) { return std::clamp(v, 0.0f, 1.0f); };
        if (k == "Kd") m->values.base_color = line.color();
        else if (k == "Ke") m->values.emission = line.color();
        else if (k == "Ks") m->values.specular = unit(max_component(line.color()));
        // The Blinn-Phong exponent as the width of the GGX lobe with the same peak.
        else if (k == "Ns") m->values.roughness = std::pow(2.0f / (std::max(line.number(0), 0.0f) + 2.0f), 0.25f);
        else if (k == "Ni") m->values.ior = line.number(0);
        else if (k == "d") dissolve = unit(line.number(line.words.size() - 1));  // after -halo
        else if (k == "Tr") dissolve = unit(1.0f - line.number(0));
        else if (k == "Tf") filter = line.color();
        else if (k == "illum") illumination = static_cast<int>(line.number(0));
        else if (k == "Pr") m->values.roughness = unit(line.number(0));
        else if (k == "Pm") m->values.metallic = unit(line.number(0));
        else if (k == "map_Kd") m->base_color_map = map();
        else if (k == "map_Ke") m->emission_map = map();
        else if (k == "map_Pr") m->roughness_map = map();
        else if (k == "map_Pm") m->metallic_map = map();
        else if (k == "map_d") m->opacity_map = map();
        else if (k == "norm" || k == "map_Bump" || k == "map_bump" || k == "bump") {
            (k == "norm" ? m->normal_map : m->bump_map) = map();
            const auto option = std::find(line.words.begin(), line.words.end(), "-bm");
            if (option != line.words.end())
                m->values.normal_strength = std::max(line.number(static_cast<std::size_t>(option - line.words.begin()) + 1), 0.0f);
        }
    }
    finish();
}

using Corner = std::array<std::int64_t, 3>;  // position, uv, normal; -1 for none

struct Part {
    std::map<Corner, std::uint32_t> corners;
    scene::Mesh mesh;
    bool has_normals = true, has_uvs = false;
};

}  // namespace

ObjFile load_obj(const std::string& path) {
    ObjFile out;
    std::vector<Vec3> positions, normals;
    std::vector<Vec2> uvs;
    std::vector<std::string> names;
    std::vector<Part> parts;
    std::string material;
    Lines line(path);

    // Indices count from one, or, if negative, back from the latest element.
    const auto index = [&](const char*& p, const char* end, std::size_t count) -> std::int64_t {
        std::int64_t i = 0;
        const auto [after, error] = std::from_chars(p, end, i);
        if (error != std::errc{}) line.fail("malformed face");
        p = after;
        const auto size = static_cast<std::int64_t>(count);
        if (i == 0 || i > size || i < -size) line.fail("face index out of range");
        return i > 0 ? i - 1 : size + i;
    };
    const auto corner = [&](const std::string& word) {  // v, v/vt, v//vn or v/vt/vn
        const char *p = word.data(), *end = p + word.size();
        Corner c{index(p, end, positions.size()), -1, -1};
        if (p < end && *p == '/') {
            ++p;
            if (p < end && *p != '/') c[1] = index(p, end, uvs.size());
            if (p < end && *p == '/') c[2] = index(++p, end, normals.size());
        }
        if (p != end) line.fail("malformed face");
        return c;
    };
    const auto vertex = [&](Part& part, const Corner& c) {
        const auto [it, inserted] = part.corners.try_emplace(c, static_cast<std::uint32_t>(part.mesh.positions.size()));
        if (inserted) {
            part.mesh.positions.push_back(positions[static_cast<std::size_t>(c[0])]);
            part.mesh.uvs.push_back(c[1] < 0 ? Vec2{0, 0} : uvs[static_cast<std::size_t>(c[1])]);
            const Vec3 n = c[2] < 0 ? vec3(0.0f) : normals[static_cast<std::size_t>(c[2])];
            const float size = length(n);
            part.has_normals &= size > 0.0f && std::isfinite(size);
            part.mesh.normals.push_back(part.has_normals ? n / size : n);
            part.has_uvs |= c[1] >= 0;
        }
        return it->second;
    };

    while (line.next()) {
        const std::string& k = line.keyword;
        if (k == "v") positions.push_back(line.triple());
        else if (k == "vn") normals.push_back(line.triple());
        else if (k == "vt") uvs.push_back({line.number(0), line.words.size() > 1 ? line.number(1) : 0.0f});
        else if (k == "usemtl") material = line.rest;
        else if (k == "mtllib") load_mtl(beside(path, line.rest), out.materials);
        else if (k == "f") {
            if (line.words.size() < 3) line.fail("a face needs three corners");
            const auto known = std::find(names.begin(), names.end(), material);
            const auto at = static_cast<std::size_t>(known - names.begin());
            if (known == names.end()) {
                names.push_back(material);
                parts.emplace_back();
            }
            Part& part = parts[at];
            std::vector<std::uint32_t> fan;
            for (const std::string& word : line.words) fan.push_back(vertex(part, corner(word)));
            for (std::size_t i = 2; i < fan.size(); ++i)
                part.mesh.indices.insert(part.mesh.indices.end(), {fan[0], fan[i - 1], fan[i]});
        }
    }
    if (parts.empty()) throw std::runtime_error(path + ": no faces");
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (!parts[i].has_normals) parts[i].mesh.normals.clear();
        if (!parts[i].has_uvs) parts[i].mesh.uvs.clear();
        out.parts.push_back({names[i], std::move(parts[i].mesh)});
    }
    return out;
}

}  // namespace sora::io
