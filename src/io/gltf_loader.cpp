#include "io/gltf_loader.hpp"
#include "core/asset_cache.hpp"
#include "core/builtin_scenes.hpp"
#include "io/io.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace sora::io {

using scene::operator*;

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("glTF: " + what); }

// ---- JSON -------------------------------------------------------------------------------------

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Json> items;        // of an array, or the values of an object
    std::vector<std::string> keys;  // of an object, one per value

    const Json* find(std::string_view key) const {
        for (std::size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == key) return &items[i];
        return nullptr;
    }
    // The array under `key`, empty if there is none.
    const std::vector<Json>& list(std::string_view key) const {
        static const std::vector<Json> none;
        const Json* v = find(key);
        if (!v) return none;
        if (v->type != Type::Array) fail(std::string(key) + " must be an array");
        return v->items;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : p_(text.data()), end_(text.data() + text.size()) {}

    Json document() {
        Json root = value(0);
        space();
        if (p_ != end_) fail("data after the JSON document");
        return root;
    }

private:
    void space() {
        while (p_ != end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool take(char c) {
        space();
        if (p_ == end_ || *p_ != c) return false;
        ++p_;
        return true;
    }
    void expect(char c) {
        if (!take(c)) fail(std::string("malformed JSON, expected '") + c + "'");
    }
    bool word(std::string_view w) {
        if (static_cast<std::size_t>(end_ - p_) < w.size() || std::string_view(p_, w.size()) != w) return false;
        p_ += w.size();
        return true;
    }

    Json value(int depth) {
        if (depth > 64) fail("JSON nested too deeply");
        space();
        if (p_ == end_) fail("JSON ends early");
        Json v;
        if (take('{')) {
            v.type = Json::Type::Object;
            if (take('}')) return v;
            do {
                v.keys.push_back(string());
                expect(':');
                v.items.push_back(value(depth + 1));
            } while (take(','));
            expect('}');
        } else if (take('[')) {
            v.type = Json::Type::Array;
            if (take(']')) return v;
            do v.items.push_back(value(depth + 1));
            while (take(','));
            expect(']');
        } else if (*p_ == '"') {
            v.type = Json::Type::String;
            v.string = string();
        } else if (word("true")) {
            v.type = Json::Type::Bool;
            v.boolean = true;
        } else if (word("false")) {
            v.type = Json::Type::Bool;
        } else if (!word("null")) {
            v.type = Json::Type::Number;
            const auto [next, error] = std::from_chars(p_, end_, v.number);
            if (error != std::errc{} || !std::isfinite(v.number)) fail("malformed JSON number");
            p_ = next;
        }
        return v;
    }

    unsigned hex4() {
        unsigned code = 0;
        if (end_ - p_ < 4 || std::from_chars(p_, p_ + 4, code, 16).ptr != p_ + 4) fail("malformed \\u escape");
        p_ += 4;
        return code;
    }
    static void utf8(std::string& out, unsigned c) {
        const auto put = [&](unsigned byte) { out += static_cast<char>(byte); };
        if (c < 0x80) {
            put(c);
        } else if (c < 0x800) {
            put(0xc0 | c >> 6);
            put(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            put(0xe0 | c >> 12);
            put(0x80 | (c >> 6 & 0x3f));
            put(0x80 | (c & 0x3f));
        } else {
            put(0xf0 | c >> 18);
            put(0x80 | (c >> 12 & 0x3f));
            put(0x80 | (c >> 6 & 0x3f));
            put(0x80 | (c & 0x3f));
        }
    }
    std::string string() {
        expect('"');
        std::string out;
        while (p_ != end_ && *p_ != '"') {
            char c = *p_++;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ == end_) break;
            c = *p_++;
            if (c == 'n') out += '\n';
            else if (c == 't') out += '\t';
            else if (c == 'r') out += '\r';
            else if (c == 'b') out += '\b';
            else if (c == 'f') out += '\f';
            else if (c == '"' || c == '\\' || c == '/') out += c;
            else if (c == 'u') {
                unsigned code = hex4();
                if (code >= 0xd800 && code < 0xdc00 && word("\\u")) code = 0x10000 + ((code - 0xd800) << 10) + (hex4() - 0xdc00);
                utf8(out, code);
            } else fail("unknown JSON escape");
        }
        if (p_ == end_) fail("unterminated JSON string");
        ++p_;
        return out;
    }

    const char* p_;
    const char* end_;
};

double number_or(const Json& object, std::string_view key, double fallback) {
    const Json* v = object.find(key);
    if (!v) return fallback;
    if (v->type != Json::Type::Number) fail(std::string(key) + " must be a number");
    return v->number;
}

std::uint64_t to_index(const Json& v, const char* what) {
    if (v.type != Json::Type::Number || v.number < 0 || v.number > 4294967295.0 || v.number != std::floor(v.number))
        fail(std::string(what) + " must be a non-negative integer");
    return static_cast<std::uint64_t>(v.number);
}

std::uint64_t integer_or(const Json& object, std::string_view key, std::uint64_t fallback) {
    const Json* v = object.find(key);
    return v ? to_index(*v, std::string(key).c_str()) : fallback;
}

// An index into a table of `size` entries, if `key` is present.
std::optional<std::size_t> reference(const Json& object, std::string_view key, std::size_t size) {
    const Json* v = object.find(key);
    if (!v) return std::nullopt;
    const std::uint64_t i = to_index(*v, std::string(key).c_str());
    if (i >= size) fail(std::string(key) + " is out of range");
    return static_cast<std::size_t>(i);
}

std::vector<float> floats(const Json& object, std::string_view key, std::size_t count, std::vector<float> fallback) {
    if (!object.find(key)) return fallback;
    const auto& items = object.list(key);
    if (items.size() != count) fail(std::string(key) + " has the wrong length");
    std::vector<float> out;
    for (const Json& v : items) {
        if (v.type != Json::Type::Number) fail(std::string(key) + " must hold numbers");
        out.push_back(static_cast<float>(v.number));
    }
    return out;
}

// ---- Buffers and accessors --------------------------------------------------------------------

using Bytes = std::vector<std::uint8_t>;

Bytes read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) fail("cannot read " + path.string());
    const std::streamoff size = file.tellg();
    if (size < 0) fail("cannot read " + path.string());
    Bytes data(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()), size);
    if (!file) fail("cannot read " + path.string());
    return data;
}

Bytes base64(std::string_view text) {
    Bytes out;
    std::uint32_t bits = 0;
    int count = 0;
    for (char c : text) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+') v = 62;
        else if (c == '/') v = 63;
        else if (c == '=') break;
        else fail("invalid base64");
        bits = bits << 6 | static_cast<std::uint32_t>(v);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out.push_back(static_cast<std::uint8_t>(bits >> count));
        }
    }
    return out;
}

std::string percent_decode(std::string_view uri) {
    std::string out;
    for (std::size_t i = 0; i < uri.size(); ++i) {
        unsigned code = 0;
        if (uri[i] == '%' && i + 2 < uri.size() &&
            std::from_chars(uri.data() + i + 1, uri.data() + i + 3, code, 16).ptr == uri.data() + i + 3) {
            out += static_cast<char>(code);
            i += 2;
        } else {
            out += uri[i];
        }
    }
    return out;
}

// The file that a "uri" other than a data URI stands for.
std::filesystem::path uri_path(const std::string& uri, const std::filesystem::path& directory) {
    // A model file must not make the renderer read files elsewhere.
    const std::filesystem::path relative = percent_decode(uri);
    if (relative.is_absolute() || std::find(relative.begin(), relative.end(), "..") != relative.end())
        fail("uri must stay below the directory of the file: " + uri);
    return directory / relative;
}

// The bytes behind the "uri" of a buffer or an image.
Bytes read_uri(const std::string& uri, const std::filesystem::path& directory) {
    if (uri.starts_with("data:")) {
        const auto comma = uri.find(',');
        if (comma == std::string::npos || uri.substr(0, comma).find(";base64") == std::string::npos)
            fail("only base64 data URIs are supported");
        return base64(std::string_view(uri).substr(comma + 1));
    }
    return read_file(uri_path(uri, directory));
}

std::vector<Bytes> load_buffers(const Json& root, const std::filesystem::path& directory, std::optional<Bytes> bin) {
    std::vector<Bytes> buffers;
    for (const Json& b : root.list("buffers")) {
        const Json* uri = b.find("uri");
        Bytes data;
        if (!uri) {
            if (!buffers.empty() || !bin) fail("a buffer without uri needs the binary chunk of a .glb");
            data = std::move(*bin);
        } else {
            data = read_uri(uri->string, directory);
        }
        if (data.size() < integer_or(b, "byteLength", 0)) fail("buffer is shorter than its byteLength");
        buffers.push_back(std::move(data));
    }
    return buffers;
}

struct Accessor {
    const std::uint8_t* data = nullptr;  // null: all zeros, but for the sparse ones
    std::size_t count = 0, components = 0, stride = 0;
    std::uint32_t type = 0;  // componentType
    bool normalized = false;
    // Elements that stand in for those of `data`.
    std::size_t sparse_count = 0;
    const std::uint8_t *sparse_indices = nullptr, *sparse_values = nullptr;
    std::uint32_t sparse_type = 0;

    static std::size_t size_of(std::uint32_t type) {
        if (type == 5120 || type == 5121) return 1;
        if (type == 5122 || type == 5123) return 2;
        if (type == 5125 || type == 5126) return 4;
        fail("unknown componentType " + std::to_string(type));
    }
    template <class T>
    static T load(const std::uint8_t* p) {
        T v;
        std::memcpy(&v, p, sizeof v);  // glTF is little-endian, as is every host of this program
        return v;
    }
    double at(std::size_t element, std::size_t component) const {
        return data ? value(data + element * stride + component * size_of(type)) : 0;
    }
    std::size_t sparse_index(std::size_t k) const {
        const std::uint8_t* p = sparse_indices + k * size_of(sparse_type);
        return sparse_type == 5121 ? load<std::uint8_t>(p) : sparse_type == 5123 ? load<std::uint16_t>(p) : load<std::uint32_t>(p);
    }
    float sparse_value(std::size_t k, std::size_t component) const {
        return finite(value(sparse_values + (k * components + component) * size_of(type)));
    }
    static float finite(double value) {
        const float v = static_cast<float>(value);
        if (!std::isfinite(v)) fail("non-finite value in an accessor");
        return v;
    }
    double value(const std::uint8_t* p) const {
        const auto scaled = [&](double v, double max) { return normalized ? std::max(v / max, -1.0) : v; };
        switch (type) {
            case 5120: return scaled(load<std::int8_t>(p), 127);
            case 5121: return scaled(load<std::uint8_t>(p), 255);
            case 5122: return scaled(load<std::int16_t>(p), 32767);
            case 5123: return scaled(load<std::uint16_t>(p), 65535);
            case 5125: return load<std::uint32_t>(p);
            default: return static_cast<double>(load<float>(p));
        }
    }
    std::vector<float> to_floats() const {
        std::vector<float> out(count * components);
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t k = 0; k < components; ++k) out[i * components + k] = finite(at(i, k));
        for (std::size_t s = 0; s < sparse_count; ++s)
            if (const std::size_t i = sparse_index(s); i < count)
                for (std::size_t k = 0; k < components; ++k) out[i * components + k] = sparse_value(s, k);
        return out;
    }
};

class Document {
public:
    Json root;
    std::vector<Bytes> buffers;
    std::filesystem::path directory;  // of the file

    // The bytes of the buffer view that `object` names.
    std::span<const std::uint8_t> view(const Json& object) const {
        const auto& views = root.list("bufferViews");
        const auto index = reference(object, "bufferView", views.size());
        if (!index) fail("neither uri nor bufferView");
        const auto buffer = reference(views[*index], "buffer", buffers.size());
        if (!buffer) fail("bufferView without buffer");
        const std::uint64_t offset = integer_or(views[*index], "byteOffset", 0), length = integer_or(views[*index], "byteLength", 0);
        if (offset + length > buffers[*buffer].size()) fail("bufferView out of bounds");
        return std::span(buffers[*buffer]).subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(length));
    }

    // `count` elements of `size` bytes that lie side by side in the buffer view that `object` names.
    const std::uint8_t* packed(const Json& object, std::size_t count, std::size_t size) const {
        const std::span<const std::uint8_t> bytes = view(object);
        const std::uint64_t offset = integer_or(object, "byteOffset", 0);
        if (offset + std::uint64_t{count} * size > bytes.size()) fail("accessor out of bounds");
        return bytes.data() + offset;
    }

    // The accessor named by object[key], which must have `components` per element and, if given, `count` of those.
    // Nothing has been read or set aside for its elements yet. Whoever does not need the zeros of one without a buffer view
    // says so by `zeros`.
    Accessor accessor(const Json& object, std::string_view key, std::size_t components,
                      std::optional<std::size_t> count = {}, bool zeros = true) {
        const auto& accessors = root.list("accessors");
        const auto index = reference(object, key, accessors.size());
        if (!index) fail(std::string(key) + " is missing");
        const Json& a = accessors[*index];
        static constexpr std::pair<std::string_view, std::size_t> kTypes[] = {
            {"SCALAR", 1}, {"VEC2", 2}, {"VEC3", 3}, {"VEC4", 4}, {"MAT4", 16}};
        Accessor out;
        const Json* type = a.find("type");
        for (const auto& [name, n] : kTypes)
            if (type && type->string == name) out.components = n;
        if (out.components != components) fail(std::string(key) + " has the wrong accessor type");
        out.type = static_cast<std::uint32_t>(integer_or(a, "componentType", 0));
        out.count = static_cast<std::size_t>(integer_or(a, "count", 0));
        if (count && out.count != *count) fail(std::string(key) + " has the wrong number of elements");
        const Json* normalized = a.find("normalized");
        out.normalized = normalized && normalized->boolean;
        const std::size_t element = components * Accessor::size_of(out.type);
        if (const Json* sparse = a.find("sparse")) {
            const Json *indices = sparse->find("indices"), *values = sparse->find("values");
            if (!indices || !values) fail("incomplete sparse accessor");
            out.sparse_count = static_cast<std::size_t>(integer_or(*sparse, "count", 0));
            if (out.sparse_count > out.count) fail("a sparse accessor replaces more elements than it has");
            out.sparse_type = static_cast<std::uint32_t>(integer_or(*indices, "componentType", 0));
            if (out.sparse_type != 5121 && out.sparse_type != 5123 && out.sparse_type != 5125) fail("invalid type of sparse indices");
            out.sparse_indices = packed(*indices, out.sparse_count, Accessor::size_of(out.sparse_type));
            out.sparse_values = packed(*values, out.sparse_count, element);
            for (std::size_t k = 0; k < out.sparse_count; ++k)
                if (out.sparse_index(k) >= out.count) fail("sparse index out of range");
        }
        out.stride = element;
        const auto& views = root.list("bufferViews");
        const auto view_index = reference(a, "bufferView", views.size());
        if (!view_index) {
            // No bytes in the file stand behind these zeros, so nothing but this limits what they take in memory.
            const std::uint64_t bytes = std::uint64_t{out.count} * components * sizeof(float);
            if (zeros && bytes > zeros_left_) fail("accessors without bufferView are too large");
            if (zeros) zeros_left_ -= bytes;
            return out;
        }
        const Json& view = views[*view_index];
        const auto buffer = reference(view, "buffer", buffers.size());
        if (!buffer) fail("bufferView without buffer");
        const std::uint64_t view_offset = integer_or(view, "byteOffset", 0);
        const std::uint64_t view_length = integer_or(view, "byteLength", 0);
        const std::uint64_t offset = integer_or(a, "byteOffset", 0);
        out.stride = static_cast<std::size_t>(integer_or(view, "byteStride", element));
        if (out.stride < element || out.stride > 4096) fail("invalid byteStride");
        // All factors are below 2^32 (stride below 2^13), so none of these sums can wrap.
        if (view_offset + view_length > buffers[*buffer].size()) fail("bufferView out of bounds");
        if (out.count > 0 && offset + std::uint64_t{out.stride} * (out.count - 1) + element > view_length)
            fail("accessor out of bounds");
        out.data = buffers[*buffer].data() + view_offset + offset;
        return out;
    }

private:
    std::uint64_t zeros_left_ = 64u << 20;  // bytes, for all accessors without bufferView together
};

// The extensions that the loader reads.
constexpr std::string_view kExtensions[] = {
    "KHR_animation_pointer", "KHR_lights_punctual",        "KHR_materials_clearcoat", "KHR_materials_emissive_strength",
    "KHR_materials_ior",     "KHR_materials_sheen",        "KHR_materials_transmission", "KHR_materials_unlit",
    "KHR_node_visibility",
    "KHR_texture_transform"};
bool supported(const Json& extension) {
    return std::find(std::begin(kExtensions), std::end(kExtensions), extension.string) != std::end(kExtensions);
}

// What an extension says about `object`; empty if there is nothing.
const Json& extension(const Json& object, std::string_view name) {
    static const Json none;
    const Json* all = object.find("extensions");
    const Json* found = all ? all->find(name) : nullptr;
    return found ? *found : none;
}

Document open_document(const std::string& path) {
    Bytes file = read_file(path);
    Document doc;
    std::optional<Bytes> bin;
    std::string_view json(reinterpret_cast<const char*>(file.data()), file.size());
    if (json.starts_with("glTF")) {
        const auto u32 = [&](std::size_t at) {
            if (at + 4 > file.size()) fail("truncated .glb");
            return Accessor::load<std::uint32_t>(file.data() + at);
        };
        if (u32(4) != 2) fail("only version 2 is supported");
        std::string_view text;
        for (std::size_t at = 12; at + 8 <= file.size();) {
            const std::size_t length = u32(at), type = u32(at + 4);
            if (length > file.size() - at - 8) fail("truncated .glb chunk");
            if (type == 0x4e4f534au) text = json.substr(at + 8, length);
            else if (type == 0x004e4942u && !bin)
                bin.emplace(file.begin() + static_cast<std::ptrdiff_t>(at + 8),
                            file.begin() + static_cast<std::ptrdiff_t>(at + 8 + length));
            at += 8 + length;
        }
        if (text.empty()) fail(".glb without a JSON chunk");
        json = text;
    }
    doc.root = JsonParser(json).document();
    const Json* asset = doc.root.find("asset");
    const Json* version = asset ? asset->find("version") : nullptr;
    if (!version || !version->string.starts_with("2.")) fail("asset.version 2.x expected");
    for (const Json& e : doc.root.list("extensionsRequired"))
        if (!supported(e)) fail("required extension is not supported: " + e.string);
    doc.directory = std::filesystem::path(path).parent_path();
    doc.buffers = load_buffers(doc.root, doc.directory, std::move(bin));
    return doc;
}

// ---- Scene ------------------------------------------------------------------------------------

std::vector<Vec3> to_vec3(const std::vector<float>& f) {
    std::vector<Vec3> out(f.size() / 3);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = vec3(f[i * 3], f[i * 3 + 1], f[i * 3 + 2]);
    return out;
}

// A column-major 4 x 4 matrix; the last row of an affine one is not stored.
Affine to_matrix(const float* m) {
    return {vec3(m[0], m[1], m[2]), vec3(m[4], m[5], m[6]), vec3(m[8], m[9], m[10]), vec3(m[12], m[13], m[14])};
}

void load_nodes(const Json& root, anim::Skeleton& skeleton) {
    const auto& nodes = root.list("nodes");
    skeleton.joints.resize(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Json& n = nodes[i];
        anim::Joint& joint = skeleton.joints[i];
        if (n.find("matrix")) {
            joint.rest_matrix = to_matrix(floats(n, "matrix", 16, {}).data());
            joint.has_matrix = true;
        }
        const auto t = floats(n, "translation", 3, {0, 0, 0});
        const auto r = floats(n, "rotation", 4, {0, 0, 0, 1});
        const auto s = floats(n, "scale", 3, {1, 1, 1});
        joint.rest = {vec3(t[0], t[1], t[2]), {r[0], r[1], r[2], r[3]}, vec3(s[0], s[1], s[2])};
        for (const Json& child : n.list("children")) {
            const std::uint64_t c = to_index(child, "children");
            if (c >= nodes.size() || skeleton.joints[c].parent >= 0) fail("invalid node hierarchy");
            skeleton.joints[c].parent = static_cast<std::int32_t>(i);
        }
    }
}

void warn_once(std::vector<std::string>& warnings, const std::string& what) {
    if (std::find(warnings.begin(), warnings.end(), what) == warnings.end()) warnings.push_back(what);
}

// The node whose visibility a JSON pointer of KHR_animation_pointer names, if that is what it names.
std::optional<std::uint32_t> visibility_target(std::string_view pointer, std::size_t node_count) {
    constexpr std::string_view kBefore = "/nodes/", kAfter = "/extensions/KHR_node_visibility/visible";
    if (!pointer.starts_with(kBefore) || !pointer.ends_with(kAfter) || pointer.size() <= kBefore.size() + kAfter.size()) return {};
    pointer.remove_prefix(kBefore.size());
    pointer.remove_suffix(kAfter.size());
    std::uint32_t node = 0;
    const auto [end, error] = std::from_chars(pointer.data(), pointer.data() + pointer.size(), node);
    if (error != std::errc{} || end != pointer.data() + pointer.size() || node >= node_count)
        fail("an animation of the visibility of no node");
    return node;
}

// Where in `data` the keys for a pointer to a property of a material go, and how many numbers it has; null for all others.
std::pair<std::optional<anim::Track>*, std::size_t> material_target(std::string_view pointer, std::size_t material_count,
                                                                    GltfData& data) {
    constexpr std::string_view kBefore = "/materials/";
    if (!pointer.starts_with(kBefore)) return {};
    pointer.remove_prefix(kBefore.size());
    const std::string_view number = pointer.substr(0, pointer.find('/')), property = pointer.substr(number.size());
    std::uint32_t index = 0;
    const auto [end, error] = std::from_chars(number.data(), number.data() + number.size(), index);
    std::optional<anim::Track> GltfMaterialTracks::*track = nullptr;
    std::size_t width = 0;
    if (property == "/pbrMetallicRoughness/baseColorFactor") track = &GltfMaterialTracks::color, width = 4;
    else if (property == "/emissiveFactor") track = &GltfMaterialTracks::emissive, width = 3;
    else if (property == "/extensions/KHR_materials_emissive_strength/emissiveStrength") track = &GltfMaterialTracks::strength, width = 1;
    else return {};
    if (error != std::errc{} || end != number.data() + number.size() || index >= material_count) fail("an animation of no material");
    auto found = std::find_if(data.materials.begin(), data.materials.end(), [&](const auto& t) { return t.material == index; });
    if (found == data.materials.end()) {
        data.materials.push_back({});
        found = data.materials.end() - 1;
        found->material = index;
    }
    return {&((*found).*track), width};
}

void load_animation(Document& doc, GltfData& data) {
    anim::Skeleton& skeleton = data.skeleton;
    std::vector<std::string>& warnings = data.warnings;
    const auto& animations = doc.root.list("animations");
    if (animations.empty()) return;
    if (animations.size() > 1) warnings.push_back("only the first of " + std::to_string(animations.size()) +
                                                  " animations is played");
    const Json& animation = animations.front();
    const auto& samplers = animation.list("samplers");
    for (const Json& channel : animation.list("channels")) {
        const Json* target = channel.find("target");
        const auto sampler = reference(channel, "sampler", samplers.size());
        if (!target || !sampler) fail("incomplete animation channel");
        const Json& s = samplers[*sampler];
        anim::Interpolation interpolation = anim::Interpolation::Linear;
        if (const Json* mode = s.find("interpolation")) {
            if (mode->string == "STEP") interpolation = anim::Interpolation::Step;
            else if (mode->string == "CUBICSPLINE") interpolation = anim::Interpolation::CubicSpline;
            else if (mode->string != "LINEAR") fail("unknown interpolation " + mode->string);
        }
        const std::size_t per_key = interpolation == anim::Interpolation::CubicSpline ? 3 : 1;
        // The file does not say how many elements of `components` numbers belong to a key.
        const auto track = [&](std::uint32_t of_node, std::size_t components) {
            GltfTrack t{of_node, {interpolation, 1, doc.accessor(s, "input", 1).to_floats(), doc.accessor(s, "output", components).to_floats()}};
            t.track.width = t.track.times.empty() ? 0 : t.track.values.size() / (t.track.times.size() * per_key);
            anim::validate(t.track);
            return t;
        };
        const Json* path = target->find("path");
        if (path && path->string == "pointer") {
            const Json* pointer = extension(*target, "KHR_animation_pointer").find("pointer");
            const std::string name = pointer ? pointer->string : "";
            if (const auto [keys, width] = material_target(name, doc.root.list("materials").size(), data); keys) {
                *keys = track(0, width).track;
                if ((*keys)->width != width) fail("the keys for " + name + " have the wrong size");
                continue;
            }
            const auto hidden_node = visibility_target(name, skeleton.joints.size());
            if (!hidden_node) {
                warn_once(warnings, "KHR_animation_pointer: only the visibility of nodes and the base color, alpha and emission of "
                                    "materials are animated, not " + name);
                continue;
            }
            GltfTrack t = track(*hidden_node, 1);
            if (t.track.width != 1 || interpolation == anim::Interpolation::CubicSpline)
                fail("the visibility of a node is one value per key");
            t.track.interpolation = anim::Interpolation::Step;  // nothing else is allowed
            data.visibility.push_back(std::move(t));
            continue;
        }
        const auto node = reference(*target, "node", skeleton.joints.size());
        if (!node || !path) continue;
        if (path->string == "weights") {
            data.weights.push_back(track(static_cast<std::uint32_t>(*node), 1));
            continue;
        }
        anim::AnimationChannel c;
        c.interpolation = interpolation;
        c.joint = static_cast<std::uint32_t>(*node);
        if (path->string == "translation") c.path = anim::Path::Translation;
        else if (path->string == "rotation") c.path = anim::Path::Rotation;
        else if (path->string == "scale") c.path = anim::Path::Scale;
        else continue;
        if (skeleton.joints[*node].has_matrix) fail("a node with a matrix cannot be animated");
        c.times = doc.accessor(s, "input", 1).to_floats();
        c.values =
            doc.accessor(s, "output", c.path == anim::Path::Rotation ? 4 : 3, c.times.size() * per_key).to_floats();
        skeleton.channels.push_back(std::move(c));
    }
}

// The texture coordinates that a material uses: a set of the mesh, and what KHR_texture_transform makes of it.
struct Coordinates {
    std::size_t set = 0;
    Vec2 offset{0, 0}, scale{1, 1};
    float rotation = 0;
    friend bool operator==(const Coordinates& a, const Coordinates& b) {
        return a.set == b.set && a.offset.x == b.offset.x && a.offset.y == b.offset.y && a.scale.x == b.scale.x &&
               a.scale.y == b.scale.y && a.rotation == b.rotation;
    }

    // From the coordinates of the file, in which v goes down, to those of the scene, in which it goes up.
    Vec2 apply(float u, float v) const {
        // The text of the extension and all programs that read it turn counter-clockwise as seen on the image. The matrix
        // in its sample code turns the other way.
        if (rotation != 0.0f) {
            const float c = std::cos(rotation), s = std::sin(rotation), x = u * scale.x, y = v * scale.y;
            return vec2(c * x + s * y + offset.x, 1.0f - (c * y - s * x + offset.y));
        }
        return vec2(u * scale.x + offset.x, 1.0f - (v * scale.y + offset.y));
    }
};

Coordinates load_coordinates(const Json& texture_info) {
    const Json& t = extension(texture_info, "KHR_texture_transform");
    const auto offset = floats(t, "offset", 2, {0, 0}), scale = floats(t, "scale", 2, {1, 1});
    Coordinates c;
    c.set = static_cast<std::size_t>(integer_or(t, "texCoord", integer_or(texture_info, "texCoord", 0)));
    c.offset = vec2(offset[0], offset[1]);
    c.scale = vec2(scale[0], scale[1]);
    c.rotation = static_cast<float>(number_or(t, "rotation", 0.0));
    return c;
}

// The textures of a file as the scene gets them: one for each image and way to read it.
class Textures {
public:
    Textures(const Document& doc, scene::SceneSession& session, scene::SceneDelta& delta, std::vector<std::string>& warnings)
        : doc_(&doc), session_(&session), delta_(&delta), warnings_(&warnings) {}

    enum class Read { Color, OpaqueColor, Data };  // sRGB, the same without its alpha, plain numbers

    // The texture that object[key] refers to, or kNoTexture. All textures of a material share `uv`; the first one decides.
    std::uint32_t texture(const Json& object, std::string_view key, Read read, std::optional<Coordinates>& uv) {
        const Json* info = object.find(key);
        if (!info) return kNoTexture;
        const auto& textures = doc_->root.list("textures");
        const auto index = reference(*info, "index", textures.size());
        if (!index) fail(std::string(key) + " without index");
        const Json& t = textures[*index];
        const auto image = reference(t, "source", doc_->root.list("images").size());
        if (!image) {
            warn(std::string(key) + ": a texture without a PNG or JPEG image is not supported");
            return kNoTexture;
        }
        if (!can_decode_images()) {
            warn("images are only supported on macOS, textures are left out");
            return kNoTexture;
        }
        const Coordinates coordinates = load_coordinates(*info);
        if (!(uv.value_or(coordinates) == coordinates))
            warn("the textures of a material must share their texture coordinates, only one set is used");
        if (!uv) uv = coordinates;
        const auto& samplers = doc_->root.list("samplers");
        if (const auto s = reference(t, "sampler", samplers.size()))
            for (const char* wrap : {"wrapS", "wrapT"})
                if (integer_or(samplers[*s], wrap, 10497) != 10497) warn("textures always repeat, other wrap modes are not supported");

        const auto [it, inserted] = known_.try_emplace({*image, read}, kNoTexture);
        if (inserted) {
            const auto handle = session_->reserve_texture();
            delta_->share_texture(handle, load(*image, read));
            it->second = handle.index;
        }
        return it->second;
    }

private:
    void warn(const std::string& what) { warn_once(*warnings_, what); }
    // An image in a file of its own is shared by the renders of a process; one inside the glTF file is not.
    std::shared_ptr<const scene::TextureDesc> load(std::size_t index, Read read) const {
        const Json& image = doc_->root.list("images")[index];
        const Json* uri = image.find("uri");
        if (uri && !uri->string.starts_with("data:")) {
            const std::filesystem::path path = uri_path(uri->string, doc_->directory);
            return scene::cached_image(path.string(), "gltf " + std::to_string(static_cast<int>(read)),
                                       [&] { return decode(read_file(path), index, read); });
        }
        Bytes file;
        std::span<const std::uint8_t> bytes;
        if (uri) bytes = file = read_uri(uri->string, doc_->directory);
        else bytes = doc_->view(image);
        return std::make_shared<const scene::TextureDesc>(decode(bytes, index, read));
    }
    static scene::TextureDesc decode(std::span<const std::uint8_t> bytes, std::size_t index, Read read) {
        scene::TextureDesc t = decode_image(bytes, read != Read::Data, "glTF image " + std::to_string(index));
        if (read == Read::OpaqueColor) {
            for (auto* channels : {&t.srgb8, &t.unorm8})
                for (std::size_t i = 3; i < channels->size(); i += 4) (*channels)[i] = 255;
            for (std::size_t i = 3; i < t.linear.size(); i += 4) t.linear[i] = 1.0f;
        }
        return t;
    }

    const Document* doc_;
    scene::SceneSession* session_;
    scene::SceneDelta* delta_;
    std::vector<std::string>* warnings_;
    std::map<std::pair<std::size_t, Read>, std::uint32_t> known_;
};

struct GltfMaterial {
    scene::MaterialDesc values;
    Coordinates uv;
};

// Clear coats, glass and cloth, in terms of a material that has most of it already.
void load_layers(const Json& m, scene::MaterialDesc& out, std::vector<std::string>& warnings) {
    const auto unit = [](double v) { return static_cast<float>(std::clamp(v, 0.0, 1.0)); };
    const auto without = [&](const Json& e, std::initializer_list<const char*> keys) {
        for (const char* key : keys)
            if (e.find(key)) warn_once(warnings, std::string(key) + " is not supported, only its factor is used");
    };
    const Json& coat = extension(m, "KHR_materials_clearcoat");
    if (const float share = unit(number_or(coat, "clearcoatFactor", 0.0)); share > 0.0f) {
        out.clearcoat = share;
        out.clearcoat_roughness = unit(number_or(coat, "clearcoatRoughnessFactor", 0.0));
        without(coat, {"clearcoatTexture", "clearcoatRoughnessTexture"});
        if (coat.find("clearcoatNormalTexture")) warn_once(warnings, "clearcoatNormalTexture is not supported, the coat follows the surface");
    }

    const Json& glass = extension(m, "KHR_materials_transmission");
    const Json* pbr = m.find("pbrMetallicRoughness");
    const bool mapped = pbr && pbr->find("metallicRoughnessTexture");
    // Metals let nothing through. With an image, the factor only says how much metal there may be: it is one by default, also
    // for windows, and glass is what the file asks for here.
    if (const float share = unit(number_or(glass, "transmissionFactor", 0.0)) * (mapped ? 1.0f : 1.0f - out.metallic); share > 0.0f) {
        out.transmission = share;
        out.transmission_roughness = out.roughness;
        // The surface of a thin sheet, unless another extension gives it an inside.
        out.thin = number_or(extension(m, "KHR_materials_volume"), "thicknessFactor", 0.0) > 0.0 ? 0u : 1u;
        without(glass, {"transmissionTexture"});
        if (mapped)
            warn_once(warnings, "metallicRoughnessTexture does not reach glass, which has the roughness of the factor and no metal in it");
    }

    const Json& cloth = extension(m, "KHR_materials_sheen");
    const auto color = floats(cloth, "sheenColorFactor", 3, {0, 0, 0});
    const Vec3 tint = vec3(unit(static_cast<double>(color[0])), unit(static_cast<double>(color[1])), unit(static_cast<double>(color[2])));
    if (!is_black(tint)) {
        // There is one lobe here, white and with the shape of a rim. It gets as much light in all as the one of the
        // extension reflects with this roughness: 2 r + 1.5 r^2 is that ratio, to 0.03 for r up to 0.4, where it reaches the most
        // that the lobe can do.
        const double r = std::clamp(number_or(cloth, "sheenRoughnessFactor", 0.0), 0.0, 1.0);
        out.sheen = unit(static_cast<double>(luminance(tint)) * std::min(2.0 * r + 1.5 * r * r, 1.0));
        if (tint.x != tint.y || tint.y != tint.z) warn_once(warnings, "sheenColorFactor: sheen is white, only its brightness is used");
        without(cloth, {"sheenColorTexture", "sheenRoughnessTexture"});
    }
}

// `tracks` is what the animation does to the material, or null. It gets the values of the file that go with its keys.
GltfMaterial load_material(const Json& m, Textures& textures, std::vector<std::string>& warnings, GltfMaterialTracks* tracks) {
    static const Json empty;
    const Json* found = m.find("pbrMetallicRoughness");
    const Json& pbr = found ? *found : empty;
    const auto base = floats(pbr, "baseColorFactor", 4, {1, 1, 1, 1});
    const auto emissive = floats(m, "emissiveFactor", 3, {0, 0, 0});
    const double strength = number_or(extension(m, "KHR_materials_emissive_strength"), "emissiveStrength", 1.0);
    double ior = number_or(extension(m, "KHR_materials_ior"), "ior", 1.5);
    // Zero is no index: it asks for a reflectance of one, which other extensions are to replace.
    if (ior == 0.0) {
        warn_once(warnings, "KHR_materials_ior: an ior of 0 is not supported, 1.5 is used");
        ior = 1.5;
    }
    const auto unit = [](double v) { return static_cast<float>(std::clamp(v, 0.0, 1.0)); };
    // An unlit material has a base color and alpha and nothing else. It is drawn as a matte surface without reflections that
    // takes the light of the scene: as an emitter it would light its surroundings and be black from behind.
    const Json* extensions = m.find("extensions");
    const bool unlit = extensions && extensions->find("KHR_materials_unlit");
    const Vec3 color = vec3(unit(base[0]), unit(base[1]), unit(base[2]));
    scene::MaterialDesc out =
        unlit ? scene::make_material(color, 1.0f, 0.0f, 0.0f)
              : scene::make_material(color, unit(number_or(pbr, "roughnessFactor", 1.0)),
                                     unit(number_or(pbr, "metallicFactor", 1.0)), 1.0f,
                                     static_cast<float>(std::max(ior, 1.0)));
    if (!unlit) {
        out.emission = vec3(std::max(emissive[0], 0.0f), std::max(emissive[1], 0.0f), std::max(emissive[2], 0.0f)) *
                       static_cast<float>(std::max(strength, 0.0));
        load_layers(m, out, warnings);
    }

    const Json* mode = m.find("alphaMode");
    const std::string alpha = mode ? mode->string : "OPAQUE";
    if (alpha != "OPAQUE" && alpha != "MASK" && alpha != "BLEND") fail("unknown alphaMode " + alpha);
    if (alpha != "OPAQUE") out.opacity = unit(base[3]);
    if (tracks) {
        tracks->emissive_at_rest = vec3(emissive[0], emissive[1], emissive[2]);
        tracks->strength_at_rest = static_cast<float>(strength);
        tracks->base_color = tracks->color.has_value();
        tracks->opacity = tracks->color && alpha != "OPAQUE" && !(alpha == "MASK" && number_or(m, "alphaCutoff", 0.5) <= 0.0);
        tracks->emission = !unlit && (tracks->emissive || tracks->strength);
        // Between the keys of a cubic spline, a value may be anywhere.
        const auto any = [](const anim::Track& t, auto&& holds) {
            if (t.interpolation == anim::Interpolation::CubicSpline) return true;
            for (std::size_t k = 0; k < t.values.size(); ++k)
                if (holds(k, t.values[k])) return true;
            return false;
        };
        const auto positive = [](std::size_t, float v) { return v > 0.0f; };
        tracks->fades = tracks->color && any(*tracks->color, [](std::size_t k, float v) { return k % 4 == 3 && v < 1.0f; });
        tracks->shines = (tracks->emissive ? any(*tracks->emissive, positive) : std::max({emissive[0], emissive[1], emissive[2]}) > 0.0f) &&
                         (tracks->strength ? any(*tracks->strength, positive) : strength > 0.0);
    }
    // A cutoff of zero keeps everything, which takes no cutoff at all here.
    if (alpha == "MASK") {
        out.alpha_cutoff = unit(number_or(m, "alphaCutoff", 0.5));
        if (out.alpha_cutoff == 0.0f) out.opacity = 1.0f;
    }
    const bool holes = alpha == "BLEND" || out.alpha_cutoff > 0.0f;
    std::optional<Coordinates> uv;
    out.base_color_tex =
        textures.texture(pbr, "baseColorTexture", holes ? Textures::Read::Color : Textures::Read::OpaqueColor, uv);
    if (unlit) return {out, uv.value_or(Coordinates{})};
    // One image for both: roughness is its green channel and metallic the blue one.
    out.roughness_tex = out.metallic_tex = textures.texture(pbr, "metallicRoughnessTexture", Textures::Read::Data, uv);
    out.normal_tex = textures.texture(m, "normalTexture", Textures::Read::Data, uv);
    if (out.normal_tex != kNoTexture)
        out.normal_strength = static_cast<float>(std::max(number_or(*m.find("normalTexture"), "scale", 1.0), 0.0));
    if (!is_black(out.emission) || (tracks && tracks->changes().emission)) out.emission_tex = textures.texture(m, "emissiveTexture", Textures::Read::OpaqueColor, uv);
    return {out, uv.value_or(Coordinates{})};
}

// One primitive of a glTF mesh as it is in the file.
struct Primitive {
    scene::Mesh mesh;
    std::vector<std::array<std::uint16_t, 4>> joints;
    std::vector<std::array<float, 4>> weights;
    std::optional<std::size_t> material;
};

Primitive load_primitive(Document& doc, const Json& p, const Coordinates& coordinates, std::vector<std::string>& warnings) {
    if (integer_or(p, "mode", 4) != 4) fail("only triangle primitives (mode 4) are supported");
    const Json* attributes = p.find("attributes");
    if (!attributes) fail("primitive without attributes");
    Primitive out;
    out.mesh.positions = to_vec3(doc.accessor(*attributes, "POSITION", 3).to_floats());
    const std::size_t count = out.mesh.positions.size();
    if (attributes->find("NORMAL")) {
        out.mesh.normals = to_vec3(doc.accessor(*attributes, "NORMAL", 3, count).to_floats());
        for (Vec3& n : out.mesh.normals) {
            const float length2 = dot(n, n);
            n = length2 > 0 && std::isfinite(length2) ? n / std::sqrt(length2) : vec3(0, 1, 0);
        }
    }
    if (const std::string name = "TEXCOORD_" + std::to_string(coordinates.set); attributes->find(name)) {
        const std::vector<float> uv = doc.accessor(*attributes, name, 2, count).to_floats();
        out.mesh.uvs.resize(count);
        for (std::size_t i = 0; i < count; ++i) out.mesh.uvs[i] = coordinates.apply(uv[i * 2], uv[i * 2 + 1]);
    }
    if (p.find("indices")) {
        const Accessor indices = doc.accessor(p, "indices", 1);
        if (indices.sparse_count > 0) fail("sparse accessors of indices are not supported");
        if (indices.type != 5121 && indices.type != 5123 && indices.type != 5125) fail("invalid index type");
        for (std::size_t i = 0; i < indices.count; ++i) {
            const auto v = static_cast<std::uint32_t>(indices.at(i, 0));
            if (v >= count) fail("vertex index out of range");
            out.mesh.indices.push_back(v);
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) out.mesh.indices.push_back(static_cast<std::uint32_t>(i));
    }
    if (out.mesh.indices.size() % 3 != 0) fail("triangles need three indices each");
    if (attributes->find("JOINTS_0") && attributes->find("WEIGHTS_0")) {
        const Accessor joints = doc.accessor(*attributes, "JOINTS_0", 4, count);
        const Accessor weights = doc.accessor(*attributes, "WEIGHTS_0", 4, count);
        if (joints.type != 5121 && joints.type != 5123) fail("invalid JOINTS_0 type");
        if (joints.sparse_count > 0) fail("sparse accessors of JOINTS_0 are not supported");
        if (attributes->find("JOINTS_1"))
            warnings.push_back("a vertex follows at most four joints, the weights of others are left out");
        const std::vector<float> w = weights.to_floats();
        out.joints.resize(count);
        out.weights.resize(count);
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t k = 0; k < 4; ++k) {
                out.joints[i][k] = static_cast<std::uint16_t>(joints.at(i, k));
                out.weights[i][k] = std::max(w[i * 4 + k], 0.0f);
            }
    }
    return out;
}

// The morph targets of a primitive with `count` vertices.
std::vector<anim::MorphTarget> load_targets(Document& doc, const Json& primitive, std::size_t count,
                                            std::vector<std::string>& warnings) {
    std::vector<anim::MorphTarget> targets;
    std::vector<std::uint32_t> place(count);  // of a vertex in the target, plus one
    for (const Json& t : primitive.list("targets")) {
        anim::MorphTarget& target = targets.emplace_back();
        std::fill(place.begin(), place.end(), 0u);
        const auto read = [&](const char* name, Vec3 anim::MorphDelta::*field) {
            if (!t.find(name)) return;
            const auto add = [&](std::size_t vertex, Vec3 v) {
                if (place[vertex] == 0 && v == vec3(0.0f)) return;
                if (place[vertex] == 0) {
                    target.push_back({static_cast<std::uint32_t>(vertex), {}, {}});
                    place[vertex] = static_cast<std::uint32_t>(target.size());
                }
                target[place[vertex] - 1].*field = v;
            };
            const Accessor a = doc.accessor(t, name, 3, count, false);
            if (a.data) {
                const std::vector<Vec3> values = to_vec3(a.to_floats());
                for (std::size_t i = 0; i < count; ++i) add(i, values[i]);
            } else {  // most targets move few vertices, and there are many targets
                for (std::size_t k = 0; k < a.sparse_count; ++k)
                    add(a.sparse_index(k), vec3(a.sparse_value(k, 0), a.sparse_value(k, 1), a.sparse_value(k, 2)));
            }
        };
        read("POSITION", &anim::MorphDelta::position);
        read("NORMAL", &anim::MorphDelta::normal);
        for (const std::string& key : t.keys)
            if (key != "POSITION" && key != "NORMAL" && key != "TANGENT")
                warn_once(warnings, "morph targets move positions and normals only, not " + key);
    }
    return targets;
}

anim::Skin load_skin(Document& doc, const Json& s, std::size_t node_count) {
    anim::Skin skin;
    for (const Json& j : s.list("joints")) {
        const std::uint64_t node = to_index(j, "joints");
        if (node >= node_count) fail("skin joint out of range");
        skin.joints.push_back(static_cast<std::uint32_t>(node));
    }
    skin.inverse_bind_matrices.assign(skin.joints.size(), scene::identity());
    if (s.find("inverseBindMatrices")) {
        Accessor matrices = doc.accessor(s, "inverseBindMatrices", 16);
        if (matrices.count < skin.joints.size()) fail("too few inverse bind matrices");
        matrices.count = skin.joints.size();
        const std::vector<float> m = matrices.to_floats();
        for (std::size_t i = 0; i < skin.joints.size(); ++i) skin.inverse_bind_matrices[i] = to_matrix(&m[i * 16]);
    }
    return skin;
}

scene::Camera node_camera(const Affine& world, float vfov_deg) {
    scene::Camera camera;
    camera.position = world.t;
    camera.target = world.t - normalize(world.c2);
    camera.up = normalize(world.c1);
    camera.vfov_deg = vfov_deg;
    return camera;
}

// The same place and direction without scale or shear, which mean nothing to a light.
Affine unscaled(const Affine& m) {
    const auto unit = [](Vec3 v, Vec3 otherwise) {
        const float size = length(v);
        return size > 0.0f && std::isfinite(size) ? v / size : otherwise;
    };
    const Vec3 z = unit(m.c2, vec3(0, 0, 1));
    const Vec3 x = unit(m.c0 - z * dot(m.c0, z), std::abs(z.x) < 0.9f ? normalize(cross(vec3(1, 0, 0), z)) : normalize(cross(vec3(0, 1, 0), z)));
    return {x, cross(z, x), z, m.t};
}

// Lights of KHR_lights_punctual have no size, but light needs a surface to come from. Lux and candela are taken like the
// nits of an emissive surface: as they are.
constexpr float kLightRadius = 0.02f;  // whatever the scale of the node
constexpr float kSunAngleDeg = scene::SunDesc{}.angular_diameter_deg;

scene::SunDesc sun_light(Vec3 lux, const Affine& world) {
    const float sine = std::sin(kSunAngleDeg * kPi / 360.0f);
    return {unscaled(world).c2, kSunAngleDeg, lux / (kPi * sine * sine), true};  // it shines along -z
}

struct Lamp {
    scene::Mesh mesh;
    Vec3 radiance;
    std::optional<scene::SpotDesc> spot;
};

Lamp point_light(Vec3 candela) {
    Lamp lamp{scene::make_sphere(1), {}, {}};
    double surface = 0.0;
    for (Vec3& p : lamp.mesh.positions) p = p * kLightRadius;
    const auto& points = lamp.mesh.positions;
    const auto& indices = lamp.mesh.indices;
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        const Vec3 a = points[indices[i]];
        surface += 0.5 * static_cast<double>(length(cross(points[indices[i + 1]] - a, points[indices[i + 2]] - a)));
    }
    lamp.radiance = candela / static_cast<float>(0.25 * surface);  // what a convex body shows on average
    return lamp;
}

Lamp spot_light(const Json& light, Vec3 candela) {
    static const Json none;
    const Json* found = light.find("spot");
    const Json& spot = found ? *found : none;
    const double outer = std::clamp(number_or(spot, "outerConeAngle", 0.25 * static_cast<double>(kPi)), 1e-3, 0.5 * static_cast<double>(kPi));
    const double inner = std::clamp(number_or(spot, "innerConeAngle", 0.0), 0.0, outer);
    // A square that faces -z.
    const float h = 0.5f * std::sqrt(kPi) * kLightRadius;
    Lamp lamp{{{{-h, -h, 0}, {-h, h, 0}, {h, h, 0}, {h, -h, 0}}, {}, {0, 1, 2, 0, 2, 3}}, {}, scene::SpotDesc{}};
    // Seen from the side a flat lamp is smaller, by the cosine, while the light of the file is as bright all over its inner
    // cone. The curve makes up for that, down to a tenth, and turns the falloff s^2 (3 - 2 s) of a spot into s^2.
    const double least = std::max(std::cos(outer), 0.1);
    lamp.spot->beam_angle_deg = static_cast<float>(inner * 360.0) / kPi;
    lamp.spot->falloff_angle_deg = std::min(static_cast<float>(outer * 360.0) / kPi, 180.0f);
    for (u32 k = 0; k < kMaxSpotCurve; ++k) {
        const double cosine = std::cos(0.5 * static_cast<double>(kPi) * k / (kMaxSpotCurve - 1u));
        const double s = std::clamp((cosine - std::cos(outer)) / std::max(std::cos(inner) - std::cos(outer), 1e-6), 0.0, 1.0);
        lamp.spot->curve.push_back(static_cast<float>(least / std::max(cosine, least) / (3.0 - 2.0 * s)));
    }
    lamp.radiance = candela / (4.0f * h * h * static_cast<float>(least));
    return lamp;
}

// Whether it has an inside: the triangles of a closed surface face all directions alike.
bool closed(const scene::Mesh& mesh) {
    Vec3 sum = vec3(0.0f);
    double surface = 0.0;
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const Vec3 a = mesh.positions[mesh.indices[i]];
        const Vec3 n = cross(mesh.positions[mesh.indices[i + 1]] - a, mesh.positions[mesh.indices[i + 2]] - a);
        sum = sum + n;
        surface += static_cast<double>(length(n));
    }
    return static_cast<double>(length(sum)) <= 0.01 * surface;
}

bool mirrors(const Affine& m) { return dot(m.c0, cross(m.c1, m.c2)) < 0; }
bool flattens(const Affine& m) { return !std::isfinite(1.0f / dot(m.c0, cross(m.c1, m.c2))); }

// May this channel change between mirroring and not? Only if a factor of the scale passes zero, on its way from key
// to key or because of the tangents of a spline.
bool may_mirror(const anim::AnimationChannel& c) {
    if (c.path != anim::Path::Scale) return false;
    const bool spline = c.interpolation == anim::Interpolation::CubicSpline;
    for (std::size_t k = 0; k < 3; ++k) {
        bool positive = false, negative = false;
        const auto reach = [&](float v) {
            positive = positive || !(v < 0);
            negative = negative || !(v > 0);
        };
        if (!spline) {
            for (std::size_t i = k; i < c.values.size(); i += 3) reach(c.values[i]);
        } else {  // a key is the tangent before it, its value and the tangent behind it
            for (std::size_t key = 0; key < c.times.size(); ++key) {
                const float value = c.values[key * 9 + 3 + k];
                reach(value);
                // Between two keys, the curve stays among them and these points of its Bezier form.
                if (key > 0) reach(value - (c.times[key] - c.times[key - 1]) / 3 * c.values[key * 9 + k]);
                if (key + 1 < c.times.size()) reach(value + (c.times[key + 1] - c.times[key]) / 3 * c.values[key * 9 + 6 + k]);
            }
        }
        if (positive && negative) return true;
    }
    return false;
}

// The largest angle between the axes of two matrices, in degrees.
float turn_deg(const Affine& a, const Affine& b) {
    float angle = 0;
    for (const auto& [u, v] : {std::pair{a.c0, b.c0}, {a.c1, b.c1}, {a.c2, b.c2}}) {
        const float sine = length(cross(u, v)), cosine = dot(u, v);  // both times the lengths; zero for an axis of length zero
        if (sine > 0 || cosine < 0) angle = std::max(angle, std::atan2(sine, cosine) * 180.0f / kPi);
    }
    return angle;
}

// The motion between two poses of a node. It stands still if a matrix on the way might not be invertible, because the
// node is mirrored or turned too far for a single part of the shutter interval. A node that vanishes by a scale of zero, or
// comes back, does so at once: it does not shrink in front of the open shutter.
scene::MotionTransform motion(const Affine& open, const Affine& close) {
    if (mirrors(open) != mirrors(close) || flattens(open) != flattens(close) || turn_deg(open, close) > 100.0f) return scene::still(open);
    return {open, close};
}

scene::Camera moving_camera(const GltfData& data, const Affine& open, const Affine& close) {
    scene::Camera camera = node_camera(open, data.camera.vfov_deg);
    if (open == close) return camera;
    camera.end = scene::pose_of(node_camera(close, data.camera.vfov_deg));
    camera.shutter_close = 1.0f;
    return camera;
}

// Which nodes are to be seen at a time: those that neither they nor any node above them hides.
std::vector<bool> visible_nodes(const GltfData& data, float time_sec) {
    const std::size_t count = data.skeleton.joints.size();
    std::vector<bool> own(count, true), all(count, true);
    for (const GltfTrack& t : data.visibility) own[t.node] = anim::evaluate_track(t.track, time_sec, time_sec)[0] != 0.0f;
    for (std::size_t i = 0; i < count; ++i)
        for (std::int32_t j = static_cast<std::int32_t>(i); j >= 0 && all[i]; j = data.skeleton.joints[static_cast<std::size_t>(j)].parent)
            all[i] = own[static_cast<std::size_t>(j)];
    return all;
}

// Applies the targets as they are at a time.
void morph_points(const GltfData& data, const GltfMorph& morph, float time_sec, std::vector<Vec3>& positions,
                  std::vector<Vec3>& normals) {
    anim::apply_morph(morph.targets, anim::evaluate_track(data.weights[morph.track].track, time_sec, time_sec), positions, normals);
}

// Skinned points, after what the morph targets do to them at `time_sec`.
anim::SkinnedPoints deformed_points(const GltfData& data, const GltfSkinned& s, float time_sec, const std::vector<Affine>& world) {
    if (!s.morph) return anim::skin_points(s.mesh, s.skin, data.skeleton, world);
    std::vector<Vec3> positions = s.mesh.rest_positions, normals = s.mesh.rest_normals;
    morph_points(data, *s.morph, time_sec, positions, normals);
    return anim::skin_points(s.mesh, s.skin, data.skeleton, world, std::move(positions), std::move(normals));
}

// The changes that bring the scene to the interval from `open_sec` to `close_sec`.
scene::SceneDelta pose(const GltfData& data, float open_sec, float close_sec) {
    scene::SceneDelta delta;
    const bool open_shutter = close_sec > open_sec;
    const float middle = open_shutter ? 0.5f * (open_sec + close_sec) : open_sec;
    const std::vector<Affine> world_open = anim::evaluate_pose(data.skeleton, open_sec, middle);
    const std::vector<Affine> world_close =
        open_shutter ? anim::evaluate_pose(data.skeleton, close_sec, middle) : world_open;
    const std::vector<Affine> world = open_shutter ? anim::evaluate_pose(data.skeleton, middle) : world_open;
    for (const GltfSkinned& s : data.skinned) {
        if (!s.animated) continue;
        anim::SkinnedPoints points = deformed_points(data, s, middle, world);
        if (s.indices.empty())
            delta.set_points(s.handle, std::move(points.positions), std::move(points.normals));
        else
            delta.set_mesh(s.handle, {std::move(points.positions), std::move(points.normals),
                                      anim::front_faces(s.indices, points.mirrored), s.uvs});
    }
    for (const GltfMorphed& m : data.morphed) {
        std::vector<Vec3> positions = m.positions, normals = m.normals;
        morph_points(data, m.morph, middle, positions, normals);
        for (const auto handle : m.handles) delta.set_points(handle, positions, normals);
    }
    for (const GltfNodeInstance& i : data.moving) {
        const scene::MotionTransform m = i.light ? motion(unscaled(world_open[i.node]), unscaled(world_close[i.node]))
                                                 : motion(world_open[i.node], world_close[i.node]);
        if (i.sides) delta.set_instance(i.handle, {(*i.sides)[mirrors(m.open)], i.material, m, true});
        else delta.set_transform(i.handle, m);
    }
    const std::vector<bool> visible = data.visibility.empty() ? std::vector<bool>{} : visible_nodes(data, middle);
    for (const auto& [handle, node] : data.blinking) delta.set_visible(handle, visible[node]);
    for (const GltfMaterialTracks& m : data.materials) delta.edit_material(m.handle, m.at(middle));
    if (data.sun_node) {
        scene::SunDesc sun = data.sun;
        if (!visible.empty()) sun.enabled = visible[*data.sun_node];
        sun.direction = unscaled(world[*data.sun_node]).c2;
        delta.set_sun(sun);
    }
    if (data.camera_animated)
        delta.set_camera(moving_camera(data, world_open[*data.camera_node], world_close[*data.camera_node]));
    return delta;
}

// The times between `open_sec` and `close_sec` at which a channel has a key, or only those at which one jumps.
std::vector<float> keys_between(const GltfData& data, float open_sec, float close_sec, bool jumps_only) {
    std::vector<float> times;
    const auto add = [&](const auto& c, std::size_t size) {
        const bool step = c.interpolation == anim::Interpolation::Step;
        if (jumps_only && !step) return;
        for (auto it = std::upper_bound(c.times.begin(), c.times.end(), open_sec); it != c.times.end() && *it < close_sec; ++it) {
            const auto key = static_cast<std::size_t>(it - c.times.begin()) * size;
            if (step && (key == 0 || std::equal(&c.values[key], &c.values[key] + size, &c.values[key - size]))) continue;
            times.push_back(*it);
        }
    };
    for (const anim::AnimationChannel& c : data.skeleton.channels) add(c, c.path == anim::Path::Rotation ? 4 : 3);
    for (const auto* tracks : {&data.weights, &data.visibility})
        for (const GltfTrack& t : *tracks) add(t.track, t.track.width);
    for (const GltfMaterialTracks& m : data.materials) {
        if (m.color && (m.base_color || m.opacity)) add(*m.color, m.color->width);
        for (const auto* track : {&m.emissive, &m.strength})
            if (*track && m.emission) add(**track, (*track)->width);
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    return times;
}

// A stretch of the shutter interval in which nothing jumps, and how many parts it needs. That may be a fraction.
struct Stretch {
    float open, close;
    double parts;
    bool jump;  // something jumps where it begins
};

std::vector<Stretch> stretches(const GltfData& data, float open_sec, float close_sec, std::uint32_t skin_steps) {
    // A little below the limit, because the speed changes within a stretch as well.
    constexpr double kTurn = 0.98 * kMaxTurnDeg;
    constexpr double kFineTurn = 0.2 * kMaxTurnDeg;
    constexpr int kStretches = 16, kMostHalvings = 8;
    std::vector<Stretch> list;
    bool deforms = false;
    // Turns add up over short stretches, so that a whole revolution is not taken for standing still.
    const auto measure = [&](auto&& self, float from, float to, float middle, const std::vector<Affine>& a,
                             const std::vector<Affine>& b, bool jump, int halvings) -> void {
        float turn = 0.0f;
        for (const GltfNodeInstance& i : data.moving) turn = std::max(turn, turn_deg(a[i.node], b[i.node]));
        const float half = 0.5f * (from + to);
        if (static_cast<double>(turn) > kFineTurn && halvings > 0 && from < half && half < to) {
            const std::vector<Affine> now = anim::evaluate_pose(data.skeleton, half, middle);
            self(self, from, half, middle, a, now, jump, halvings - 1);
            self(self, half, to, middle, now, b, false, halvings - 1);
            return;
        }
        for (const GltfSkinned& s : data.skinned)
            deforms = deforms || (s.animated && std::any_of(s.skin.joints.begin(), s.skin.joints.end(),
                                                            [&](std::uint32_t j) { return !(a[j] == b[j]); }));
        for (const GltfTrack& t : data.weights)
            deforms = deforms || anim::evaluate_track(t.track, from, middle) != anim::evaluate_track(t.track, to, middle);
        list.push_back({from, to, static_cast<double>(turn) / kTurn, jump});
    };
    const float least = 1e-4f * (close_sec - open_sec);  // a jump this near to an end is one of rounding
    std::vector<float> jumps = keys_between(data, open_sec + least, close_sec - least, true);
    jumps.push_back(close_sec);
    float begin = open_sec;
    for (const float end : jumps) {
        const float middle = 0.5f * (begin + end);
        std::vector<float> edges = keys_between(data, begin, end, false);
        for (int k = 1; k < kStretches; ++k)
            if (const float t = f_lerp(open_sec, close_sec, static_cast<float>(k) / kStretches); t > begin && t < end)
                edges.push_back(t);
        edges.push_back(end);
        std::sort(edges.begin(), edges.end());
        float from = begin;
        std::vector<Affine> before = anim::evaluate_pose(data.skeleton, from, middle);
        for (const float to : edges) {
            if (!(to > from)) continue;
            std::vector<Affine> now = anim::evaluate_pose(data.skeleton, to, middle);
            measure(measure, from, to, middle, before, now, from == begin && begin > open_sec, kMostHalvings);
            before = std::move(now);
            from = to;
        }
        begin = end;
    }
    if (deforms)
        for (Stretch& s : list)
            s.parts = std::max(s.parts, static_cast<double>(skin_steps) * static_cast<double>(s.close - s.open) /
                                            static_cast<double>(close_sec - open_sec));
    return list;
}

// Parts for a need that is a sum of many fractions.
std::uint32_t whole_parts(double need) { return static_cast<std::uint32_t>(std::max(std::ceil(need - 1e-3), 1.0)); }

}  // namespace

bool GltfData::deforms() const {
    return !morphed.empty() || std::any_of(skinned.begin(), skinned.end(), [](const GltfSkinned& s) { return s.animated; });
}

scene::MaterialEdit GltfMaterialTracks::at(float time_sec) const {
    const auto positive = [](const std::vector<float>& v) { return vec3(std::max(v[0], 0.0f), std::max(v[1], 0.0f), std::max(v[2], 0.0f)); };
    scene::MaterialEdit edit;
    if (color && (base_color || opacity)) {
        std::vector<float> v = anim::evaluate_track(*color, time_sec, time_sec);
        for (float& x : v) x = std::clamp(x, 0.0f, 1.0f);
        if (base_color) edit.base_color = vec3(v[0], v[1], v[2]);
        if (opacity) edit.opacity = v[3];
    }
    if (emission) {
        const std::vector<float> rest = {emissive_at_rest.x, emissive_at_rest.y, emissive_at_rest.z};
        edit.emission = positive(emissive ? anim::evaluate_track(*emissive, time_sec, time_sec) : rest) *
                        std::max(strength ? anim::evaluate_track(*strength, time_sec, time_sec)[0] : strength_at_rest, 0.0f);
    }
    return edit;
}

bool GltfData::lamps_change() const {
    return std::any_of(materials.begin(), materials.end(), [](const GltfMaterialTracks& m) { return m.changes().emission; });
}

scene::Camera GltfScene::camera_at(float time_sec) const {
    if (!data->camera_animated) return data->camera;
    const auto world = anim::evaluate_pose(data->skeleton, time_sec);
    return node_camera(world[*data->camera_node], data->camera.vfov_deg);
}

scene::SceneDelta GltfScene::evaluate_between(float open_sec, float close_sec) const {
    return pose(*data, open_sec, close_sec);
}

scene::Camera GltfScene::camera_between(float open_sec, float close_sec) const {
    if (!data->camera_animated || !(close_sec > open_sec)) return camera_at(open_sec);
    const float middle = 0.5f * (open_sec + close_sec);
    return moving_camera(*data, anim::evaluate_pose(data->skeleton, open_sec, middle)[*data->camera_node],
                         anim::evaluate_pose(data->skeleton, close_sec, middle)[*data->camera_node]);
}

std::vector<float> GltfScene::shutter_cuts(float open_sec, float close_sec, std::uint32_t skin_steps) const {
    if (!(close_sec > open_sec)) return {0.0f, 1.0f};
    const std::vector<Stretch> list = stretches(*data, open_sec, close_sec, skin_steps);
    // From one jump to the next, the need adds up and is divided evenly.
    struct Run {
        std::size_t first, last;
        double parts;
    };
    std::vector<Run> runs;
    double total = 0.0;
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (i == 0 || list[i].jump) runs.push_back({i, i, 0.0});
        runs.back().last = i;
        runs.back().parts += list[i].parts;
        total += list[i].parts;
    }
    // Rounding up adds less than one part to every run.
    const double room = std::max(static_cast<double>(kMaxShutterSteps) - static_cast<double>(runs.size()), 0.0);
    const double scale = total > room ? room / total : 1.0;
    const auto share = [&](float t) { return (t - open_sec) / (close_sec - open_sec); };
    std::vector<float> cuts = {0.0f};
    for (const Run& run : runs) {
        const std::uint32_t count = whole_parts(run.parts * scale);
        const double each = run.parts / count;
        double sum = 0.0;
        std::uint32_t k = 1;
        for (std::size_t i = run.first; i <= run.last; ++i) {
            const Stretch& s = list[i];
            for (; k < count && sum + s.parts >= each * k; ++k)
                cuts.push_back(share(f_lerp(s.open, s.close, static_cast<float>((each * k - sum) / s.parts))));
            sum += s.parts;
        }
        cuts.push_back(share(list[run.last].close));
    }
    cuts.back() = 1.0f;
    return scene::fewer_cuts(std::move(cuts), kMaxShutterSteps);
}

std::uint32_t GltfScene::shutter_steps(float open_sec, float close_sec, std::uint32_t skin_steps) const {
    if (!(close_sec > open_sec)) return 1;
    double most = 0.0;
    for (const Stretch& s : stretches(*data, open_sec, close_sec, skin_steps))
        most = std::max(most, s.parts * static_cast<double>(close_sec - open_sec) / static_cast<double>(s.close - s.open));
    return std::min(whole_parts(std::min(most, 1e6)), kMaxShutterSteps);
}

GltfPart add_gltf(scene::Builder& builder, const std::string& path, bool own_camera) {
    Document doc = open_document(path);
    const Json& root = doc.root;
    auto data = std::make_shared<GltfData>();
    anim::Skeleton& skeleton = data->skeleton;
    for (const Json& e : root.list("extensionsUsed"))
        if (!supported(e)) data->warnings.push_back("extension is not supported: " + e.string);
    load_nodes(root, skeleton);
    load_animation(doc, *data);
    anim::validate(skeleton);

    const auto& nodes = root.list("nodes");
    const std::size_t node_count = nodes.size();
    const std::vector<Affine> world = anim::evaluate_pose(skeleton, 0.0f);

    // Is a node, or any node above it, one of the `chosen` ones?
    const auto below = [&](const std::vector<bool>& chosen) {
        std::vector<bool> result(node_count, false);
        for (std::size_t i = 0; i < node_count; ++i)
            for (std::int32_t j = static_cast<std::int32_t>(i); j >= 0 && !result[i];
                 j = skeleton.joints[static_cast<std::size_t>(j)].parent)
                result[i] = chosen[static_cast<std::size_t>(j)];
        return result;
    };
    std::vector<bool> targeted(node_count, false), turning(node_count, false);
    for (const auto& c : skeleton.channels) {
        targeted[c.joint] = true;
        if (may_mirror(c)) turning[c.joint] = true;
    }
    const std::vector<bool> animated = below(targeted), may_turn = below(turning);
    // Nodes that are hidden for good are left out altogether, others come and go.
    std::vector<bool> off(node_count, false), switched(node_count, false);
    for (std::size_t i = 0; i < node_count; ++i) {
        const Json* shown = extension(nodes[i], "KHR_node_visibility").find("visible");
        if (shown && shown->type != Json::Type::Bool) fail("KHR_node_visibility: visible must be true or false");
        off[i] = shown && !shown->boolean;
    }
    for (const GltfTrack& t : data->visibility) {
        off[t.node] = false;
        switched[t.node] = true;
    }
    const std::vector<bool> hidden = below(off), blinks = below(switched);
    const std::vector<bool> seen_first = visible_nodes(*data, 0.0f);
    const auto place = [&](scene::Handle<scene::Instance> instance, std::size_t node) {
        if (!blinks[node]) return;
        data->blinking.push_back({instance, static_cast<std::uint32_t>(node)});
        builder.delta.set_visible(instance, seen_first[node]);
    };

    // The nodes of the default scene, or all if the file has no scenes.
    std::vector<std::size_t> visible;
    const auto& scenes = root.list("scenes");
    if (scenes.empty()) {
        for (std::size_t i = 0; i < node_count; ++i) visible.push_back(i);
    } else {
        const auto chosen = reference(root, "scene", scenes.size()).value_or(0);
        for (const Json& n : scenes[chosen].list("nodes")) {
            const std::uint64_t i = to_index(n, "nodes");
            // Only roots: with one parent per node, what hangs below them is then a tree.
            if (i >= node_count || skeleton.joints[i].parent >= 0) fail("scene nodes must be root nodes");
            visible.push_back(static_cast<std::size_t>(i));
        }
        for (std::size_t k = 0; k < visible.size(); ++k)
            for (const Json& child : nodes[visible[k]].list("children"))
                visible.push_back(static_cast<std::size_t>(to_index(child, "children")));
        std::sort(visible.begin(), visible.end());
        visible.erase(std::unique(visible.begin(), visible.end()), visible.end());
    }

    GltfPart result;
    scene::SceneSession& session = builder.program.session;
    scene::SceneDelta& initial = builder.delta;

    const auto& material_list = root.list("materials");
    Textures textures(doc, session, initial, data->warnings);
    std::vector<GltfMaterial> material_values;
    for (std::size_t i = 0; i < material_list.size(); ++i) {
        const auto tracks = std::find_if(data->materials.begin(), data->materials.end(), [i](const auto& t) { return t.material == i; });
        material_values.push_back(load_material(material_list[i], textures, data->warnings,
                                                tracks != data->materials.end() ? &*tracks : nullptr));
    }
    std::map<std::size_t, scene::Handle<scene::MaterialDesc>> material_handles;
    // `index` material_list.size() stands for the default material of glTF.
    const auto material = [&](std::optional<std::size_t> index) {
        const std::size_t key = index.value_or(material_list.size());
        const auto [it, inserted] = material_handles.try_emplace(key);
        scene::MaterialDesc value =
            index ? material_values[*index].values : scene::make_material(vec3(1.0f), 1.0f, 1.0f, 1.0f);
        if (inserted) {
            it->second = session.reserve_material();
            for (GltfMaterialTracks& t : data->materials) {
                if (!index || t.material != *index) continue;
                t.handle = it->second;
                const scene::MaterialEdit first = t.at(0.0f);
                value.base_color = first.base_color.value_or(value.base_color);
                value.emission = first.emission.value_or(value.emission);
                value.opacity = first.opacity.value_or(value.opacity);
            }
            initial.set_material(it->second, value);
            const Json* name = index ? material_list[*index].find("name") : nullptr;
            result.materials.push_back({name ? name->string : "", it->second, value});
        }
        return it->second;
    };

    Vec3 low = vec3(INFINITY), high = vec3(-INFINITY);
    const auto bound = [&](const std::vector<Vec3>& points, const Affine& m) {
        for (Vec3 p : points) {
            p = transform_point(m, p);
            low = vec3(std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z));
            high = vec3(std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z));
        }
    };

    const auto& meshes = root.list("meshes");
    const auto& skins = root.list("skins");
    const auto& cameras = root.list("cameras");
    // Rigid nodes that draw the same primitive share it, if they have the same weights, which are left out if all are zero.
    std::map<std::tuple<std::size_t, std::size_t, bool, std::vector<float>>, scene::Handle<scene::Mesh>> shared;
    std::size_t instances = 0;

    const auto& light_list = extension(root, "KHR_lights_punctual").list("lights");
    bool sun = false;
    const auto add_light = [&](const Json& light, std::size_t n) {
        const Json* type = light.find("type");
        const std::string kind = type ? type->string : "";
        if (kind != "directional" && kind != "point" && kind != "spot") fail("unknown type of light " + kind);
        const auto color = floats(light, "color", 3, {1, 1, 1});
        const Vec3 strength = vec3(std::max(color[0], 0.0f), std::max(color[1], 0.0f), std::max(color[2], 0.0f)) *
                              static_cast<float>(std::max(number_or(light, "intensity", 1.0), 0.0));
        if (is_black(strength)) return;
        if (kind == "directional") {
            if (sun) return warn_once(data->warnings, "only the first directional light becomes the sun, the others are left out");
            sun = true;
            data->sun = sun_light(strength, world[n]);
            if (animated[n] || blinks[n]) data->sun_node = static_cast<std::uint32_t>(n);
            data->sun.enabled = seen_first[n];
            initial.set_sun(data->sun);
            return;
        }
        Lamp lamp = kind == "point" ? point_light(strength) : spot_light(light, strength);
        const auto mesh = builder.mesh(std::move(lamp.mesh));
        const auto emitter = builder.material(scene::make_emitter(lamp.radiance));
        if (lamp.spot) initial.set_spot(emitter, *lamp.spot);
        const auto instance = builder.instance(mesh, emitter, unscaled(world[n]));
        if (animated[n]) data->moving.push_back({instance, static_cast<std::uint32_t>(n), emitter, {}, true});
        place(instance, n);
    };

    for (const std::size_t n : visible) {
        const Json& node = nodes[n];
        if (const auto l = reference(extension(node, "KHR_lights_punctual"), "light", light_list.size()); l && !hidden[n]) add_light(light_list[*l], n);
        if (const auto c = reference(node, "camera", cameras.size()); c && !own_camera && !data->camera_node) {
            const Json* perspective = cameras[*c].find("perspective");
            if (!perspective) {
                data->warnings.push_back("orthographic cameras are not supported");
            } else {
                const float vfov = static_cast<float>(number_or(*perspective, "yfov", 0.0)) * 180.0f / kPi;
                if (!(vfov > 0 && vfov < 180)) fail("invalid camera yfov");
                data->camera_node = static_cast<std::uint32_t>(n);
                data->camera_animated = animated[n];
                data->camera = node_camera(world[n], vfov);
            }
        }
        const auto m = reference(node, "mesh", meshes.size());
        if (!m || hidden[n]) continue;
        const auto s = reference(node, "skin", skins.size());
        const auto& primitives = meshes[*m].list("primitives");
        // The weights of the node win over those of the mesh, and the animation over both.
        std::vector<float> weights;
        for (const Json* owner : {&node, &meshes[*m]})
            if (weights.empty() && owner->find("weights")) weights = floats(*owner, "weights", owner->list("weights").size(), {});
        const auto weight_track = std::find_if(data->weights.begin(), data->weights.end(), [&](const GltfTrack& t) { return t.node == n; });
        const bool morphs = weight_track != data->weights.end();
        for (std::size_t p = 0; p < primitives.size(); ++p) {
            const auto used = reference(primitives[p], "material", material_list.size());
            Primitive primitive =
                load_primitive(doc, primitives[p], used ? material_values[*used].uv : Coordinates{}, data->warnings);
            if (primitive.mesh.indices.empty()) continue;
            if (used && material_values[*used].values.normal_tex != kNoTexture &&
                primitives[p].find("attributes")->find("TANGENT"))
                warn_once(data->warnings, "TANGENT is not read, normal maps follow the texture coordinates");
            if (used && material_values[*used].values.transmission > 0.0f && !closed(primitive.mesh))
                warn_once(data->warnings, "a mesh of glass is open: light that enters it never leaves, give it a thickness");
            // One that changes belongs to this node and cannot be shared with others that draw the mesh.
            std::optional<GltfMorph> morph;
            const std::size_t target_count = primitives[p].list("targets").size();
            const bool shaped = target_count > 0 && (morphs || std::any_of(weights.begin(), weights.end(), [](float w) { return w != 0.0f; }));
            // As they are in the file, before anything moves them.
            const bool changes = shaped && morphs;
            const std::vector<Vec3> rest_positions = changes ? primitive.mesh.positions : std::vector<Vec3>{},
                                    rest_normals = changes ? primitive.mesh.normals : std::vector<Vec3>{};
            if (shaped) {
                morph = {load_targets(doc, primitives[p], primitive.mesh.positions.size(), data->warnings),
                         static_cast<std::size_t>(weight_track - data->weights.begin())};
                const std::vector<float> now = morphs ? anim::evaluate_track(weight_track->track, 0.0f, 0.0f) : weights;
                if (now.size() != target_count) fail("a mesh needs one weight per morph target");
                anim::apply_morph(morph->targets, now, primitive.mesh.positions, primitive.mesh.normals);
                if (!morphs) morph.reset();
            }
            const scene::Handle<scene::MaterialDesc> material_handle = material(used);
            const bool skinned = s && !primitive.joints.empty();
            const scene::Handle<scene::Instance> instance = session.reserve_instance();
            scene::Handle<scene::Mesh> handle;
            Affine transform = scene::identity();
            if (skinned) {
                GltfSkinned item;
                item.skin = load_skin(doc, skins[*s], node_count);
                item.mesh = {std::move(primitive.mesh.positions), std::move(primitive.mesh.normals),
                             std::move(primitive.joints), std::move(primitive.weights)};
                if (morph) item.mesh.rest_positions = rest_positions, item.mesh.rest_normals = rest_normals;
                item.morph = std::move(morph);
                anim::validate(item.mesh, item.skin, skeleton);
                const auto any_joint = [&](const std::vector<bool>& which) {
                    return std::any_of(item.skin.joints.begin(), item.skin.joints.end(),
                                       [&](std::uint32_t j) { return which[j]; });
                };
                item.animated = item.morph || any_joint(animated);
                if (any_joint(may_turn)) {
                    item.indices = primitive.mesh.indices;
                    item.uvs = primitive.mesh.uvs;
                }
                anim::SkinnedPoints points = deformed_points(*data, item, 0.0f, world);
                bound(points.positions, transform);
                item.handle = handle = session.reserve_mesh();
                initial.set_mesh(handle, {std::move(points.positions), std::move(points.normals),
                                          anim::front_faces(std::move(primitive.mesh.indices), points.mirrored),
                                          std::move(primitive.mesh.uvs)});
                data->skinned.push_back(std::move(item));
            } else {
                transform = world[n];
                bound(primitive.mesh.positions, transform);
                // Mirrored, a mesh keeps its front, and with it its light, outside if the winding is turned.
                std::map<bool, scene::Handle<scene::Mesh>> own;  // those of `shared`, for a shape of its own
                const auto side = [&](bool mirrored) {
                    const auto [it, inserted] = [&] {
                        if (!morph) {
                            const auto [found, made] = shared.try_emplace({*m, p, mirrored, shaped ? weights : std::vector<float>{}});
                            return std::pair{&found->second, made};
                        }
                        const auto [found, made] = own.try_emplace(mirrored);
                        return std::pair{&found->second, made};
                    }();
                    if (inserted) {
                        scene::Mesh mesh = primitive.mesh;
                        if (mirrored)
                            for (std::size_t i = 0; i < mesh.indices.size(); i += 3)
                                std::swap(mesh.indices[i + 1], mesh.indices[i + 2]);
                        *it = session.reserve_mesh();
                        initial.set_mesh(*it, std::move(mesh));
                    }
                    return *it;
                };
                handle = side(mirrors(transform));
                if (animated[n]) {
                    GltfNodeInstance item{instance, static_cast<std::uint32_t>(n), material_handle, {}, false};
                    if (may_turn[n]) item.sides = {side(false), side(true)};
                    data->moving.push_back(item);
                }
                if (morph) {
                    GltfMorphed item{{}, rest_positions, rest_normals, std::move(*morph)};
                    for (const auto& [mirrored, mesh] : own) item.handles.push_back(mesh);
                    data->morphed.push_back(std::move(item));
                }
            }
            initial.set_instance(instance, {handle, material_handle, scene::still(transform), true});
            place(instance, n);
            for (const Json* named : {&node, &meshes[*m]})
                if (const Json* name = named->find("name"); name && !name->string.empty())
                    data->names.push_back({instance.index, name->string});
            ++instances;
        }
    }
    if (instances == 0) fail("no triangles in the scene");
    std::erase_if(data->materials, [&](const GltfMaterialTracks& t) { return !material_handles.contains(t.material); });
    for (const GltfMaterialTracks& t : data->materials) initial.expect_changes(t.handle, t.changes());

    if (!own_camera && !data->camera_node) {
        data->camera.vfov_deg = 40.0f;
        data->camera.target = (low + high) * 0.5f;
        const float radius = std::max(0.5f * length(high - low), 1e-3f);
        data->camera.position = data->camera.target + vec3(0, 0, 1.1f * radius / std::sin(20.0f * kPi / 180.0f));
        data->warnings.push_back("no camera, framed around the geometry");
    }
    if (!own_camera) initial.set_camera(data->camera);
    result.data = data;
    return result;
}

std::function<scene::SceneDelta(float)> gltf_animation(std::shared_ptr<const GltfData> data) {
    return [data = std::move(data)](float t) { return pose(*data, t, t); };
}

void light_if_dark(scene::SceneSession& session, std::vector<std::string>& warnings) {
    const scene::SceneState& state = *session.current().state;
    if (state.sun.enabled && !is_black(state.sun.radiance)) return;
    for (const auto& slot : state.instances)
        if (slot.value && !is_black(state.materials[slot.value->material.index].value->emission)) return;
    session.commit(scene::SceneDelta().set_environment(vec3(0.8f)));
    warnings.push_back("no emissive surface, lit by a uniform environment instead");
}

hal::MemoryDemand memory_demand(const GltfScene& gltf) {
    hal::MemoryDemand demand;
    for (const GltfSkinned& s : gltf.data->skinned) {
        if (!s.animated) continue;
        demand.deforming_meshes.push_back(s.handle.index);
        if (!s.indices.empty()) demand.turning_meshes.push_back(s.handle.index);
    }
    for (const GltfMorphed& m : gltf.data->morphed)
        for (const auto handle : m.handles) demand.deforming_meshes.push_back(handle.index);
    return demand;
}

GltfScene load_gltf(const std::string& path) {
    scene::Builder builder;
    const GltfPart part = add_gltf(builder, path, false);
    builder.program.session.commit(builder.delta);
    if (!part.data->sun_node && !part.data->lamps_change()) light_if_dark(builder.program.session, part.data->warnings);  // else it may be off just now
    builder.program.evaluate = gltf_animation(part.data);
    return {std::move(builder.program), part.data};
}

}  // namespace sora::io
