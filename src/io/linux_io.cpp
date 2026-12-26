// Linux counterparts of the ImageIO and Foundation entry points.
#include "io/io.hpp"

#include <json-c/json.h>
#include <png.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>

namespace sora::io {

void write_png(const std::string& path, std::uint32_t width, std::uint32_t height,
               std::span<const std::uint8_t> rgba8) {
    if (rgba8.size() != std::size_t{width} * height * 4) throw std::invalid_argument("write_png: size mismatch");
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;
    if (!png_image_write_to_file(&image, path.c_str(), 0, rgba8.data(), 0, nullptr))
        throw std::runtime_error("cannot write " + path + ": " + image.message);
}

namespace {

[[noreturn]] void bad(const std::string& key, const char* expected) {
    throw std::runtime_error("shot JSON: \"" + key + "\" " + expected);
}

double number(const std::string& key, json_object* obj) {
    if (!json_object_is_type(obj, json_type_int) && !json_object_is_type(obj, json_type_double))
        bad(key, "must be a number");
    const double v = json_object_get_double(obj);
    if (!std::isfinite(static_cast<float>(v))) bad(key, "must be finite");
    return v;
}

std::uint32_t integer(const std::string& key, json_object* obj) {
    const double v = number(key, obj);
    if (v < 0 || v > UINT32_MAX || v != std::floor(v)) bad(key, "must be a non-negative integer");
    return static_cast<std::uint32_t>(v);
}

Vec3 triple(const std::string& key, json_object* obj) {
    if (!json_object_is_type(obj, json_type_array) || json_object_array_length(obj) != 3)
        bad(key, "must be an array of three numbers");
    auto at = [&](int i) { return static_cast<float>(number(key, json_object_array_get_idx(obj, i))); };
    return vec3(at(0), at(1), at(2));
}

}  // namespace

scene::TextureDesc load_image(const std::string& path, bool) {
    throw std::runtime_error("cannot read " + path + ": image textures are only supported on macOS");
}

scene::Program load_scene(const std::string& path) {
    throw std::runtime_error("cannot read " + path + ": scene files are only supported on macOS");
}

Shot load_shot(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::string text(std::istreambuf_iterator<char>(file), {});
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(json_tokener_new(), json_tokener_free);
    if (!parser) throw std::bad_alloc();
    json_tokener_set_flags(parser.get(), JSON_TOKENER_STRICT);
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_tokener_parse_ex(parser.get(), text.c_str(), -1), json_object_put);
    if (json_tokener_get_error(parser.get()) != json_tokener_success ||
        !json_object_is_type(root.get(), json_type_object) || text.find('\0') != std::string::npos)
        throw std::runtime_error("shot JSON: expected a valid JSON object");

    Shot shot;
    json_object_object_foreach(root.get(), name, value) {
        const std::string key(name);
        if (key == "camera") {
            if (!json_object_is_type(value, json_type_object)) bad(key, "must be an object");
            json_object_object_foreach(value, sub, field) {
                const std::string k = std::string("camera.") + sub;
                if (k == "camera.position") shot.camera_position = triple(k, field);
                else if (k == "camera.target") shot.camera_target = triple(k, field);
                else if (k == "camera.up") shot.camera_up = triple(k, field);
                else if (k == "camera.vfov_deg") {
                    shot.camera_vfov_deg = static_cast<float>(number(k, field));
                    if (!(*shot.camera_vfov_deg > 0 && *shot.camera_vfov_deg < 180))
                        bad(k, "must be between 0 and 180");
                } else if (k == "camera.aperture") {
                    shot.aperture = static_cast<float>(number(k, field));
                    if (!(*shot.aperture >= 0)) bad(k, "must not be negative");
                } else if (k == "camera.f_stop") {
                    shot.f_stop = static_cast<float>(number(k, field));
                    if (!(*shot.f_stop > 0)) bad(k, "must be positive");
                } else if (k == "camera.focus_distance") shot.focus_distance = static_cast<float>(number(k, field));
                else if (k == "camera.aperture_blades") shot.aperture_blades = integer(k, field);
                else bad(k, "is not a known key");
            }
            if (shot.aperture && shot.f_stop) bad("camera.f_stop", "and aperture exclude each other");
        } else if (key == "exposure_ev") shot.exposure_ev = static_cast<float>(number(key, value));
        else if (key == "time") shot.time = static_cast<float>(number(key, value));
        else if (key == "spp") shot.spp = integer(key, value);
        else if (key == "max_bounces") shot.max_bounces = integer(key, value);
        else if (key == "seed") shot.seed = integer(key, value);
        else bad(key, "is not a known key");
    }
    return shot;
}

}  // namespace sora::io
