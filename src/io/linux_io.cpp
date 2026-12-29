// Linux counterparts of the ImageIO and Foundation entry points.
#include "io/io.hpp"
#include "io/scene_file.hpp"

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
    throw std::runtime_error("JSON: \"" + key + "\" " + expected);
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

// Does the text contain a NUL, as such or spelled \u0000? json-c ends keys there without a word.
bool has_nul(const std::string& json) {
    if (json.find('\0') != std::string::npos) return true;
    for (std::size_t i = json.find('\\'); i != std::string::npos; i = json.find('\\', i + 2))
        if (json.compare(i + 1, 5, "u0000") == 0) return true;
    return false;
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

scene::TextureDesc decode_image(std::span<const std::uint8_t>, bool, const std::string& name) {
    throw std::runtime_error("cannot read " + name + ": image textures are only supported on macOS");
}
bool can_decode_images() { return false; }

SceneFile load_scene_file(const std::string& path) {
    throw std::runtime_error("cannot read " + path + ": scene files are only supported on macOS");
}
scene::Program load_scene(const std::string& path) { return std::move(load_scene_file(path).scene.program); }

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
        !json_object_is_type(root.get(), json_type_object) || has_nul(text))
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
                else if (k == "camera.sensor_height_mm") shot.lens.sensor_height_mm = static_cast<float>(number(k, field));
                else if (k == "camera.focal_length_mm") shot.lens.focal_length_mm = static_cast<float>(number(k, field));
                else if (k == "camera.anamorphic_squeeze") shot.lens.anamorphic_squeeze = static_cast<float>(number(k, field));
                else if (k == "camera.catseye") shot.lens.catseye = static_cast<float>(number(k, field));
                else if (k == "camera.distortion_k1") shot.lens.distortion_k1 = static_cast<float>(number(k, field));
                else if (k == "camera.distortion_k2") shot.lens.distortion_k2 = static_cast<float>(number(k, field));
                else if (k == "camera.breathing") shot.lens.breathing = static_cast<float>(number(k, field));
                else if (k == "camera.handheld") shot.lens.handheld = static_cast<float>(number(k, field));
                else bad(k, "is not a known key");
            }
            if (shot.aperture && shot.f_stop) bad("camera.f_stop", "and aperture exclude each other");
            if (shot.camera_vfov_deg && shot.lens.focal_length_mm)
                bad("camera.focal_length_mm", "and vfov_deg exclude each other");
        } else if (key == "exposure_ev") shot.exposure_ev = static_cast<float>(number(key, value));
        else if (key == "time") shot.time = static_cast<float>(number(key, value));
        else if (key == "spp") shot.spp = integer(key, value);
        else if (key == "max_bounces") shot.max_bounces = integer(key, value);
        else if (key == "seed") shot.seed = integer(key, value);
        else if (key == "shutter_steps") shot.shutter_steps = integer(key, value);
        else if (key == "fps") {
            shot.fps = number(key, value);
            if (!valid_fps(*shot.fps)) bad(key, "must be from 1 to 1000");
        } else if (key == "shutter_angle") {
            shot.shutter_angle = static_cast<float>(number(key, value));
            if (!(*shot.shutter_angle >= 0 && *shot.shutter_angle <= 360)) bad(key, "must be from 0 to 360");
        } else bad(key, "is not a known key");
    }
    return shot;
}

LensProfile load_lens_profile(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    const std::string text(std::istreambuf_iterator<char>(file), {});
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(json_tokener_new(), json_tokener_free);
    if (!parser) throw std::bad_alloc();
    json_tokener_set_flags(parser.get(), JSON_TOKENER_STRICT);
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_tokener_parse_ex(parser.get(), text.c_str(), -1), json_object_put);
    if (json_tokener_get_error(parser.get()) != json_tokener_success ||
        !json_object_is_type(root.get(), json_type_object) || has_nul(text))
        throw std::runtime_error("lens profile JSON: expected a valid JSON object");

    LensProfile p;
    json_object_object_foreach(root.get(), name, value) {
        const std::string key(name);
        const auto real = [&] { return static_cast<float>(number(key, value)); };
        if (key == "name" || key == "comment") {
            if (!json_object_is_type(value, json_type_string)) bad(key, "must be a string");
        } else if (key == "sensor_height_mm") p.sensor_height_mm = real();
        else if (key == "focal_length_mm") p.focal_length_mm = real();
        else if (key == "f_stop") p.f_stop = real();
        else if (key == "focus_distance") p.focus_distance = real();
        else if (key == "aperture_blades") p.aperture_blades = integer(key, value);
        else if (key == "anamorphic_squeeze") p.anamorphic_squeeze = real();
        else if (key == "catseye") p.catseye = real();
        else if (key == "distortion_k1") p.distortion_k1 = real();
        else if (key == "distortion_k2") p.distortion_k2 = real();
        else if (key == "breathing") p.breathing = real();
        else if (key == "handheld") p.handheld = real();
        else bad(key, "is not a known key");
    }
    return p;
}

void in_memory_pool(const std::function<void()>& work) { work(); }

std::vector<BatchJob> load_batch(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    const std::string text(std::istreambuf_iterator<char>(file), {});
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(json_tokener_new(), json_tokener_free);
    if (!parser) throw std::bad_alloc();
    json_tokener_set_flags(parser.get(), JSON_TOKENER_STRICT);
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_tokener_parse_ex(parser.get(), text.c_str(), -1), json_object_put);
    if (json_tokener_get_error(parser.get()) != json_tokener_success ||
        !json_object_is_type(root.get(), json_type_array) || json_object_array_length(root.get()) == 0 ||
        text.find('\0') != std::string::npos || text.find("\\u0000") != std::string::npos)
        throw std::runtime_error("batch JSON: the root must be an array of jobs");
    std::vector<BatchJob> jobs;
    for (std::size_t i = 0; i < json_object_array_length(root.get()); ++i) {
        const std::string where = "batch JSON: job " + std::to_string(i) + ": ";
        json_object* item = json_object_array_get_idx(root.get(), i);
        if (!json_object_is_type(item, json_type_object)) throw std::runtime_error(where + "must be an object");
        BatchJob job;
        std::vector<std::string> extra;
        json_object_object_foreach(item, name, value) {
            const std::string key(name);
            const auto string = [&](json_object* v) -> std::string {
                if (!json_object_is_type(v, json_type_string)) throw std::runtime_error(where + key + " must be a string");
                return json_object_get_string(v);
            };
            if (key == "extra_args") {
                if (!json_object_is_type(value, json_type_array))
                    throw std::runtime_error(where + "extra_args must be an array of strings");
                for (std::size_t k = 0; k < json_object_array_length(value); ++k)
                    extra.push_back(string(json_object_array_get_idx(value, k)));
                continue;
            }
            const bool is_number = key == "frames" || key == "width" || key == "height" || key == "spp" ||
                                   key == "seed" || key == "warmup";
            if (!is_number && key != "scene" && key != "scene_file" && key != "gltf" && key != "out" &&
                key != "frame_range" && key != "mode")
                throw std::runtime_error(where + key + " is not a known key");
            std::string flag = "--" + key;
            for (char& c : flag)
                if (c == '_') c = '-';
            job.args.push_back(flag);
            if (is_number && !json_object_is_type(value, json_type_int) && !json_object_is_type(value, json_type_double))
                throw std::runtime_error(where + key + " must be a number");
            job.args.push_back(is_number ? std::string(json_object_get_string(value)) : string(value));
        }
        job.args.insert(job.args.end(), extra.begin(), extra.end());
        jobs.push_back(std::move(job));
    }
    return jobs;
}

}  // namespace sora::io
