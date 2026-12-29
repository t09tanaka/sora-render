// The albedo and normal images of the path tracing mode, the OpenEXR writer, and the build without
// OpenImageDenoise.
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>

#include "hal/denoise.hpp"
#include "io/exr_writer.hpp"
#include "test_util.hpp"

using namespace sora;

namespace {

float from_half(std::uint16_t h) {
    const int exponent = (h >> 10) & 31, mantissa = h & 1023;
    const float sign = (h & 0x8000) ? -1.0f : 1.0f;
    if (exponent == 31) return mantissa ? std::nanf("") : sign * std::numeric_limits<float>::infinity();
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    return sign * std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
}

void halves_are_the_nearest() {
    for (float exact : {0.0f, 0.5f, 1.0f, 10.0f, -2.25f, 65504.0f, 0x1p-14f, 0x1p-24f})
        CHECK(from_half(io::half_from_float(exact)) == exact);
    CHECK(io::half_from_float(1.0f) == 0x3c00);
    CHECK(io::half_from_float(1.0f + 0x1p-11f) == 0x3c00);  // a tie, to even
    CHECK(io::half_from_float(1.0f + 0x3p-11f) == 0x3c02);
    CHECK(io::half_from_float(2.0f - 0x1p-12f) == 0x4000);  // into the next exponent
    CHECK(io::half_from_float(1e9f) == 0x7bff);
    CHECK(io::half_from_float(-std::numeric_limits<float>::infinity()) == 0xfbff);
    CHECK(std::isnan(from_half(io::half_from_float(std::nanf("")))));
}

// A reader that shares nothing with the writer, for the files that the writer makes.
struct Exr {
    std::uint32_t width = 0, height = 0;
    std::vector<std::string> names;  // as in the file
    std::map<std::string, std::vector<float>> channels;
};

Exr read_exr(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::size_t at = 0;
    const auto number = [&](auto value) {
        std::memcpy(&value, data.data() + at, sizeof value);
        at += sizeof value;
        return value;
    };
    const auto name = [&] {
        std::string s = data.c_str() + at;
        at += s.size() + 1;
        return s;
    };
    Exr exr;
    CHECK(data.size() > 8);
    CHECK(number(std::int32_t{}) == 20000630);
    CHECK(number(std::int32_t{}) == 2);
    std::map<std::string, std::string> types;
    for (std::string attribute = name(); !attribute.empty(); attribute = name()) {
        types[attribute] = name();
        const auto size = static_cast<std::size_t>(number(std::int32_t{}));
        const std::size_t end = at + size;
        if (attribute == "channels") {
            for (std::string channel = name(); !channel.empty(); channel = name()) {
                exr.names.push_back(channel);
                CHECK(number(std::int32_t{}) == 1);  // half
                number(std::int32_t{});
                CHECK(number(std::int32_t{}) == 1 && number(std::int32_t{}) == 1);
            }
        } else if (attribute == "compression") {
            CHECK(data[at] == 0);
        } else if (attribute == "dataWindow") {
            CHECK(number(std::int32_t{}) == 0 && number(std::int32_t{}) == 0);
            exr.width = static_cast<std::uint32_t>(number(std::int32_t{})) + 1;
            exr.height = static_cast<std::uint32_t>(number(std::int32_t{})) + 1;
        }
        at = end;
    }
    for (const char* required : {"channels", "compression", "dataWindow", "displayWindow", "lineOrder", "pixelAspectRatio",
                                 "screenWindowCenter", "screenWindowWidth"})
        CHECK(types.count(required) == 1);
    std::vector<std::uint64_t> offsets;
    for (std::uint32_t y = 0; y < exr.height; ++y) offsets.push_back(number(std::uint64_t{}));
    for (std::uint32_t y = 0; y < exr.height; ++y) {
        CHECK(offsets[y] == at);
        CHECK(number(std::int32_t{}) == static_cast<std::int32_t>(y));
        CHECK(number(std::int32_t{}) == static_cast<std::int32_t>(exr.width * exr.names.size() * 2));
        for (const std::string& channel : exr.names)
            for (std::uint32_t x = 0; x < exr.width; ++x)
                exr.channels[channel].push_back(from_half(number(std::uint16_t{})));
    }
    CHECK(at == data.size());
    return exr;
}

void exr_holds_what_was_written() {
    const auto directory = std::filesystem::temp_directory_path() / "sora_test_exr";
    std::filesystem::remove_all(directory);
    const std::string path = (directory / "nested" / "image.exr").string();
    const std::vector<Vec3> rgb = {{0.0f, 0.5f, 1.0f}, {10.0f, 0.0f, 0.5f}, {1.0f, 10.0f, 0.0f},
                                   {0.5f, 1.0f, 10.0f}, {2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f}};
    std::vector<Vec3> albedo, normal;
    for (Vec3 c : rgb) albedo.push_back(c * 0.0625f), normal.push_back(-c);

    io::write_exr(path, 3, 2, rgb);
    Exr exr = read_exr(path);
    CHECK(exr.width == 3 && exr.height == 2);
    CHECK((exr.names == std::vector<std::string>{"B", "G", "R"}));

    io::write_exr(path, 3, 2, rgb, albedo, normal);
    exr = read_exr(path);
    CHECK((exr.names == std::vector<std::string>{"B", "G", "R", "albedo.B", "albedo.G", "albedo.R", "normal.X",
                                                 "normal.Y", "normal.Z"}));
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        CHECK(exr.channels["R"][i] == rgb[i].x && exr.channels["G"][i] == rgb[i].y && exr.channels["B"][i] == rgb[i].z);
        CHECK(exr.channels["albedo.R"][i] == albedo[i].x && exr.channels["albedo.G"][i] == albedo[i].y &&
              exr.channels["albedo.B"][i] == albedo[i].z);
        CHECK(exr.channels["normal.X"][i] == normal[i].x && exr.channels["normal.Y"][i] == normal[i].y &&
              exr.channels["normal.Z"][i] == normal[i].z);
    }
    CHECK(test::throws([&] { io::write_exr(path, 4, 2, rgb); }));
    CHECK(test::throws([&] { io::write_exr(path, 3, 2, rgb, std::span<const Vec3>(albedo).first(3)); }));
    std::filesystem::remove_all(directory);
}

#if defined(SORA_HAS_METAL)

hal::RenderConfig small(bool aov) {
    hal::RenderConfig config;
    config.width = 96;
    config.height = 54;
    config.spp = 8;
    config.aov = aov;
    return config;
}

hal::RenderOutput render(hal::RenderBackend& backend, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    return out;
}

// Largest difference of any channel.
float apart(const hal::PixelArray<Vec3>& a, const hal::PixelArray<Vec3>& b) {
    CHECK(a.size() == b.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const Vec3 d = a[i] - b[i];
        worst = std::max({worst, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
    }
    return worst;
}

// Mean difference of the channels, and the pixels of which one differs by more than rounding.
std::pair<double, std::size_t> spread(const hal::PixelArray<Vec3>& a, const hal::PixelArray<Vec3>& b) {
    double sum = 0.0;
    std::size_t off = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const Vec3 d = a[i] - b[i];
        sum += std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
        off += std::max({std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)}) > 1e-4f;
    }
    return {sum / (3.0 * static_cast<double>(a.size())), off};
}

// Before anything else: what is allocated on the device counts against the budget of every later backend.
void aov_buffers_are_within_the_budget() {
    auto program = scene::make_builtin_scene("cornell");
    hal::RenderConfig config;
    config.width = 1024;
    config.height = 1024;
    config.spp = 1;
    config.max_bounces = 2;

    const char* before = std::getenv("SORA_MAX_GPU_MIB");
    const std::string saved = before ? before : "";
    std::uint64_t without = 0, with = 0;
    {
        auto probe = hal::make_metal_backend();
        probe->upload_snapshot(program.session.current());
        const auto& state = *program.session.current().state;
        without = probe->estimate_memory(config, state, {})->total();
        config.aov = true;
        with = probe->estimate_memory(config, state, {})->total();
    }
    // 24 bytes for every path and for every pixel.
    CHECK(with - without >= 2 * 24ull * 1024 * 1024 - (1 << 20));
    setenv("SORA_MAX_GPU_MIB", std::to_string((without >> 20) + 16).c_str(), 1);
    {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(program.session.current());
        config.aov = false;
        hal::RenderOutput out;
        backend->render(config, out);
        config.aov = true;
        std::string message;
        try {
            backend->render(config, out);
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        std::printf("budget guard: %s\n", message.c_str());
        CHECK(message.find("budget") != std::string::npos);
    }
    if (before) setenv("SORA_MAX_GPU_MIB", saved.c_str(), 1);
    else unsetenv("SORA_MAX_GPU_MIB");
}

void both_backends_see_the_same_surfaces() {
    auto gpu = hal::make_metal_backend();
    auto cpu = hal::make_cpu_backend();
    for (const std::string name : {"cornell", "multilight", "moving_shadow", "cinema_rain"}) {
        const auto snapshot = scene::make_builtin_scene(name).session.current();
        gpu->upload_snapshot(snapshot);
        cpu->upload_snapshot(snapshot);
        const auto a = render(*gpu, small(true)), b = render(*cpu, small(true));
        const float albedo = apart(a.albedo, b.albedo), normal = apart(a.normal, b.normal);
        std::printf("%-14s albedo max %.2e, normal max %.2e\n", name.c_str(), albedo, normal);
        if (name != "cinema_rain") {
            CHECK(albedo < 1e-5f);
            CHECK(normal < 1e-5f);
        } else {
            // Its surfaces are textured and fine: a sample near an edge may land on the other side of it in one of the
            // backends, as it does in the image itself. That may happen to a few pixels, and to no more.
            for (const auto& [mean, off] : {spread(a.albedo, b.albedo), spread(a.normal, b.normal)}) {
                std::printf("%-14s mean %.2e, %zu pixels off\n", name.c_str(), mean, off);
                CHECK(mean < 1e-5);
                CHECK(off <= a.albedo.size() / 1000);
            }
        }

        // Asking for them changes nothing else, and not asking afterwards leaves none behind.
        for (hal::RenderBackend* backend : {gpu.get(), cpu.get()}) {
            const auto plain = render(*backend, small(false)), full = render(*backend, small(true));
            hal::RenderOutput again = full;
            backend->render(small(false), again);
            CHECK(plain.albedo.empty() && plain.normal.empty() && again.albedo.empty() && again.normal.empty());
            CHECK(std::memcmp(plain.linear.data(), full.linear.data(), plain.linear.size() * sizeof(Vec3)) == 0);
            CHECK(std::memcmp(plain.linear.data(), again.linear.data(), plain.linear.size() * sizeof(Vec3)) == 0);
            CHECK(std::memcmp(plain.rgba8.data(), full.rgba8.data(), plain.rgba8.size()) == 0);
        }

        // Batches of tiles and sample ranges add up to the same.
        hal::RenderConfig split = small(true);
        split.max_wave_rays = 1000;
        const auto parts = render(*gpu, split);
        CHECK(apart(parts.albedo, a.albedo) < 1e-5f && apart(parts.normal, a.normal) < 1e-5f);
    }
}

void the_images_say_what_they_should() {
    // The camera of the furnace looks past the sphere: there is nothing to describe.
    auto program = scene::make_builtin_scene("furnace");
    auto gpu = hal::make_metal_backend();
    gpu->upload_snapshot(program.session.current());
    hal::RenderConfig config = small(true);
    config.spp = 1;
    const auto out = render(*gpu, config);
    std::size_t hits = 0, misses = 0;
    for (std::size_t i = 0; i < out.normal.size(); ++i) {
        const float length_n = length(out.normal[i]);
        const Vec3 a = out.albedo[i];
        if (length_n == 0.0f) {
            ++misses;
            CHECK(a.x == 0.0f && a.y == 0.0f && a.z == 0.0f);
        } else {
            ++hits;
            CHECK(std::fabs(length_n - 1.0f) < 1e-5f);
            CHECK(a.x > 0.0f && a.x <= 1.0f);
        }
    }
    CHECK(hits > 0 && misses > 0);

    hal::RenderConfig fast = small(true);
    fast.mode = hal::RenderMode::kFast;
    hal::RenderOutput unused;
    CHECK(test::throws([&] { gpu->render(fast, unused); }));
}

// A frame in parts, as for motion blur, adds up the two images like the linear one.
void parts_of_a_shutter_add_up() {
    auto gpu = hal::make_metal_backend();
    auto cpu = hal::make_cpu_backend();
    hal::RenderOutput out[2];
    int k = 0;
    for (hal::RenderBackend* backend : {gpu.get(), cpu.get()}) {
        auto program = scene::make_builtin_scene("moving_shadow");
        const auto part = [&](float, float) { return scene::SceneDelta(); };
        hal::render_in_steps(*backend, program.session, small(true), 4, part, out[k++]);
    }
    CHECK(out[0].albedo.size() == 96 * 54);
    CHECK(apart(out[0].albedo, out[1].albedo) < 1e-5f && apart(out[0].normal, out[1].normal) < 1e-5f);
}

#endif

void without_oidn_the_answer_says_so() {
    if (hal::oidn_available()) return;
    hal::RenderOutput out;
    out.width = out.height = 2;
    out.linear.assign(4, vec3(1.0f));
    out.albedo = out.normal = out.linear;
    std::string message;
    try {
        hal::denoise_oidn(out);
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    CHECK(message.find("SORA_ENABLE_OIDN") != std::string::npos);
}

// The denoiser keeps its buffers and its filter from image to image. Nothing of one image may reach the next.
void oidn_keeps_its_filter() {
    if (!hal::oidn_available()) return;
    const auto image = [](std::uint32_t width, std::uint32_t height, float brightness) {
        hal::RenderOutput out;
        out.width = width;
        out.height = height;
        out.linear.resize(std::size_t{width} * height);
        out.albedo.assign(out.linear.size(), vec3(0.5f));
        out.normal.assign(out.linear.size(), vec3(0.0f, 0.0f, 1.0f));
        for (std::size_t i = 0; i < out.linear.size(); ++i)  // noise on a ramp
            out.linear[i] = vec3(brightness * (static_cast<float>(i % width) / width +
                                               0.3f * static_cast<float>((i * 2654435761u >> 7) % 1000) / 1000.0f));
        return out;
    };
    const auto denoised = [&](std::uint32_t width, std::uint32_t height, float brightness) {
        hal::RenderOutput out = image(width, height, brightness);
        hal::denoise_oidn(out);
        return out;
    };
    const auto roughness = [](const hal::RenderOutput& out) {
        double sum = 0.0, mean = 0.0;
        for (std::size_t i = 1; i < out.linear.size(); ++i) sum += std::fabs(out.linear[i].x - out.linear[i - 1].x);
        for (std::size_t i = 0; i < out.linear.size(); ++i) mean += out.linear[i].x;
        return sum / mean;
    };

    const std::uint64_t before = hal::oidn_filter_builds();
    const auto first = denoised(96, 64, 1.0f);
    CHECK(hal::oidn_filter_builds() == before + 1);
    CHECK(roughness(first) < 0.5 * roughness(image(96, 64, 1.0f)));
    const auto bright = denoised(96, 64, 40.0f);  // another exposure, which the filter has to find again
    const auto again = denoised(96, 64, 1.0f);
    CHECK(hal::oidn_filter_builds() == before + 1);
    CHECK(apart(again.linear, first.linear) < 1e-4f);
    CHECK(apart(bright.linear, first.linear) > 1.0f);

    const auto wide = denoised(128, 80, 1.0f);
    CHECK(hal::oidn_filter_builds() == before + 2);
    CHECK(roughness(wide) < 0.5 * roughness(image(128, 80, 1.0f)));
    const auto tall = denoised(64, 96, 1.0f);  // as many pixels as the first, in another shape
    CHECK(hal::oidn_filter_builds() == before + 3);
    CHECK(roughness(tall) < 0.5 * roughness(image(64, 96, 1.0f)));
    const auto back = denoised(96, 64, 1.0f);
    CHECK(hal::oidn_filter_builds() == before + 4);
    CHECK(apart(back.linear, first.linear) < 1e-4f);
}

}  // namespace

int main() {
#if defined(SORA_HAS_METAL)
    aov_buffers_are_within_the_budget();
    both_backends_see_the_same_surfaces();
    the_images_say_what_they_should();
    parts_of_a_shutter_add_up();
#endif
    halves_are_the_nearest();
    exr_holds_what_was_written();
    without_oidn_the_answer_says_so();
    oidn_keeps_its_filter();
    return test::finish();
}
