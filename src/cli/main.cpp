// sora-cli: headless front end. Exit codes: 0 success, 1 runtime failure, 2 usage error,
// 3 rendered but the result contains NaN / Inf samples or inconsistent ray times.
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/builtin_scenes.hpp"
#include "hal/render_backend.hpp"
#include "io/io.hpp"

namespace {

constexpr const char* kUsage = R"(usage: sora-cli --scene <name> [options]
  --scene <furnace|cornell|multilight|moving_shadow>
  --backend <metal|cpu>        default: metal
  --width <px> --height <px>   default: 1280 x 720
  --spp <n>                    samples per pixel, default: 16
  --max-bounces <n>            scattering events per path, default: 8
  --out <file.png>             AgX tone-mapped image
  --out-hdr <file.bin>         linear float32 RGB, raw, row 0 at the top
  --seed <n>                   sampler seed, default: 1
  --frame <k>                  frame k of the 8-frame camera track (uses seed + k)
  --frames <n>                 frames 0..n-1 of the track in one process; output names get _0000
  --export-scene-json <file>   scene, materials and the whole camera track; renders nothing
                               unless an image or diagnostics output is also requested
  --diagnostics-json <file>    machine-readable statistics
  --shot-json <file>           camera, exposure_ev, spp, max_bounces, seed, time; wins over the flags
)";

struct UsageError {
    std::string message;
};

struct Options {
    std::string scene, backend = "metal", out, out_hdr, diagnostics, shot, export_scene;
    std::optional<std::uint32_t> frame, frames;
    sora::hal::RenderConfig config;
};

std::uint32_t parse_count(std::string_view flag, std::string_view text) {
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw UsageError{std::string(flag) + " expects a non-negative integer, got '" + std::string(text) + "'"};
    return value;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::fputs(kUsage, stdout);
            std::exit(0);
        }
        if (i + 1 >= argc) throw UsageError{"missing value or unknown option: " + std::string(flag)};
        const char* value = argv[++i];
        if (flag == "--scene") o.scene = value;
        else if (flag == "--backend") o.backend = value;
        else if (flag == "--width") o.config.width = parse_count(flag, value);
        else if (flag == "--height") o.config.height = parse_count(flag, value);
        else if (flag == "--spp") o.config.spp = parse_count(flag, value);
        else if (flag == "--max-bounces") o.config.max_bounces = parse_count(flag, value);
        else if (flag == "--out") o.out = value;
        else if (flag == "--diagnostics-json") o.diagnostics = value;
        else if (flag == "--shot-json") o.shot = value;
        else if (flag == "--out-hdr") o.out_hdr = value;
        else if (flag == "--seed") o.config.seed = parse_count(flag, value);
        else if (flag == "--frame") o.frame = parse_count(flag, value);
        else if (flag == "--frames") o.frames = parse_count(flag, value);
        else if (flag == "--export-scene-json") o.export_scene = value;
        else throw UsageError{"unknown option: " + std::string(flag)};
    }
    if (o.scene.empty()) throw UsageError{"--scene is required"};
    if (o.frame && o.frames) throw UsageError{"--frame and --frames are exclusive"};
    if (o.frame && *o.frame >= sora::scene::kTrackFrames) throw UsageError{"--frame must be below 8"};
    if (o.frames && (*o.frames == 0 || *o.frames > sora::scene::kTrackFrames))
        throw UsageError{"--frames must be in [1, 8]"};
    return o;
}

// image.png -> image_0003.png
std::string numbered(const std::string& path, std::uint32_t frame) {
    char suffix[16];
    std::snprintf(suffix, sizeof suffix, "_%04u", frame);
    std::filesystem::path p(path);
    const auto extension = p.extension();
    p.replace_extension();
    return p.string() + suffix + extension.string();
}

int run(Options o) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };

    const sora::io::Shot shot = o.shot.empty() ? sora::io::Shot{} : sora::io::load_shot(o.shot);
    if (shot.spp) o.config.spp = *shot.spp;
    if (shot.max_bounces) o.config.max_bounces = *shot.max_bounces;
    if (shot.seed) o.config.seed = *shot.seed;
    if (shot.exposure_ev) o.config.exposure_ev = *shot.exposure_ev;
    sora::hal::validate(o.config);

    auto program = sora::scene::make_builtin_scene(o.scene);
    sora::scene::SceneDelta delta = program.evaluate(shot.time.value_or(0.0f));
    sora::scene::Camera base = program.session.current().state->camera;
    if (shot.camera_position) base.position = *shot.camera_position;
    if (shot.camera_target) base.target = *shot.camera_target;
    if (shot.camera_up) base.up = *shot.camera_up;
    if (shot.camera_vfov_deg) base.vfov_deg = *shot.camera_vfov_deg;

    if (!o.export_scene.empty()) {
        std::vector<sora::scene::Camera> cameras;
        for (std::uint32_t k = 0; k < sora::scene::kTrackFrames; ++k)
            cameras.push_back(sora::scene::track_camera(base, k));
        // Export the state at the shot time without disturbing the session that renders.
        auto exported = sora::scene::make_builtin_scene(o.scene);
        const auto snapshot = exported.session.commit(exported.evaluate(shot.time.value_or(0.0f)));
        sora::io::write_text(o.export_scene, sora::io::scene_json(o.scene, *snapshot.state, o.config, cameras));
        if (o.out.empty() && o.out_hdr.empty() && o.diagnostics.empty()) return 0;
    }

    sora::io::RunInfo info;
    info.scene = o.scene;
    info.config = o.config;

    const auto start = Clock::now();
    auto backend = sora::hal::make_backend(o.backend);
    info.backend = backend->name();
    info.setup_ms = ms(Clock::now() - start);
    info.initial_upload = backend->upload_snapshot(program.session.current());
    double startup_ms = ms(Clock::now() - start);  // charged to the first frame only

    const std::uint32_t first = o.frame.value_or(0);
    const std::uint32_t count = o.frames.value_or(1);
    std::uint64_t invalid = 0;
    std::string frame_ms, frame_json;
    sora::hal::RenderOutput output;
    for (std::uint32_t k = first; k < first + count; ++k) {
        const bool tracked = o.frame || o.frames;
        sora::hal::RenderConfig config = o.config;
        if (tracked) config.seed = o.config.seed + k;  // fresh noise every frame, as in an animation

        const auto frame_start = Clock::now();
        delta.set_camera(tracked ? sora::scene::track_camera(base, k) : base);
        info.frame_upload = backend->upload_snapshot(program.session.commit(delta));
        backend->render(config, output);
        const double elapsed = ms(Clock::now() - frame_start);
        delta = {};

        info.config = config;
        info.total_ms = startup_ms + elapsed;
        const auto& s = output.stats;
        invalid += s.nan_count + s.inf_count + s.time_mismatch_count;
        if (!o.out.empty())
            sora::io::write_png(o.frames ? numbered(o.out, k) : o.out, output.width, output.height, output.rgba8);
        if (!o.out_hdr.empty()) sora::io::write_hdr(o.frames ? numbered(o.out_hdr, k) : o.out_hdr, output.linear);

        const char* separator = frame_json.empty() ? "" : ",";
        frame_ms += separator + std::to_string(elapsed);
        frame_json += separator + sora::io::diagnostics_json(info, s);
        info.initial_upload = {};
        info.setup_ms = startup_ms = 0.0;
    }

    // One frame keeps the plain diagnostics document; a sequence wraps them with per-frame times
    // (camera upload + render, file output excluded).
    const std::string json =
        o.frames ? "{\n\"frame_ms\": [" + frame_ms + "],\n\"frames\": [\n" + frame_json + "]\n}\n" : frame_json;
    if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
    std::fputs(json.c_str(), stdout);

    if (invalid > 0) {
        std::fprintf(stderr, "sora-cli: invalid samples were found, see the diagnostics\n");
        return 3;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const UsageError& e) {
        std::fprintf(stderr, "sora-cli: %s\n%s", e.message.c_str(), kUsage);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sora-cli: %s\n", e.what());
        return 1;
    }
}
