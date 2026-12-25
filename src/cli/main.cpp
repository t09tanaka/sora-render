// sora-cli: headless front end. Exit codes: 0 success, 1 runtime failure, 2 usage error,
// 3 rendered but the result contains NaN / Inf samples or inconsistent ray times.
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>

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
  --diagnostics-json <file>    machine-readable statistics
  --shot-json <file>           overrides: camera, exposure_ev, spp, max_bounces, seed, time
)";

struct UsageError {
    std::string message;
};

struct Options {
    std::string scene, backend = "metal", out, diagnostics, shot;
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
        else throw UsageError{"unknown option: " + std::string(flag)};
    }
    if (o.scene.empty()) throw UsageError{"--scene is required"};
    return o;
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
    sora::io::RunInfo info;
    info.scene = o.scene;
    info.config = o.config;

    const auto start = Clock::now();
    auto backend = sora::hal::make_backend(o.backend);
    info.backend = backend->name();
    info.setup_ms = ms(Clock::now() - start);
    info.initial_upload = backend->upload_snapshot(program.session.current());

    sora::scene::SceneDelta delta = program.evaluate(shot.time.value_or(0.0f));
    sora::scene::Camera camera = program.session.current().state->camera;
    if (shot.camera_position) camera.position = *shot.camera_position;
    if (shot.camera_target) camera.target = *shot.camera_target;
    if (shot.camera_up) camera.up = *shot.camera_up;
    if (shot.camera_vfov_deg) camera.vfov_deg = *shot.camera_vfov_deg;
    delta.set_camera(camera);
    info.frame_upload = backend->upload_snapshot(program.session.commit(delta));

    sora::hal::RenderOutput output;
    backend->render(o.config, output);
    info.total_ms = ms(Clock::now() - start);

    if (!o.out.empty()) sora::io::write_png(o.out, output.width, output.height, output.rgba8);
    const std::string json = sora::io::diagnostics_json(info, output.stats);
    if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
    std::fputs(json.c_str(), stdout);

    const auto& s = output.stats;
    if (s.nan_count + s.inf_count + s.time_mismatch_count > 0) {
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
