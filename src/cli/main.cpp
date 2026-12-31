// sora-cli: headless front end. Exit codes: 0 success, 1 runtime failure, 2 usage error,
// 3 rendered but the result contains NaN / Inf samples or inconsistent ray times, 4 refused by --strict before
// rendering, or after it because of --check-temporal.
// `sora-cli spec [topic]` describes all of it briefly, for programs that drive this one.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/spec.hpp"
#include "core/asset_cache.hpp"
#include "core/builtin_scenes.hpp"
#include "core/review.hpp"
#include "core/temporal_qa.hpp"
#include "hal/denoise.hpp"
#include "hal/render_backend.hpp"
#include "io/contact_sheet.hpp"
#include "io/frame_writer.hpp"
#include "io/gltf_loader.hpp"
#include "io/image_qa.hpp"
#include "io/io.hpp"
#include "io/lut.hpp"
#include "io/scene_file.hpp"
#include "sora/shared/tonemap.h"

namespace {

#if defined(SORA_HAS_METAL)
constexpr auto kDefaultBackend = "metal";
#elif defined(SORA_HAS_CUDA)
constexpr auto kDefaultBackend = "cuda";
#else
constexpr auto kDefaultBackend = "cpu";
#endif

constexpr double kFps = 24.0;  // unless --fps or the shot file says otherwise

constexpr const char* kUsage = R"(usage: sora-cli (--scene <name> | --scene-file <file.json> | --gltf <file>) [options]
       sora-cli --batch <jobs.json> [--strict] [--check-temporal] [--freeze-frames n] [--cache-mib n]
       sora-cli spec [scene|camera|film|lighting|motion|qa]   a short description for agents
  --scene <furnace|cornell|multilight|moving_shadow|cinema_rain>
  --scene-file <file.json>     a scene of your own instead, see docs/SCENE_FILE.md; may contain a glTF file
  --gltf <file.glb|file.gltf>  scene, camera and animation of a glTF 2.0 file; frame k shows the
                               time k / fps
  --backend <metal|cuda|cpu>   default: metal on macOS, cuda when built on Linux, otherwise cpu
  --mode <pt|fast>             pt: unbiased path tracing, the default. fast: light samples reused
                               across frames and pixels, adaptive sampling and a denoiser; meant
                               for 1 to 4 spp, needs metal or cuda
  --restir <on|off>            fast mode: reuse of light samples, default: on
  --denoise <on|off|none|oidn> fast mode: on|off, its denoiser, history and extra samples, default: on.
                               pt mode: oidn runs OpenImageDenoise on the linear image before it is
                               displayed or written, and needs a build with SORA_ENABLE_OIDN; default: none
  --width <px> --height <px>   default: 1280 x 720
  --spp <n>                    samples per pixel, default: 16, or 1 with --mode fast, which takes
                               at most 1024
  --max-bounces <n>            scattering events per path, default: 8
  --out <file.png|file.qoi>    tone-mapped image (AgX unless --tone-map says otherwise); QOI is lossless too and much faster to write
  --out-qoi <file>             the same image as QOI, whatever the file is called
  --out-hdr <file.bin>         linear float32 RGB, raw, row 0 at the top
  --out-exr <file.exr>         linear RGB as OpenEXR, 16-bit half, uncompressed
  --aov <on|off>               pt mode: --out-exr also gets the layers albedo.R/G/B and normal.X/Y/Z of
                               the first surface, the normal in world space; default: off
  --out-albedo <file>          pt mode: those images on their own, raw float32 as --out-hdr, or EXR
  --out-normal <file>          (in R, G, B) if the name ends in .exr
  --out-clay <file>            pt mode: a grey picture of the shapes, lit by fixed lights whatever the scene's
                               lights and materials are; PNG, or QOI if the name ends in .qoi
  --tone-map <agx|film|standard>  display transform of --out and --out-qoi, default: agx. standard is plain
                               sRGB, cut off at 1: for drawings and pastels, whose colours it keeps
  --film-stock <name>          with --tone-map film: neutral (default), vision_500t, vision_250d,
                               bleach_bypass, or log (ARRI LogC for a print LUT). Uncalibrated
                               presets, not measurements of real film
  --film-gamut <rec709|awg3>   with --film-stock log: primaries of the light that goes into the curve;
                               awg3 is what LUTs for ARRI LogC3 expect, default: rec709
  --lut <file.cube>            look of --out and --out-qoi: 3D LUT for display-encoded colours
  --grain <strength>           look of --out and --out-qoi: film grain, 0 (default) to 1
  --bloom <strength>           look: glow around highlights, 0 (default) to 1
  --bloom-threshold <l>        luminance from which bloom and halation take light, default: 1
  --halation <strength>        look: wide red-orange glow of film around highlights, 0 to 1
  --vignette <strength>        look: cos^4 falloff towards the corners, 0 to 1
  --ca <strength>              look: lateral chromatic aberration, 0 to 1
  --lens-profile <file.json>   sensor and lens, see examples/lenses; flags and the shot file win
  --anamorphic <squeeze>       1 (default) to 4: oval bokeh, that much taller than wide
  --catseye <strength>         0 to 1: optical vignetting of the aperture towards the edges
  --distortion <k1>            radial distortion, radius 1 in the corners; negative is barrel.
                               --distortion-k2 <k2> is the next term. pt mode only
  --breathing <strength>       0 to 1: the view narrows as the focus comes closer
  --handheld <strength>        0 to 4: hand-held pan, tilt and roll, set by the frame number
  --shutter-angle <deg>        motion blur: the shutter is open for this part of a frame, 0 (default) to
                               360; film has 180. Needs --mode pt. Blurs the moves of the camera from
                               frame to frame and the animation of a glTF file
  --shutter-steps <n>          poses of skinned and morphed meshes while the shutter is open, 1 to 64, default: 8
  --aperture <radius>          thin lens of this radius in scene units, 0 (default) for a pinhole;
                               needs --mode pt
  --f-stop <n>                 the same as an f-number, scene units in metres
  --sensor <gate>              full_frame (24 mm high, default), super35 (14), aps_c (15.6) or a
                               height in mm
  --focal-length <mm>          decides the field of view from the sensor height
  --focus-distance <d>         distance of the sharp plane, default: that of the camera target
  --aperture-blades <n>        shape of the bokeh: 0 (default) round, 5 to 9 a polygon
  --seed <n>                   sampler seed, default: 1
  --sampler <pcg|sobol|blue-noise>  pt mode: where the random numbers come from, default: sobol. blue-noise is
                               Sobol points shared out among neighbouring pixels, which at 1 or 2 spp leaves less
                               noise after a blur; pcg is plain independent noise
  --frame <k>                  frame k of the camera track (uses seed + k)
  --frames <n>                 frames 0..n-1 of the track in one process; output names get _0000
  --frame-range <start>:<n>    n frames from `start` on, numbered likewise: part of a long sequence
  --fps <rate>                 frames per second of a glTF animation, of the shutter and of --handheld, 1 to
                               1000, default: 24; the camera track goes on by frames
  --warmup <n>                 fast mode: renders up to n frames before the first one, but does not
                               write them; a part of a sequence needs them to begin with a history
  --check-temporal             with --frames or --frame-range: flashes, frozen runs and broken frames, looked for
                               as the frames are rendered, in "temporal_qa" of the JSON; with --strict, exit 4
                               after they have been written
  --freeze-frames <n>          identical frames in a row that --check-temporal calls frozen, default: 15
  --export-scene-json <file>   scene, materials and the whole camera track; renders nothing
                               unless an image or diagnostics output is also requested
  --diagnostics-json <file>    machine-readable statistics
  --manifold-nee <on|off>      pt mode: light samples by way of glossy surfaces, for small lamps and
                               the sun. Slower, but without the bright dots that caustics leave;
                               the mean stays the same. Default: off
  --light-tree <on|off>        pt mode: choose lamps by where they are and which way they face, instead of by
                               their power alone; the mean stays the same, but for the cases in section 2.4 of
                               docs/RENDERING_CONTRACT.md. Default: on
  --texture-filter <on|off>    pt mode: look textures up over what a ray stands for, default: on.
                               off is for unfiltered references with many samples
  --texture-filter-spp <n>     pt mode: blur textures as an image of n samples per pixel does, so that images of
                               different --spp converge to the same one. Default: --spp
  --adaptive <on|off>          pt mode: --spp samples only for the pixels that need them, by the noise around them, and
                               fewer for the others; the mean stays the same. Not with --sampler blue-noise.
                               Default: off
  --adaptive-min-spp <n>       samples that every pixel gets, default: 4
  --adaptive-threshold <e>     noise at which a pixel is done, as a standard error on the scale of the displayed
                               image from 0 to 1, default: 0.02, or 0.035 with --denoise oidn. Lower is slower
                               and cleaner
  --temporal <on|off>          pt mode: frames of a sequence also count the light that the ones before have gathered on
                               the same surfaces, where it has not changed. Less noise for the same --spp, but no
                               longer without bias. Needs metal or cpu. Default: off
  --temporal-first-spp <n>     samples of the first of several frames, which has nothing to reuse, never adaptive;
                               default: twice --spp, or --spp with --adaptive on
  --profile <on|off>           time every stage (pt) or kernel (fast), which costs some speed;
                               default: off
  --batch <jobs.json>          renders the shots of an array of jobs in one process, one after another, and keeps
                               the images of their files between them. Keys of a job: scene, scene_file, gltf, out,
                               frames, frame_range, width, height, mode, spp, seed, warmup, extra_args (any other
                               flags). Prints one JSON summary; exit status that of the first job that failed
  --cache-mib <n>              host memory that --batch keeps images in, default: 2048; 0 keeps none
  --strict                     render nothing and exit with code 4 if the mode leaves out something that
                               the scene has, or if it needs more GPU memory than SORA_MAX_GPU_MIB allows
  --dry-run                    render nothing; report what would be left out and an estimate of the
                               GPU memory, as JSON
  --preview                    one quick image: 400 px wide, fast mode, or pt at 16 spp if the fast mode
                               would leave something out. Flags given win
  --contact-sheet <file.png>   front, left, back, top, 45 degrees and the camera in one image; --width and
                               --height are those of one view, default 400 x 225
  --lint                       report defects of the meshes and textures in the JSON; with --strict,
                               exit 4 for fatal ones
  --check-framing              report where the subject is on the screen; with --strict, exit 4 if it
                               leaves the safe area or is too small
  --subject <name>             what --check-framing and --contact-sheet take for the subject: instances
                               with this "name", or with this glTF node or mesh name; a comma-separated
                               list, may be repeated. Default: those with "subject": true, else a guess
  --safe <l,b,r,t>             safe area of --check-framing, 0,0 is the bottom left,
                               default: 0.05,0.05,0.95,0.95
  --min-fill <ratio>           share of the picture that the subject has to cover, default: 0.15
  --shot-json <file>           camera and lens, exposure_ev, spp, max_bounces, seed, time, fps,
                               shutter_angle, shutter_steps; wins over the flags
)";

struct UsageError {
    std::string message;
};

struct FrameRange {
    std::uint32_t first, count;
};

struct Options {
    std::string scene, scene_file, gltf, backend = kDefaultBackend, out, out_qoi, out_hdr, diagnostics, shot,
        export_scene, out_exr, out_albedo, out_normal, out_clay;
    bool strict = false, dry_run = false, exr_layers = false, oidn = false, denoise_none = false;
    sora::io::LookSettings look;
    std::optional<std::uint32_t> frame, frames;
    std::optional<FrameRange> range;  // also set by `frames`; output names are numbered
    std::uint32_t warmup = 0;
    bool preview = false, lint = false, check_framing = false, check_temporal = false;
    std::optional<std::uint32_t> freeze_frames;
    bool auto_mode = false;  // of a preview: fast, unless the scene turns out to need pt
    std::string contact_sheet;
    std::vector<std::string> subject;
    std::optional<sora::scene::FrameRules> rules;
    std::optional<std::uint32_t> spp;
    std::optional<bool> restir, denoise, texture_filter, manifold_nee, light_tree, adaptive, temporal;
    std::optional<std::uint32_t> sampler, texture_filter_spp, adaptive_min_spp, temporal_first_spp;
    std::optional<float> adaptive_threshold;
    std::optional<float> aperture, f_stop, focus_distance;
    std::optional<std::uint32_t> aperture_blades;
    std::optional<float> sensor_height, focal_length;
    std::string lens_profile;
    std::optional<float> anamorphic, catseye, distortion_k1, distortion_k2, breathing, handheld, shutter_angle;
    std::optional<std::uint32_t> shutter_steps;
    std::optional<double> fps;
    sora::hal::RenderConfig config;
};

// Appends the names of a comma-separated list.
void add_names(std::vector<std::string>& names, std::string_view flag, std::string_view text) {
    for (std::size_t start = 0;;) {
        const std::size_t comma = text.find(',', start);
        const std::string_view name = text.substr(start, comma - start);
        if (name.empty()) throw UsageError{std::string(flag) + " expects names, got '" + std::string(text) + "'"};
        names.emplace_back(name);
        if (comma == std::string_view::npos) return;
        start = comma + 1;
    }
}

std::uint32_t parse_count(std::string_view flag, std::string_view text) {
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw UsageError{std::string(flag) + " expects a non-negative integer, got '" + std::string(text) + "'"};
    return value;
}

FrameRange parse_range(std::string_view flag, std::string_view text) {
    const auto colon = text.find(':');
    if (colon == std::string_view::npos)
        throw UsageError{std::string(flag) + " expects <start>:<count>, got '" + std::string(text) + "'"};
    return {parse_count(flag, text.substr(0, colon)), parse_count(flag, text.substr(colon + 1))};
}

float parse_strength(std::string_view flag, const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !(value >= 0.0f && value <= 1.0f))
        throw UsageError{std::string(flag) + " expects a number from 0 to 1, got '" + text + "'"};
    return value;
}

float parse_non_negative(std::string_view flag, const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !(value >= 0.0f && value <= 1e9f))
        throw UsageError{std::string(flag) + " expects a non-negative number, got '" + text + "'"};
    return value;
}

float parse_sensor(std::string_view flag, const char* text) {
    const std::string_view name = text;
    if (name == "full_frame") return 24.0f;
    if (name == "super35") return 14.0f;
    if (name == "aps_c") return 15.6f;
    return parse_non_negative(flag, text);
}

float parse_number(std::string_view flag, const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !(value >= -1e9f && value <= 1e9f))
        throw UsageError{std::string(flag) + " expects a number, got '" + text + "'"};
    return value;
}

double parse_fps(std::string_view flag, const char* text) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !sora::io::valid_fps(value))
        throw UsageError{std::string(flag) + " expects a number from 1 to 1000, got '" + text + "'"};
    return value;
}

std::array<float, 4> parse_safe(std::string_view flag, const std::string& text) {
    std::array<float, 4> v{};
    std::size_t start = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto comma = text.find(',', start);
        if ((comma == std::string::npos) != (i == 3)) throw UsageError{std::string(flag) + " expects L,B,R,T, got '" + text + "'"};
        v[i] = parse_strength(flag, text.substr(start, comma - start).c_str());
        start = comma + 1;
    }
    if (!(v[0] < v[2] && v[1] < v[3])) throw UsageError{std::string(flag) + " expects L < R and B < T"};
    return v;
}

bool parse_switch(std::string_view flag, std::string_view text) {
    if (text == "on") return true;
    if (text == "off") return false;
    throw UsageError{std::string(flag) + " expects on or off, got '" + std::string(text) + "'"};
}

// Display settings: the flags win over the scene file.
void set_look(sora::hal::RenderConfig& config, const sora::io::LookSettings& flags, const sora::io::LookSettings& scene) {
    const std::string tone_map = flags.tone_map ? *flags.tone_map : scene.tone_map.value_or("agx");
    if (tone_map != "agx" && tone_map != "film" && tone_map != "standard")
        throw UsageError{"--tone-map expects agx, film or standard, got '" + tone_map + "'"};
    if (tone_map != "film") {
        if (flags.film_stock) throw UsageError{"--film-stock needs --tone-map film"};
        config.look.film = tone_map == "standard" ? sora::kFilmStandard : sora::kFilmOff;
    } else {
        const std::string name = flags.film_stock ? *flags.film_stock : scene.film_stock.value_or("neutral");
        const auto stock = sora::io::film_stock(name);
        if (!stock)
            throw UsageError{"--film-stock expects neutral, vision_500t, vision_250d, bleach_bypass or log, got '" + name + "'"};
        config.look.film = *stock;
    }
    if (flags.film_gamut && *flags.film_gamut != "rec709" && *flags.film_gamut != "awg3")
        throw UsageError{"--film-gamut expects rec709 or awg3, got '" + *flags.film_gamut + "'"};
    const bool log = config.look.film == sora::kFilmLog;
    if (flags.film_gamut && !log) throw UsageError{"--film-gamut needs --film-stock log"};
    if (log && (flags.film_gamut ? *flags.film_gamut : scene.film_gamut.value_or("rec709")) == "awg3")
        config.look.film = sora::kFilmLogAwg3;
    const auto set = [](float& target, std::optional<float> flag, std::optional<float> own) {
        if (flag || own) target = flag ? *flag : *own;
    };
    set(config.exposure_ev, flags.exposure_ev, scene.exposure_ev);
    set(config.look.grain, flags.grain, scene.grain);
    set(config.look.bloom, flags.bloom, scene.bloom);
    set(config.look.bloom_threshold, flags.bloom_threshold, scene.bloom_threshold);
    set(config.look.halation, flags.halation, scene.halation);
    set(config.look.vignette, flags.vignette, scene.vignette);
    set(config.look.chromatic_aberration, flags.chromatic_aberration, scene.chromatic_aberration);
    if (const std::string lut = flags.lut ? *flags.lut : scene.lut.value_or(""); !lut.empty())
        config.look.lut = std::make_shared<sora::hal::Lut3d>(sora::io::load_cube(lut));
}

std::uint32_t parse_sampler(std::string_view text) {
    if (text == "pcg") return sora::kSamplerPcg;
    if (text == "sobol") return sora::kSamplerSobol;
    if (text == "blue-noise") return sora::kSamplerBlueNoise;
    throw UsageError{"--sampler expects pcg, sobol or blue-noise, got '" + std::string(text) + "'"};
}

sora::hal::RenderMode parse_mode(std::string_view text) {
    if (text == "pt") return sora::hal::RenderMode::kPathTrace;
    if (text == "fast") return sora::hal::RenderMode::kFast;
    throw UsageError{"--mode expects pt or fast, got '" + std::string(text) + "'"};
}

Options parse(int argc, char** argv) {
    Options o;
    bool width_given = false, height_given = false, mode_given = false;
    const auto rules = [&o]() -> sora::scene::FrameRules& { return o.rules ? *o.rules : o.rules.emplace(); };
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::fputs(kUsage, stdout);
            std::exit(0);
        }
        if (flag == "--strict" || flag == "--dry-run") {
            (flag == "--strict" ? o.strict : o.dry_run) = true;
            continue;
        }
        if (flag == "--check-temporal") {
            o.check_temporal = true;
            continue;
        }
        if (flag == "--preview" || flag == "--lint" || flag == "--check-framing") {
            (flag == "--preview" ? o.preview : flag == "--lint" ? o.lint : o.check_framing) = true;
            continue;
        }
        if (i + 1 >= argc) throw UsageError{"missing value or unknown option: " + std::string(flag)};
        const char* value = argv[++i];
        if (flag == "--scene") o.scene = value;
        else if (flag == "--scene-file") o.scene_file = value;
        else if (flag == "--gltf") o.gltf = value;
        else if (flag == "--backend") o.backend = value;
        else if (flag == "--width") o.config.width = parse_count(flag, value), width_given = true;
        else if (flag == "--height") o.config.height = parse_count(flag, value), height_given = true;
        else if (flag == "--contact-sheet") o.contact_sheet = value;
        else if (flag == "--freeze-frames") o.freeze_frames = parse_count(flag, value);
        else if (flag == "--subject") add_names(o.subject, flag, value);
        else if (flag == "--safe") rules().safe = parse_safe(flag, value);
        else if (flag == "--min-fill") rules().min_fill = parse_strength(flag, value);
        else if (flag == "--spp") o.spp = parse_count(flag, value);
        else if (flag == "--max-bounces") o.config.max_bounces = parse_count(flag, value);
        else if (flag == "--out") o.out = value;
        else if (flag == "--out-qoi") o.out_qoi = value;
        else if (flag == "--out-exr") o.out_exr = value;
        else if (flag == "--out-albedo") o.out_albedo = value;
        else if (flag == "--out-normal") o.out_normal = value;
        else if (flag == "--out-clay") o.out_clay = value;
        else if (flag == "--aov") o.exr_layers = parse_switch(flag, value);
        else if (flag == "--lut") o.look.lut = value;
        else if (flag == "--grain") o.look.grain = parse_strength(flag, value);
        else if (flag == "--bloom") o.look.bloom = parse_strength(flag, value);
        else if (flag == "--bloom-threshold") o.look.bloom_threshold = parse_non_negative(flag, value);
        else if (flag == "--halation") o.look.halation = parse_strength(flag, value);
        else if (flag == "--vignette") o.look.vignette = parse_strength(flag, value);
        else if (flag == "--ca") o.look.chromatic_aberration = parse_strength(flag, value);
        else if (flag == "--aperture") o.aperture = parse_non_negative(flag, value);
        else if (flag == "--f-stop") o.f_stop = parse_non_negative(flag, value);
        else if (flag == "--focus-distance") o.focus_distance = parse_non_negative(flag, value);
        else if (flag == "--aperture-blades") o.aperture_blades = parse_count(flag, value);
        else if (flag == "--sensor") o.sensor_height = parse_sensor(flag, value);
        else if (flag == "--focal-length") o.focal_length = parse_non_negative(flag, value);
        else if (flag == "--tone-map") o.look.tone_map = value;
        else if (flag == "--film-stock") o.look.film_stock = value;
        else if (flag == "--film-gamut") o.look.film_gamut = value;
        else if (flag == "--lens-profile") o.lens_profile = value;
        else if (flag == "--anamorphic") o.anamorphic = parse_number(flag, value);
        else if (flag == "--catseye") o.catseye = parse_number(flag, value);
        else if (flag == "--distortion") o.distortion_k1 = parse_number(flag, value);
        else if (flag == "--distortion-k2") o.distortion_k2 = parse_number(flag, value);
        else if (flag == "--breathing") o.breathing = parse_number(flag, value);
        else if (flag == "--handheld") o.handheld = parse_number(flag, value);
        else if (flag == "--fps") o.fps = parse_fps(flag, value);
        else if (flag == "--shutter-angle") o.shutter_angle = parse_non_negative(flag, value);
        else if (flag == "--shutter-steps") o.shutter_steps = parse_count(flag, value);
        else if (flag == "--manifold-nee") o.manifold_nee = parse_switch(flag, value);
        else if (flag == "--light-tree") o.light_tree = parse_switch(flag, value);
        else if (flag == "--texture-filter") o.texture_filter = parse_switch(flag, value);
        else if (flag == "--adaptive") o.adaptive = parse_switch(flag, value);
        else if (flag == "--adaptive-min-spp") o.adaptive_min_spp = parse_count(flag, value);
        else if (flag == "--adaptive-threshold") o.adaptive_threshold = parse_non_negative(flag, value);
        else if (flag == "--temporal") o.temporal = parse_switch(flag, value);
        else if (flag == "--temporal-first-spp") o.temporal_first_spp = parse_count(flag, value);
        else if (flag == "--texture-filter-spp") o.texture_filter_spp = parse_count(flag, value);
        else if (flag == "--sampler") o.sampler = parse_sampler(value);
        else if (flag == "--profile") o.config.profile = parse_switch(flag, value);
        else if (flag == "--diagnostics-json") o.diagnostics = value;
        else if (flag == "--shot-json") o.shot = value;
        else if (flag == "--out-hdr") o.out_hdr = value;
        else if (flag == "--seed") o.config.seed = parse_count(flag, value);
        else if (flag == "--frame") o.frame = parse_count(flag, value);
        else if (flag == "--frames") o.frames = parse_count(flag, value);
        else if (flag == "--frame-range") o.range = parse_range(flag, value);
        else if (flag == "--warmup") o.warmup = parse_count(flag, value);
        else if (flag == "--export-scene-json") o.export_scene = value;
        else if (flag == "--mode") o.config.mode = parse_mode(value), mode_given = true;
        else if (flag == "--restir") o.restir = parse_switch(flag, value);
        else if (flag == "--denoise") {
            const std::string_view text = value;
            o.oidn = text == "oidn";
            o.denoise_none = text == "none";
            if (text == "on" || text == "off") o.denoise = text == "on";
            else if (text != "none" && text != "oidn")
                throw UsageError{"--denoise expects on, off, none or oidn, got '" + std::string(text) + "'"};
        }
        else throw UsageError{"unknown option: " + std::string(flag)};
    }
    if (!o.scene.empty() + !o.scene_file.empty() + !o.gltf.empty() != 1)
        throw UsageError{"exactly one of --scene, --scene-file and --gltf is required"};
    if (!o.gltf.empty() && !o.export_scene.empty())
        throw UsageError{"--export-scene-json needs --scene or --scene-file"};
    if (o.rules && !o.check_framing) throw UsageError{"--safe and --min-fill need --check-framing"};
    if (!o.subject.empty() && !o.check_framing && o.contact_sheet.empty())
        throw UsageError{"--subject needs --check-framing or --contact-sheet"};
    const bool quick = o.preview || !o.contact_sheet.empty();
    if (!o.contact_sheet.empty() &&
        !(o.out.empty() && o.out_qoi.empty() && o.out_hdr.empty() && o.out_exr.empty() && o.out_albedo.empty() &&
          o.out_normal.empty() && o.out_clay.empty() && o.export_scene.empty()))
        throw UsageError{"--contact-sheet writes its own image; ask for others in a run of their own"};
    if (!o.contact_sheet.empty() && o.temporal.value_or(false)) throw UsageError{"--contact-sheet has no frames before it to reuse"};
    if (quick) {
        // 16:9, whichever side is given.
        if (!width_given) o.config.width = height_given ? (o.config.height * 16 + 4) / 9 : 400;
        if (!height_given) o.config.height = (o.config.width * 9 + 8) / 16;
        const bool needs_pt = o.backend == "cpu" || o.shutter_angle.value_or(0.0f) > 0.0f || o.exr_layers || o.oidn ||
                              o.denoise_none || !o.out_albedo.empty() || !o.out_normal.empty() || !o.out_clay.empty() ||
                              o.manifold_nee || o.light_tree || o.texture_filter || o.texture_filter_spp || o.sampler || o.adaptive || o.temporal;
        const bool needs_fast = o.restir || o.denoise || o.warmup > 0;
        if (!mode_given && (needs_fast || !needs_pt)) {
            o.config.mode = sora::hal::RenderMode::kFast;
            o.auto_mode = !needs_fast;
        }
    }
    if (o.aperture && o.f_stop) throw UsageError{"--aperture and --f-stop both set the aperture"};
    if (o.f_stop && !(*o.f_stop > 0.0f)) throw UsageError{"--f-stop must be positive"};
    if (o.handheld && !(*o.handheld >= 0.0f && *o.handheld <= 4.0f))
        throw UsageError{"--handheld expects a number from 0 to 4"};
    if (o.shutter_angle && *o.shutter_angle > 360.0f) throw UsageError{"--shutter-angle expects a number from 0 to 360"};
    if (o.shutter_steps && (*o.shutter_steps == 0 || *o.shutter_steps > sora::io::kMaxShutterSteps))
        throw UsageError{"--shutter-steps expects a number from 1 to 64"};
    if (o.shutter_angle.value_or(0.0f) > 0.0f && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--shutter-angle needs --mode pt"};
    if ((o.restir || o.denoise) && o.config.mode != sora::hal::RenderMode::kFast)
        throw UsageError{"--restir and --denoise need --mode fast"};
    if (o.exr_layers && o.out_exr.empty()) throw UsageError{"--aov on needs --out-exr"};
    o.config.aov = o.exr_layers || o.oidn || !o.out_albedo.empty() || !o.out_normal.empty() || !o.out_clay.empty();
    if (o.config.aov && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--aov, --out-albedo, --out-normal, --out-clay and --denoise oidn need --mode pt"};
    if (o.denoise_none && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--denoise none is for --mode pt; the fast mode takes on or off"};
    o.config.spp = o.spp.value_or(o.config.mode != sora::hal::RenderMode::kFast ? o.config.spp : quick ? 4u : 1u);
    if (o.manifold_nee && o.config.mode == sora::hal::RenderMode::kFast) throw UsageError{"--manifold-nee needs --mode pt"};
    o.config.manifold_nee = o.manifold_nee.value_or(false);
    if (o.light_tree && o.config.mode == sora::hal::RenderMode::kFast) throw UsageError{"--light-tree needs --mode pt"};
    o.config.light_tree = o.light_tree.value_or(true);
    if (o.texture_filter && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--texture-filter needs --mode pt"};
    o.config.texture_filter = o.texture_filter.value_or(true);
    if (o.texture_filter_spp && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--texture-filter-spp needs --mode pt"};
    if (o.texture_filter_spp && !o.config.texture_filter)
        throw UsageError{"--texture-filter-spp has no use with --texture-filter off"};
    if (o.texture_filter_spp == 0u) throw UsageError{"--texture-filter-spp must be at least 1"};
    o.config.texture_filter_spp = o.texture_filter_spp.value_or(0);
    if (o.sampler && o.config.mode == sora::hal::RenderMode::kFast) throw UsageError{"--sampler needs --mode pt"};
    o.config.sampler = o.sampler.value_or(o.config.sampler);
    o.config.adaptive = o.adaptive.value_or(false);
    if (o.config.adaptive && o.config.mode == sora::hal::RenderMode::kFast) throw UsageError{"--adaptive needs --mode pt"};
    if (o.config.adaptive && o.config.sampler == sora::kSamplerBlueNoise)
        throw UsageError{"--adaptive on does not work with --sampler blue-noise, whose pixels depend on each other"};
    if ((o.adaptive_min_spp || o.adaptive_threshold) && !o.config.adaptive)
        throw UsageError{"--adaptive-min-spp and --adaptive-threshold need --adaptive on"};
    if (o.adaptive_min_spp && *o.adaptive_min_spp == 0) throw UsageError{"--adaptive-min-spp must be at least 1"};
    o.config.adaptive_min_spp = o.adaptive_min_spp.value_or(o.config.adaptive_min_spp);
    o.config.adaptive_threshold = o.adaptive_threshold.value_or(o.oidn ? 0.035f : o.config.adaptive_threshold);
    o.config.temporal = o.temporal.value_or(false);
    if (o.temporal && o.config.mode == sora::hal::RenderMode::kFast)
        throw UsageError{"--temporal needs --mode pt; the fast mode always reuses the frames before"};
    if (o.temporal_first_spp && !o.config.temporal) throw UsageError{"--temporal-first-spp needs --temporal on"};
    if (o.temporal_first_spp == 0u) throw UsageError{"--temporal-first-spp must be at least 1"};
    o.config.restir = o.restir.value_or(true);
    o.config.denoise = o.denoise.value_or(true);
    if (o.frame.has_value() + o.frames.has_value() + o.range.has_value() > 1)
        throw UsageError{"--frame, --frames and --frame-range are exclusive"};
    if (o.frames) o.range = FrameRange{0, *o.frames};
    if (o.range && o.range->count == 0) throw UsageError{"a sequence needs at least one frame"};
    if (o.range && o.range->count > UINT32_MAX - o.range->first) throw UsageError{"frame numbers must fit in 32 bits"};
    if (!o.contact_sheet.empty() && o.range && o.range->count > 1) throw UsageError{"--contact-sheet shows one frame"};
    if (o.warmup > 0 && o.config.mode != sora::hal::RenderMode::kFast) throw UsageError{"--warmup needs --mode fast"};
    if (o.check_temporal && (!o.range || !o.contact_sheet.empty()))
        throw UsageError{"--check-temporal needs --frames or --frame-range"};
    if (o.freeze_frames && !o.check_temporal) throw UsageError{"--freeze-frames needs --check-temporal"};
    if (o.freeze_frames && *o.freeze_frames < 2) throw UsageError{"--freeze-frames must be at least 2"};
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

sora::io::FrameWriter::Files output_files(const Options& o, std::uint32_t frame) {
    const auto name = [&](const std::string& path) { return path.empty() || !o.range ? path : numbered(path, frame); };
    sora::io::FrameWriter::Files files{name(o.out),        name(o.out_qoi),    name(o.out_hdr), name(o.out_exr),
                                       name(o.out_albedo), name(o.out_normal), o.exr_layers,
                                       name(o.out_clay)};
    if (std::filesystem::path(o.out).extension() == ".qoi") {
        files.qoi = files.png;
        files.png.clear();
        if (!o.out_qoi.empty()) throw UsageError{"--out and --out-qoi both ask for a QOI file"};
    }
    return files;
}

// The name of a file without its directory and extension, in characters that need no escaping.
std::string identifier(const std::string& path) {
    std::string name = std::filesystem::path(path).stem().string();
    for (char& c : name)
        if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-')) c = '_';
    return name;
}

// The slots of the instances that `names` ask for, or without any those that the scene file marks. Empty if neither:
// then it is for the scene to tell. A name that nothing has is refused, so that no check looks at something else.
std::vector<std::uint32_t> chosen_subject(const sora::io::SceneFile& scene, const std::vector<std::string>& names) {
    if (names.empty()) return scene.subjects;
    std::vector<sora::scene::InstanceName> known = scene.names;
    if (scene.scene.data) known.insert(known.end(), scene.scene.data->names.begin(), scene.scene.data->names.end());
    std::set<std::uint32_t> slots;
    for (const std::string& name : names) {
        bool found = false;
        for (const sora::scene::InstanceName& k : known)
            if (k.name == name) slots.insert(k.slot), found = true;
        if (found) continue;
        std::set<std::string> all;
        for (const sora::scene::InstanceName& k : known) all.insert(k.name);
        std::string list;
        std::size_t shown = 0;
        for (const std::string& other : all) {
            if (++shown > 20) {
                list += ", ...";
                break;
            }
            list += (list.empty() ? "" : ", ") + other;
        }
        throw UsageError{"--subject: no instance is named '" + name + "'" +
                         (all.empty() ? "; the scene names none" : "; there are: " + list)};
    }
    return {slots.begin(), slots.end()};
}

std::uint64_t invalid_samples(const sora::hal::RenderStats& s) {
    return s.nan_count + s.inf_count + s.time_mismatch_count;
}

std::string json_list(const std::vector<double>& values) {
    std::string list;
    for (double v : values) list += (list.empty() ? "" : ", ") + std::to_string(v);
    return "[" + list + "]";
}

// What a run has to say: the JSON goes to standard output, or to whoever runs several.
struct Report {
    bool keep = false;
    std::string temporal_qa;  // the object, if it was asked for
    void print(const std::string& json) const {
        if (!keep) std::fputs(json.c_str(), stdout);
    }
};

int run(Options o, Report& report) {
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };

    const sora::io::Shot shot = o.shot.empty() ? sora::io::Shot{} : sora::io::load_shot(o.shot);
    if (shot.spp) o.config.spp = *shot.spp;
    if (shot.max_bounces) o.config.max_bounces = *shot.max_bounces;
    if (shot.seed) o.config.seed = *shot.seed;
    output_files(o, 0);  // reports conflicting names before anything is rendered
    if (o.oidn && !sora::hal::oidn_available())
        throw std::runtime_error(
            "--denoise oidn: this build has no OpenImageDenoise; configure with -DSORA_ENABLE_OIDN=ON where it is "
            "installed, or denoise the file of --out-exr --aov on with scripts/denoise_exr_blender.py");

    // The scene file, or one that stands for whatever else was asked for.
    sora::io::SceneFile scene;
    if (o.scene_file.empty()) set_look(o.config, o.look, {});  // needs no scene to be checked
    try {
        if (!o.gltf.empty()) {
            scene.scene = sora::io::load_gltf(o.gltf);
            scene.own_camera = false;
            scene.warnings = scene.scene.data->warnings;
        } else if (!o.scene_file.empty()) {
            scene = sora::io::load_scene_file(o.scene_file);
            set_look(o.config, o.look, scene.look);
        } else {
            scene.scene.program = sora::scene::make_builtin_scene(o.scene);
        }
    } catch (const std::exception& e) {
        // Broken meshes and missing files do not make it into a scene; --lint still says what is wrong.
        if (!o.lint) throw;
        const std::string json = sora::io::load_failure_json(e.what(), o.strict);
        if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
        report.print(json);
        std::fprintf(stderr, "sora-cli: %s\n", e.what());
        return o.strict ? 4 : 1;
    }
    const std::vector<std::uint32_t> subject = chosen_subject(scene, o.subject);
    if (shot.exposure_ev) o.config.exposure_ev = *shot.exposure_ev;
    sora::hal::validate(o.config);
    for (const std::string& warning : scene.warnings)
        std::fprintf(stderr, "sora-cli: %s: %s\n", (o.gltf.empty() ? o.scene_file : o.gltf).c_str(), warning.c_str());
    const sora::io::GltfScene* const gltf = scene.scene.data ? &scene.scene : nullptr;
    const std::string scene_name = !o.gltf.empty() ? "gltf" : o.scene_file.empty() ? o.scene : identifier(o.scene_file);
    sora::scene::Program& program = scene.scene.program;
    // Other scenes are evaluated once; a glTF animation anew for every frame.
    sora::scene::SceneDelta delta;
    if (!gltf) delta = program.evaluate(shot.time.value_or(0.0f));
    const sora::io::LensProfile profile =
        o.lens_profile.empty() ? sora::io::LensProfile{} : sora::io::load_lens_profile(o.lens_profile);
    const float handheld = shot.lens.handheld.value_or(o.handheld.value_or(profile.handheld.value_or(0.0f)));
    if (!(handheld >= 0.0f && handheld <= 4.0f)) throw std::invalid_argument("handheld must be from 0 to 4");
    // Lens and camera of the scene, then the lens profile, the flags and the shot file.
    const auto with_shot = [&shot, &o, &profile](sora::scene::Camera camera) {
        const auto lens = [&camera](std::optional<float> aperture, std::optional<float> f_stop,
                                    std::optional<float> focus, std::optional<std::uint32_t> blades) {
            if (aperture) camera.aperture_radius = *aperture, camera.f_stop = 0.0f;
            if (f_stop) camera.f_stop = *f_stop;
            if (focus) camera.focus_distance = *focus;
            if (blades) camera.aperture_blades = *blades;
        };
        const auto set = [](float& field, std::optional<float> value) {
            if (value) field = *value;
        };
        const auto apply = [&camera, &set](const sora::io::LensProfile& p) {
            set(camera.sensor_height_mm, p.sensor_height_mm);
            set(camera.focal_length_mm, p.focal_length_mm);
            set(camera.anamorphic_squeeze, p.anamorphic_squeeze);
            set(camera.catseye, p.catseye);
            set(camera.distortion_k1, p.distortion_k1);
            set(camera.distortion_k2, p.distortion_k2);
            set(camera.breathing, p.breathing);
        };
        apply(profile);
        lens({}, profile.f_stop, profile.focus_distance, profile.aperture_blades);
        set(camera.sensor_height_mm, o.sensor_height);
        set(camera.focal_length_mm, o.focal_length);
        set(camera.anamorphic_squeeze, o.anamorphic);
        set(camera.catseye, o.catseye);
        set(camera.distortion_k1, o.distortion_k1);
        set(camera.distortion_k2, o.distortion_k2);
        set(camera.breathing, o.breathing);
        lens(o.aperture, o.f_stop, o.focus_distance, o.aperture_blades);
        lens(shot.aperture, shot.f_stop, shot.focus_distance, shot.aperture_blades);
        if (shot.camera_position) camera.position = *shot.camera_position;
        if (shot.camera_target) camera.target = *shot.camera_target;
        if (shot.camera_up) camera.up = *shot.camera_up;
        if (shot.camera_vfov_deg) camera.vfov_deg = *shot.camera_vfov_deg, camera.focal_length_mm = 0.0f;
        apply(shot.lens);
        if (shot.camera_position || shot.camera_target || shot.camera_up) camera.end.reset();
        if (const auto angle = shot.shutter_angle ? shot.shutter_angle : o.shutter_angle)
            camera.shutter_open = 0.0f, camera.shutter_close = *angle / 360.0f;
        // Its filter needs the camera to stand still, and nothing may blur without it.
        if (o.config.mode == sora::hal::RenderMode::kFast) camera.shutter_open = camera.shutter_close = 0.0f;
        return camera;
    };
    const std::uint32_t shutter_steps = shot.shutter_steps.value_or(o.shutter_steps.value_or(8));
    if (shutter_steps == 0 || shutter_steps > sora::io::kMaxShutterSteps)
        throw std::invalid_argument("shutter_steps must be from 1 to 64");
    sora::scene::Camera base = with_shot(program.session.current().state->camera);

    const double fps = shot.fps.value_or(o.fps.value_or(kFps));
    // The hand of the operator knows frames of 24 per second. `later` is in frames of this run.
    const auto handheld_at = [handheld, fps](const sora::scene::Camera& camera, std::uint32_t k, float later) {
        if (fps == kFps) return sora::scene::handheld_camera(camera, handheld, k, later);
        const double frame = k * kFps / fps, whole = std::floor(frame);
        return sora::scene::handheld_camera(camera, handheld, static_cast<std::uint32_t>(whole),
                                            static_cast<float>(frame - whole + static_cast<double>(later) * kFps / fps));
    };

    // The camera during frame k: from its pose at that frame to the one at the next.
    const auto camera_in_frame = [&base, &handheld_at](std::uint32_t k, bool tracked) {
        const auto at = [&](std::uint32_t frame) {
            sora::scene::Camera camera = tracked ? sora::scene::track_camera(base, frame) : base;
            if (frame > k && !tracked && base.end)
                camera.position = base.end->position, camera.target = base.end->target, camera.up = base.end->up;
            return handheld_at(camera, frame, 0.0f);
        };
        sora::scene::Camera camera = at(k);
        camera.end.reset();
        if (camera.shutter_close > 0.0f) camera.end = sora::scene::pose_of(at(k + 1));
        return camera;
    };

    const auto time_of = [&](std::uint32_t k) { return shot.time.value_or(static_cast<float>(k / fps)); };
    const auto frame_seconds = static_cast<float>(1.0 / fps);
    // A file knows where its camera is at any time, so it is asked for the very interval, not for whole frames.
    const auto file_camera = [&](std::uint32_t k, float open_sec, float close_sec) {
        const sora::scene::Camera own = gltf->camera_between(open_sec, close_sec);
        const auto at = [&](const sora::scene::CameraPose& pose, float sec) {
            sora::scene::Camera c = own;
            c.end.reset();
            c.position = pose.position, c.target = pose.target, c.up = pose.up;
            return handheld_at(with_shot(c), k, (sec - time_of(k)) / frame_seconds);
        };
        sora::scene::Camera part = at(sora::scene::pose_of(own), open_sec);
        part.end = sora::scene::pose_of(at(own.end.value_or(sora::scene::pose_of(own)), close_sec));
        part.shutter_open = 0.0f;
        part.shutter_close = close_sec > open_sec ? 1.0f : 0.0f;
        return part;
    };

    if (!o.export_scene.empty()) {
        if (gltf) throw std::invalid_argument("--export-scene-json does not know the animation of a glTF file");
        if (sora::scene::camera_lens(base).radius > 0.0f)
            throw std::invalid_argument("--export-scene-json has no thin lens");
        if (base.distortion_k1 != 0.0f || base.distortion_k2 != 0.0f)
            throw std::invalid_argument("--export-scene-json has no lens distortion");
        if (base.shutter_close > base.shutter_open) throw std::invalid_argument("--export-scene-json has no motion blur");
        std::vector<sora::scene::Camera> cameras;
        for (std::uint32_t k = 0; k < sora::scene::kTrackFrames; ++k)
            cameras.push_back(sora::scene::camera_at(camera_in_frame(k, true), base.shutter_open));
        // Export the state at the shot time without disturbing the session that renders. What was asked for decides
        // about its shutter, not the file.
        auto exported = o.scene_file.empty() ? sora::scene::make_builtin_scene(o.scene) : sora::io::load_scene(o.scene_file);
        exported.session.commit(exported.evaluate(shot.time.value_or(0.0f)));
        const auto snapshot = exported.session.commit(sora::scene::SceneDelta().set_camera(base));
        sora::io::write_text(o.export_scene, sora::io::scene_json(scene_name, *snapshot.state, o.config, cameras));
        if (o.out.empty() && o.out_qoi.empty() && o.out_hdr.empty() && o.out_exr.empty() && o.out_albedo.empty() &&
            o.out_normal.empty() && o.out_clay.empty() && o.diagnostics.empty())
            return 0;
    }

    struct Frame {
        sora::io::RunInfo info;
        sora::hal::RenderStats stats;
    };
    std::vector<Frame> frames;
    std::vector<double> frame_ms;
    std::uint64_t hidden_invalid = 0;
    sora::io::RunInfo info;
    info.scene = scene_name;

    const auto start = Clock::now();
    auto backend = sora::hal::make_backend(o.backend);
    info.backend = backend->name();
    const double setup_ms = ms_since(start);

    const FrameRange range = o.range.value_or(FrameRange{o.frame.value_or(0), 1});
    const std::uint32_t begin = range.first - std::min(o.warmup, range.first);
    // The first frame has no others to reuse, and takes more samples instead. Textures are to look the same in all of them.
    const std::uint32_t first_spp = o.config.temporal && range.count > 1 ? o.temporal_first_spp.value_or((o.config.adaptive ? 1 : 2) * o.config.spp) : 0;
    if (o.config.temporal && o.config.texture_filter_spp == 0) o.config.texture_filter_spp = o.config.spp;

    sora::io::Preflight preflight;
    preflight.warnings = scene.warnings;
    // The first frame, on a copy: with all of its shutter interval, things move that stand still as the file is loaded.
    const auto first_state = [&](sora::scene::SceneSession& probe) -> const sora::scene::SceneState& {
        const float opens = time_of(begin) + base.shutter_open * frame_seconds,
                    closes = time_of(begin) + base.shutter_close * frame_seconds;
        sora::scene::SceneDelta posed = gltf ? gltf->evaluate_between(opens, closes) : delta;
        if (gltf) {  // what is not there yet counts as well
            for (const auto& [instance, node] : gltf->data->blinking) posed.set_visible(instance, true);
            for (const auto& m : gltf->data->materials)
                if (m.changes().emission) posed.edit_material(m.handle, {.emission = sora::vec3(1.0f)});
        }
        return *probe.commit(posed).state;
    };
    // Puts a copy of the session into frame k as it is when the shutter opens, with the camera that sees it.
    const auto pose = [&](sora::scene::SceneSession& probe, std::uint32_t k) {
        const float opens = time_of(k) + base.shutter_open * frame_seconds;
        sora::scene::SceneDelta posed = gltf ? gltf->evaluate_between(opens, opens) : delta;
        posed.set_camera(scene.own_camera ? camera_in_frame(k, (o.frame || o.range) && !gltf) : file_camera(k, opens, opens));
        probe.commit(posed);
    };
    const auto dropped_now = [&] {
        sora::scene::SceneSession probe = program.session;
        const sora::scene::SceneState& state = first_state(probe);
        const sora::scene::Camera& own = program.session.current().state->camera;
        const auto angle = shot.shutter_angle ? shot.shutter_angle : o.shutter_angle;
        const bool open = angle ? *angle > 0.0f : own.shutter_close > own.shutter_open;
        const bool moves = own.end || (gltf ? gltf->data->moves() : o.frame || o.range) || handheld > 0.0f;
        return sora::hal::dropped_features(o.config, state, base, open && moves);
    };
    preflight.dropped = dropped_now();
    if (o.auto_mode && !preflight.dropped.empty()) {
        std::fprintf(stderr, "sora-cli: preview with --mode pt, as the fast mode would leave out %s\n",
                     preflight.dropped.front().feature.c_str());
        o.config.mode = sora::hal::RenderMode::kPathTrace;
        o.config.spp = shot.spp.value_or(o.spp.value_or(16));
        base = with_shot(program.session.current().state->camera);  // with its shutter, which the fast mode closes
        preflight.dropped = dropped_now();
    }
    {
        sora::scene::SceneSession probe = program.session;
        const sora::scene::SceneState& state = first_state(probe);
        if (o.lint) preflight.lint = sora::scene::lint(state);
        sora::hal::MemoryDemand demand;
        if (gltf) demand = sora::io::memory_demand(*gltf);
        demand.images = std::min(range.count, sora::io::FrameWriter::kImages);
        sora::hal::RenderConfig largest = o.config;
        largest.spp = std::max(o.config.spp, first_spp);
        preflight.memory = backend->estimate_memory(largest, state, demand);
        if (preflight.memory && !preflight.memory->fits())
            preflight.warnings.push_back(
                "this may need " + std::to_string(preflight.memory->total() >> 20) + " MiB of GPU memory, more than the " +
                std::to_string(preflight.memory->budget >> 20) + " MiB of the safety budget (SORA_MAX_GPU_MIB)");
        if (!preflight.memory && info.backend != "cpu")
            preflight.warnings.push_back("there is no estimate of the GPU memory for this backend");
    }
    if (o.check_framing) {
        sora::scene::SceneSession probe = program.session;
        preflight.framing.emplace();
        for (std::uint32_t k = range.first; k < range.first + range.count; ++k) {
            pose(probe, k);
            preflight.framing->push_back({k, sora::scene::check_framing(*probe.current().state, o.config.width, o.config.height,
                                                                        o.rules.value_or(sora::scene::FrameRules{}), subject)});
        }
    }
    for (const sora::hal::DroppedFeature& d : preflight.dropped)
        std::fprintf(stderr, "sora-cli: the fast mode leaves out %s: %s; --mode pt has it\n", d.feature.c_str(), d.detail.c_str());
    for (std::size_t i = scene.warnings.size(); i < preflight.warnings.size(); ++i)
        std::fprintf(stderr, "sora-cli: %s\n", preflight.warnings[i].c_str());
    const bool refused = o.strict && !preflight.problems().empty();
    if (refused || o.dry_run) {
        info.config = o.config;
        const std::string json = sora::io::preflight_json(info, preflight, refused);
        if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
        report.print(json);
        if (refused) std::fprintf(stderr, "sora-cli: refused by --strict, see the diagnostics\n");
        return refused ? 4 : 0;
    }

    if (!o.contact_sheet.empty()) {
        constexpr std::uint32_t kColumns = 3;
        sora::scene::SceneSession posed = program.session;
        pose(posed, range.first);
        const sora::scene::SceneState& world = *posed.current().state;
        const auto views = sora::scene::review_views(
            world, static_cast<float>(o.config.width) / static_cast<float>(o.config.height), subject);
        auto sheet = sora::io::make_sheet(o.config.width, o.config.height, kColumns, 2);
        std::uint64_t bad = 0;
        sora::hal::RenderConfig config = o.config;
        config.seed += o.frame || o.range ? range.first : 0;
        for (std::uint32_t i = 0; i < views.size(); ++i) {
            sora::scene::SceneSession session = posed;
            sora::scene::SceneDelta view;
            view.set_camera(views[i].camera);
            for (std::uint32_t slot : views[i].hidden) view.set_visible({slot, world.instances[slot].generation}, false);
            backend->upload_snapshot(session.commit(view));
            sora::hal::RenderOutput output;
            backend->render(config, output);
            bad += invalid_samples(output.stats);
            sora::io::place(sheet, config.width, config.height, i % kColumns, i / kColumns,
                            {output.rgba8.data(), output.rgba8.size()}, views[i].label);
        }
        sora::io::write_png(o.contact_sheet, sheet.width, sheet.height, sheet.rgba8);
        info.config = config;
        const std::string json = sora::io::preflight_json(info, preflight, false, "contact_sheet");
        if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
        report.print(json);
        return bad > 0 ? 3 : 0;
    }

    const auto upload_start = Clock::now();
    info.initial_upload = backend->upload_snapshot(program.session.current());
    const auto compile_start = Clock::now();
    {
        sora::hal::RenderConfig prepared = o.config;
        prepared.aov = o.config.aov || o.config.temporal;  // as render_in_steps() does it
        backend->prepare(prepared);
    }
    info.setup_ms = setup_ms + ms_since(compile_start);
    double startup_ms = setup_ms + ms_since(upload_start);  // charged to the first frame only

    const bool deforms = gltf && gltf->data->deforms();
    const auto sequence_start = Clock::now();
    std::optional<sora::scene::TemporalQa> temporal;
    if (o.check_temporal) temporal.emplace(o.freeze_frames.value_or(15));
    // In a sequence of the path tracing mode, what follows the rendering of a frame happens on the writing thread
    // while the GPU is at the next one. A denoiser that wants the GPU itself stays here, so that the two do not
    // compete for it and its memory.
    const bool behind = o.config.mode == sora::hal::RenderMode::kPathTrace && range.count > 1;
    const bool denoise_here = o.oidn && (!behind || sora::hal::oidn_uses_gpu());
    struct PostTimes {
        double denoise_ms = 0.0, develop_ms = 0.0, mean_luminance = 0.0;
        sora::io::Exposure exposure;
    };
    std::vector<PostTimes> post(o.oidn ? range.count : 0);  // of the written frames; never resized while in use
    const auto denoise = [&](sora::hal::RenderOutput& output, std::uint32_t k) {
        if (k < range.first) return sora::hal::denoise_oidn(output);  // a hidden frame: nobody asks what it took
        const auto start = Clock::now();
        sora::hal::denoise_oidn(output);
        post[k - range.first].denoise_ms = ms_since(start);
    };
    // The displayed image again, from the denoised linear one.
    const auto develop = [&](sora::hal::RenderOutput& output, std::uint32_t k, const sora::hal::RenderConfig& config,
                             const sora::CameraBasis& camera) {
        const auto start = Clock::now();
        sora::hal::develop(config, camera, output);
        if (k < range.first) return;
        post[k - range.first].develop_ms = ms_since(start);
        post[k - range.first].mean_luminance = output.stats.mean_luminance;
        post[k - range.first].exposure = sora::io::exposure_of({output.rgba8.data(), output.rgba8.size()});
    };
    const auto check_frame = [&temporal](const sora::hal::RenderOutput& output, std::uint32_t k) {
        if (temporal)  // before the writer takes the images away
            temporal->add(k, output.width, output.height, {output.rgba8.data(), output.rgba8.size()},
                          {output.linear.data(), output.linear.size()}, invalid_samples(output.stats) > 0);
    };
    // Denoising or checking behind the renderer may take longer than a frame does. Then the renderer is one frame ahead and
    // waits, instead of piling up images.
    const bool prepares = behind && (o.oidn || temporal);
    sora::io::FrameWriter writer(prepares ? 2 : sora::io::FrameWriter::kImages);  // after all that its thread uses
    for (std::uint32_t k = begin; k < range.first + range.count; ++k) {
        const bool tracked = o.frame || o.range;
        info.config = o.config;
        if (tracked) info.config.seed = o.config.seed + k;  // fresh noise every frame, as in an animation
        if (k == begin && first_spp != 0) {
            info.config.spp = first_spp;
            info.config.adaptive = false;
        }
        info.config.continues = k > begin;
        info.config.hidden = k < range.first;
        info.config.undeveloped = o.oidn;
        sora::hal::RenderOutput output = writer.acquire();

        const auto frame_start = Clock::now();
        const float time = time_of(k);
        // Whoever puts a glTF file into a scene file with a camera has aimed it at what moves there. The camera track, made
        // for scenes in which nothing does, would only shake it.
        const sora::scene::Camera camera = camera_in_frame(k, tracked && !gltf);
        const auto seconds = [&](float share) {
            return time + sora::f_lerp(base.shutter_open, base.shutter_close, share) * frame_seconds;
        };
        const std::vector<float> cuts = gltf && base.shutter_close > base.shutter_open
                                            ? gltf->shutter_cuts(seconds(0.0f), seconds(1.0f), shutter_steps)
                                            : std::vector<float>{0.0f, 1.0f};
        info.frame_upload = sora::hal::render_in_steps(
            *backend, program.session, info.config, cuts,
            [&](float from, float to) {
                if (gltf) delta = gltf->evaluate_between(seconds(from), seconds(to));
                delta.set_camera(scene.own_camera ? sora::scene::shutter_part(camera, from, to)
                                                  : file_camera(k, seconds(from), seconds(to)));
                return std::exchange(delta, {});
            },
            output, deforms ? sora::hal::PartOrder::kMiddleFirst : sora::hal::PartOrder::kByTime);
        sora::CameraBasis basis{};
        if (o.oidn) basis = sora::hal::make_frame_params(info.config, *program.session.current().state, 0).camera;
        if (denoise_here) denoise(output, k);
        if (o.oidn && !behind) develop(output, k, info.config, basis);
        const double elapsed_ms = ms_since(frame_start);
        if (info.config.hidden) {
            hidden_invalid += invalid_samples(output.stats);
            info.warmup_ms += elapsed_ms;
            startup_ms += elapsed_ms;
            continue;
        }

        if (!o.oidn) {  // the denoised image is looked at when it is developed
            const auto exposure = sora::io::exposure_of({output.rgba8.data(), output.rgba8.size()});
            output.stats.clipped_white_pct = exposure.clipped_white_pct;
            output.stats.crushed_black_pct = exposure.crushed_black_pct;
        }

        frame_ms.push_back(elapsed_ms);
        info.total_ms = startup_ms + elapsed_ms;
        frames.push_back({info, output.stats});
        info.initial_upload = {};
        info.setup_ms = info.warmup_ms = startup_ms = 0.0;
        sora::io::FrameWriter::Prepare prepare;
        if (prepares)  // the session moves on, so the camera and the config go along by value
            prepare = [&, k, basis, config = info.config](sora::hal::RenderOutput& image) {
                sora::io::in_memory_pool([&] {
                    if (o.oidn && !denoise_here) denoise(image, k);
                    if (o.oidn) develop(image, k, config, basis);
                    check_frame(image, k);
                });
            };
        else
            check_frame(output, k);  // nothing to do in a sequence that neither denoises nor checks
        writer.submit(std::move(output), output_files(o, k), std::move(prepare));
    }
    const std::vector<double> io_ms = writer.finish();
    const double sequence_ms = ms_since(sequence_start);

    std::uint64_t invalid = hidden_invalid;
    std::string frame_json;
    std::vector<double> behind_ms(frames.size(), 0.0);  // of each frame's work, what frame_ms leaves out
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (o.oidn) {  // known only now that the writing thread is done
            sora::hal::RenderStats& stats = frames[i].stats;
            stats.denoise_ms = post[i].denoise_ms;
            if (behind) behind_ms[i] = post[i].develop_ms + (denoise_here ? 0.0 : post[i].denoise_ms);
            stats.post_ms += post[i].develop_ms;
            stats.render_ms += post[i].denoise_ms + post[i].develop_ms;  // which has all parts in it, as in the fast mode
            stats.mean_luminance = post[i].mean_luminance;
            stats.clipped_white_pct = post[i].exposure.clipped_white_pct;
            stats.crushed_black_pct = post[i].exposure.crushed_black_pct;
        }
        invalid += invalid_samples(frames[i].stats);
        frames[i].info.io_ms = io_ms[i];
        frame_json += (i > 0 ? "," : "") + sora::io::diagnostics_json(frames[i].info, frames[i].stats, o.range ? nullptr : &preflight);
    }
    // One frame keeps the plain diagnostics document; a sequence wraps them with per-frame times.
    // frame_ms is camera upload + render. Files are written meanwhile, so io_ms is not part of it, and
    // sequence_ms, which covers everything from the first frame, hidden or not, to the last file, may be
    // below the sum. In a sequence of the path tracing mode with OIDN the writing thread tone-maps the denoised
    // image and, unless the denoiser uses the GPU, denoises. frame_ms leaves that out and behind_ms is exactly it, so that frame_ms
    // + behind_ms has every part of a frame once, whichever device denoises.
    if (temporal) report.temporal_qa = temporal->json();
    const std::string temporal_member = temporal ? "\"temporal_qa\": " + report.temporal_qa + ",\n" : "";
    const std::string json = o.range
                                 ? "{\n\"first_frame\": " + std::to_string(range.first) + ",\n\"frame_ms\": " +
                                       json_list(frame_ms) + ",\n\"behind_ms\": " + json_list(behind_ms) +
                                       ",\n\"io_ms\": " + json_list(io_ms) +
                                       ",\n\"sequence_ms\": " + std::to_string(sequence_ms) + ",\n" +
                                       sora::io::preflight_members(preflight) + ",\n" + temporal_member + "\"frames\": [\n" +
                                       frame_json + "]\n}\n"
                                 : frame_json;
    if (!o.diagnostics.empty()) sora::io::write_text(o.diagnostics, json);
    report.print(json);

    if (invalid > 0) {
        std::fprintf(stderr, "sora-cli: invalid samples were found, see the diagnostics\n");
        return 3;
    }
    if (o.strict && temporal && !temporal->ok()) {
        std::fprintf(stderr, "sora-cli: --check-temporal found something, see \"temporal_qa\"\n");
        return 4;
    }
    return 0;
}

std::string json_string(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\', out += c;
        else if (static_cast<unsigned char>(c) < 0x20) {
            char escape[8];
            std::snprintf(escape, sizeof escape, "\\u%04x", c);
            out += escape;
        } else out += c;
    }
    return out + "\"";
}

Options parse_args(std::vector<std::string> args) {
    std::string program = "sora-cli";
    std::vector<char*> argv{program.data()};
    for (std::string& a : args) argv.push_back(a.data());
    return parse(static_cast<int>(argv.size()), argv.data());
}

int run_batch(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    std::string file;
    std::vector<std::string> common;  // flags of every job
    std::uint32_t cache_mib = 2048;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--strict" || flag == "--check-temporal") {
            common.emplace_back(flag);
            continue;
        }
        if (flag != "--batch" && flag != "--freeze-frames" && flag != "--cache-mib")
            throw UsageError{"--batch takes only --strict, --check-temporal, --freeze-frames and --cache-mib; " +
                             std::string(flag) + " belongs in the jobs"};
        if (i + 1 >= argc) throw UsageError{"missing value: " + std::string(flag)};
        const char* value = argv[++i];
        if (flag == "--batch") file = value;
        else if (flag == "--cache-mib") cache_mib = parse_count(flag, value);
        else common.insert(common.end(), {"--freeze-frames", value});
    }

    const auto start = Clock::now();
    const std::vector<sora::io::BatchJob> jobs = sora::io::load_batch(file);
    // Every job is read before the first one is rendered, so that a mistake in the last one does not cost the others.
    std::vector<Options> options;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        std::vector<std::string> args = jobs[i].args;
        args.insert(args.end(), common.begin(), common.end());
        try {
            for (const std::string& a : args)
                if (a == "--help" || a == "-h" || a == "--batch") throw UsageError{a + " cannot be part of a job"};
            options.push_back(parse_args(std::move(args)));
        } catch (const UsageError& e) {
            throw UsageError{"job " + std::to_string(i) + ": " + e.message};
        }
    }

    sora::scene::AssetCache cache(std::uint64_t{cache_mib} << 20);
    sora::scene::AssetCache::install(&cache);
    std::string list;
    int exit_code = 0;
    for (std::size_t i = 0; i < options.size(); ++i) {
        std::fprintf(stderr, "sora-cli: job %zu of %zu\n", i + 1, options.size());
        Report report{true, {}};
        std::string error;
        int code = 1;
        const auto job_start = Clock::now();
        try {
            sora::io::in_memory_pool([&] { code = run(std::move(options[i]), report); });
        } catch (const UsageError& e) {
            code = 2, error = e.message;
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (!error.empty()) std::fprintf(stderr, "sora-cli: %s\n", error.c_str());
        if (exit_code == 0) exit_code = code;
        list += std::string(i > 0 ? ",\n" : "") + "{\"index\": " + std::to_string(i) +
                ", \"ok\": " + (code == 0 ? "true" : "false") + ", \"exit_code\": " + std::to_string(code) +
                ", \"ms\": " + std::to_string(ms_since(job_start));
        if (!error.empty()) list += ", \"error\": " + json_string(error);
        if (!report.temporal_qa.empty()) list += ", \"temporal_qa\": " + report.temporal_qa;
        list += "}";
    }
    sora::scene::AssetCache::install(nullptr);
    const sora::scene::AssetCache::Stats& s = cache.stats();
    const auto number = [](std::uint64_t n) { return std::to_string(n); };
    std::printf("{\n\"ok\": %s,\n\"total_ms\": %f,\n\"cache\": {%s},\n\"jobs\": [\n%s\n]\n}\n",
                exit_code == 0 ? "true" : "false", ms_since(start),
                ("\"image_hits\": " + number(s.image_hits) + ", \"image_misses\": " + number(s.image_misses) +
                 ", \"bake_hits\": " + number(s.bake_hits) + ", \"bake_misses\": " + number(s.bake_misses) +
                 ", \"evictions\": " + number(s.evictions) + ", \"bytes\": " + number(s.bytes))
                    .c_str(),
                list.c_str());
    return exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "spec") {
            const auto text = argc <= 3 ? sora::cli::spec_text(argc > 2 ? argv[2] : "") : std::nullopt;
            if (!text) throw UsageError{"spec takes one topic of scene, camera, film, lighting, motion and qa"};
            std::fwrite(text->data(), 1, text->size(), stdout);
            return 0;
        }
        for (int i = 1; i < argc; ++i)
            if (std::string_view(argv[i]) == "--batch") return run_batch(argc, argv);
        Report report;
        return run(parse(argc, argv), report);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "sora-cli: %s\n%s", e.message.c_str(), kUsage);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sora-cli: %s\n", e.what());
        return 1;
    }
}
