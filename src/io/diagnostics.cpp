#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "io/io.hpp"
#include "sora/shared/tonemap.h"

namespace sora::io {

namespace {

// Writes one flat JSON object. Strings passed in are identifiers and need no escaping.
class JsonObject {
public:
    explicit JsonObject(int indent) : pad_(static_cast<std::size_t>(indent), ' ') {
        text_.imbue(std::locale::classic());
        text_.precision(9);
        text_ << "{";
    }
    template <class T>
    JsonObject& add(const char* key, const T& value) {
        text_ << (first_ ? "\n" : ",\n") << pad_ << "  \"" << key << "\": ";
        first_ = false;
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isfinite(value)) text_ << value;
            else text_ << "null";
        } else if constexpr (std::is_same_v<T, bool>) {
            text_ << (value ? "true" : "false");
        } else {
            text_ << value;
        }
        return *this;
    }
    JsonObject& add_string(const char* key, const std::string& value) { return add(key, "\"" + value + "\""); }
    std::string str() const { return text_.str() + "\n" + pad_ + "}"; }

private:
    std::ostringstream text_;
    std::string pad_;
    bool first_ = true;
};

// Text from anywhere, such as names in a file. JSON is UTF-8, so what is not becomes a question mark.
std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            char escape[8];
            std::snprintf(escape, sizeof escape, "\\u%04x", c);
            if (c == '"' || c == '\\') out += std::string("\\") + text[i];
            else out += c < 0x20 ? std::string(escape) : std::string(1, text[i]);
            ++i;
            continue;
        }
        const std::size_t size = c >= 0xc2 && c < 0xe0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
        bool valid = size > 0 && i + size <= text.size();
        std::uint32_t code = c & (0xffu >> (size + 1));
        for (std::size_t k = 1; valid && k < size; ++k) {
            const auto next = static_cast<unsigned char>(text[i + k]);
            valid = (next & 0xc0) == 0x80;
            code = code << 6 | (next & 0x3fu);
        }
        valid = valid && !(size == 3 && (code < 0x800 || (code >= 0xd800 && code < 0xe000))) &&
                !(size == 4 && (code < 0x10000 || code > 0x10ffff));
        out += valid ? text.substr(i, size) : "?";
        i += valid ? size : 1;
    }
    return out + "\"";
}

template <class T, class F>
std::string list(const std::vector<T>& items, F text) {
    std::string out;
    for (const T& item : items) out += (out.empty() ? "" : ", ") + text(item);
    return "[" + out + "]";
}

std::string lint_json(const std::vector<scene::LintIssue>& issues) {
    if (issues.empty()) return "{\"ok\": true}";
    constexpr std::size_t kMost = 20;
    std::vector<scene::LintIssue> shown = issues;
    std::stable_partition(shown.begin(), shown.end(), [](const scene::LintIssue& i) { return i.fatal; });
    shown.resize(std::min(shown.size(), kMost));
    std::string text = "{\"ok\": false, \"issues\": " + list(shown, [](const scene::LintIssue& i) {
        return "{\"code\": " + quoted(i.code) + ", \"fatal\": " + (i.fatal ? "true" : "false") +
               ", \"mesh\": " + std::to_string(i.mesh) + ", \"count\": " + std::to_string(i.count) + "}";
    });
    if (issues.size() > shown.size()) text += ", \"more\": " + std::to_string(issues.size() - shown.size());
    return text + "}";
}

std::string framing_json(const std::vector<FrameFraming>& frames) {
    const bool ok = std::all_of(frames.begin(), frames.end(), [](const FrameFraming& f) { return f.framing.ok; });
    return std::string("{\"ok\": ") + (ok ? "true" : "false") + ", \"frames\": " + list(frames, [](const FrameFraming& f) {
        const scene::Framing& g = f.framing;
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text.precision(4);
        text << "{\"frame\": " << f.frame << ", \"ok\": " << (g.ok ? "true" : "false") << ", \"bbox\": [" << g.bbox[0]
             << ", " << g.bbox[1] << ", " << g.bbox[2] << ", " << g.bbox[3] << "], \"fill\": " << g.fill
             << ", \"clipped_edges\": [";
        const char* separator = "";
        for (const auto& [clipped, name] : {std::pair{g.left, "left"}, std::pair{g.bottom, "bottom"},
                                            std::pair{g.right, "right"}, std::pair{g.top, "top"}})
            if (clipped) text << separator << "\"" << name << "\"", separator = ", ";
        text << "], \"behind_camera\": " << (g.behind ? "true" : "false")
             << ", \"near_clipped\": " << (g.near_clipped ? "true" : "false") << "}";
        return text.str();
    }) + "}";
}

void add_preflight(JsonObject& root, const Preflight& p) {
    root.add("warnings", list(p.warnings, quoted));
    root.add("dropped_features", list(p.dropped, [](const hal::DroppedFeature& d) {
        return "{\"feature\": " + quoted(d.feature) + ", \"detail\": " + quoted(d.detail) + "}";
    }));
    if (p.lint) root.add("lint", lint_json(*p.lint));
    if (p.framing) root.add("framing", framing_json(*p.framing));
    if (!p.memory) {
        root.add("memory_estimate", "null");
        return;
    }
    const hal::MemoryEstimate& m = *p.memory;
    JsonObject memory(2);
    memory.add("framebuffer_bytes", m.framebuffers)
        .add("path_state_bytes", m.path_state)
        .add("fast_state_bytes", m.fast_state)
        .add("texture_bytes", m.textures)
        .add("geometry_bytes", m.geometry)
        .add("acceleration_structure_bytes", m.acceleration_structures)
        .add("update_bytes", m.updates)
        .add("total_bytes", m.total())
        .add("budget_bytes", m.budget)
        .add("fits_budget", m.fits());
    root.add("memory_estimate", memory.str());
}

}  // namespace

std::optional<std::uint32_t> film_stock(const std::string& name) {
    if (name == "neutral") return kFilmNeutral;
    if (name == "vision_500t") return kFilmVision500T;
    if (name == "vision_250d") return kFilmVision250D;
    if (name == "bleach_bypass") return kFilmBleachBypass;
    if (name == "log") return kFilmLog;
    return {};
}

std::vector<std::string> Preflight::problems() const {
    std::vector<std::string> names;
    if (!dropped.empty()) names.push_back("dropped_features");
    if (memory && !memory->fits()) names.push_back("memory_budget");
    if (lint && std::any_of(lint->begin(), lint->end(), [](const scene::LintIssue& i) { return i.fatal; }))
        names.push_back("lint");
    if (framing && std::any_of(framing->begin(), framing->end(), [](const FrameFraming& f) { return !f.framing.ok; }))
        names.push_back("framing");
    return names;
}

std::string load_failure_json(const std::string& reason, bool refused) {
    const auto has = [&](const char* what) { return reason.find(what) != std::string::npos; };
    const char* code = has("non-finite") ? "nonfinite_vertices" : has("cannot read") ? "missing_file" : "load_failed";
    JsonObject root(0);
    root.add_string("status", refused ? "refused" : "failed")
        .add("problems", "[\"lint\"]")
        .add("lint", std::string("{\"ok\": false, \"issues\": [{\"code\": \"") + code +
                         "\", \"fatal\": true, \"detail\": " + quoted(reason) + "}]}");
    return root.str() + "\n";
}

std::string preflight_members(const Preflight& preflight) {
    JsonObject root(0);
    add_preflight(root, preflight);
    const std::string text = root.str();
    return text.substr(2, text.size() - 4);  // without the braces and the line breaks next to them
}

std::string preflight_json(const RunInfo& info, const Preflight& preflight, bool refused, const char* status) {
    JsonObject root(0);
    root.add_string("status", refused ? "refused" : status)
        .add("problems", list(preflight.problems(), quoted))
        .add_string("backend", info.backend)
        .add_string("scene", info.scene)
        .add_string("mode", info.config.mode == hal::RenderMode::kFast ? "fast" : "pt")
        .add("width", info.config.width)
        .add("height", info.config.height)
        .add("spp", info.config.spp);
    add_preflight(root, preflight);
    return root.str() + "\n";
}

void write_text(const std::string& path, const std::string& text) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(path, std::ios::binary);
    file << text;
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
}

std::string diagnostics_json(const RunInfo& info, const hal::RenderStats& s, const Preflight* preflight) {
    const double build_ms = info.initial_upload.build_ms + info.frame_upload.build_ms;
    const double sync_ms = info.frame_upload.build_ms;
    const bool fast = info.config.mode == hal::RenderMode::kFast;
    const std::uint64_t rays = s.path_rays + s.shadow_rays;
    JsonObject stages(2);
    stages.add("build", build_ms);
    if (s.stage_ms)
        stages.add("raygen", s.stage_ms->raygen)
            .add("trace", s.stage_ms->trace)
            .add("medium", s.stage_ms->medium)
            .add("shade", s.stage_ms->shade)
            .add("shadow", s.stage_ms->shadow)
            .add("fog_shadow", s.stage_ms->fog_shadow)
            .add("accumulate", s.stage_ms->accumulate)
            .add("tonemap", s.stage_ms->tonemap);
    for (const hal::KernelTime& k : s.kernel_ms) stages.add(k.name, k.ms);
    JsonObject root(0);
    root.add_string("backend", info.backend)
        .add_string("scene", info.scene)
        .add_string("mode", fast ? "fast" : "pt");
    if (fast) root.add("restir", info.config.restir).add("denoise", info.config.denoise);
    else root.add_string("sampler", info.config.sampler == kSamplerPcg     ? "pcg"
                                    : info.config.sampler == kSamplerSobol ? "sobol"
                                                                           : "blue-noise");
    if (info.config.adaptive)
        root.add("adaptive_min_spp", info.config.adaptive_min_spp).add("adaptive_threshold", info.config.adaptive_threshold);
    if (info.config.temporal) root.add("temporal", true);
    root.add("width", info.config.width)
        .add("height", info.config.height)
        .add("spp", info.config.spp)
        .add("mean_spp", static_cast<double>(s.samples) / (static_cast<double>(info.config.width) * info.config.height))
        .add("max_bounces", info.config.max_bounces)
        .add("seed", info.config.seed)
        .add("exposure_ev", info.config.exposure_ev)
        .add("total_ms", info.total_ms)
        .add("setup_ms", info.setup_ms)
        .add("warmup_ms", info.warmup_ms)
        .add("render_ms", s.render_ms)
        .add("sync_ms", sync_ms)
        .add("blas_ms", info.frame_upload.blas_ms)
        .add("trace_ms", s.trace_ms)
        .add("restir_ms", s.restir_ms)
        .add("denoise_ms", s.denoise_ms)
        .add("post_ms", s.post_ms)
        .add("fixed_ms", sync_ms + s.render_ms - s.trace_ms - s.restir_ms)
        .add("io_ms", info.io_ms)
        .add("stage_ms", stages.str())
        .add("peak_gpu_bytes", s.peak_gpu_bytes)
        .add("vertex_upload_bytes", info.initial_upload.vertex_upload_bytes + info.frame_upload.vertex_upload_bytes)
        .add("vertex_reupload_bytes",
             info.initial_upload.vertex_reupload_bytes + info.frame_upload.vertex_reupload_bytes)
        .add("texture_upload_bytes", info.initial_upload.texture_bytes + info.frame_upload.texture_bytes)
        .add("blas_builds", info.initial_upload.blas_builds + info.frame_upload.blas_builds)
        .add("blas_refits", info.initial_upload.blas_refits + info.frame_upload.blas_refits)
        .add("tlas_builds", info.initial_upload.tlas_builds + info.frame_upload.tlas_builds)
        .add("waves", s.waves)
        .add("path_rays", s.path_rays)
        .add("shadow_rays", s.shadow_rays)
        .add("nan_count", s.nan_count)
        .add("inf_count", s.inf_count)
        .add("time_mismatch_count", s.time_mismatch_count)
        .add("mean_luminance", s.mean_luminance)
        .add("clipped_white_pct", s.clipped_white_pct)
        .add("crushed_black_pct", s.crushed_black_pct)
        .add("mrays_per_sec", s.render_ms > 0.0 ? static_cast<double>(rays) / (s.render_ms * 1e3) : 0.0);
    if (preflight) add_preflight(root, *preflight);
    return root.str() + "\n";
}

}  // namespace sora::io
