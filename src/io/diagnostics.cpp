#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "io/io.hpp"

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

}  // namespace

void write_text(const std::string& path, const std::string& text) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(path, std::ios::binary);
    file << text;
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
}

std::string diagnostics_json(const RunInfo& info, const hal::RenderStats& s) {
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
            .add("accumulate", s.stage_ms->accumulate)
            .add("tonemap", s.stage_ms->tonemap);
    for (const hal::KernelTime& k : s.kernel_ms) stages.add(k.name, k.ms);
    JsonObject root(0);
    root.add_string("backend", info.backend)
        .add_string("scene", info.scene)
        .add_string("mode", fast ? "fast" : "pt");
    if (fast) root.add("restir", info.config.restir).add("denoise", info.config.denoise);
    root.add("width", info.config.width)
        .add("height", info.config.height)
        .add("spp", info.config.spp)
        .add("mean_spp", static_cast<double>(s.samples) / (static_cast<double>(info.config.width) * info.config.height))
        .add("max_bounces", info.config.max_bounces)
        .add("seed", info.config.seed)
        .add("total_ms", info.total_ms)
        .add("setup_ms", info.setup_ms)
        .add("warmup_ms", info.warmup_ms)
        .add("render_ms", s.render_ms)
        .add("sync_ms", sync_ms)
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
        .add("tlas_builds", info.initial_upload.tlas_builds + info.frame_upload.tlas_builds)
        .add("waves", s.waves)
        .add("path_rays", s.path_rays)
        .add("shadow_rays", s.shadow_rays)
        .add("nan_count", s.nan_count)
        .add("inf_count", s.inf_count)
        .add("time_mismatch_count", s.time_mismatch_count)
        .add("mean_luminance", s.mean_luminance)
        .add("mrays_per_sec", s.render_ms > 0.0 ? static_cast<double>(rays) / (s.render_ms * 1e3) : 0.0);
    return root.str() + "\n";
}

}  // namespace sora::io
