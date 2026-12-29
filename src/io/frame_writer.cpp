#include "io/frame_writer.hpp"

#include <chrono>
#include <filesystem>
#include <utility>

#include "io/exr_writer.hpp"
#include "io/image_qa.hpp"
#include "io/io.hpp"
#include "io/qoi.hpp"

namespace sora::io {

namespace {

void write_aov(const std::string& path, const hal::RenderOutput& o, const hal::PixelArray<Vec3>& image) {
    if (path.empty()) return;
    if (std::filesystem::path(path).extension() == ".exr") write_exr(path, o.width, o.height, image);
    else write_hdr(path, image);
}

}  // namespace

FrameWriter::FrameWriter(std::uint32_t pending) : pending_(pending), thread_([this] { run(); }) {}

FrameWriter::~FrameWriter() {
    {
        const std::lock_guard lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

void FrameWriter::check() const {
    if (error_) std::rethrow_exception(error_);
}

hal::RenderOutput FrameWriter::acquire() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return jobs_.size() < pending_ || error_; });
    check();
    return {};
}

void FrameWriter::submit(hal::RenderOutput output, Files files, Prepare prepare) {
    if (!prepare && files.png.empty() && files.qoi.empty()) output.rgba8 = {};
    if (!prepare && files.hdr.empty() && files.exr.empty()) output.linear = {};
    {
        const std::lock_guard lock(mutex_);
        jobs_.push_back({std::move(output), std::move(files), std::move(prepare)});
    }
    changed_.notify_all();
}

std::vector<double> FrameWriter::finish() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return jobs_.empty() || error_; });
    check();
    return std::exchange(milliseconds_, {});
}

void FrameWriter::run() {
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [this] { return !jobs_.empty() || stop_; });
        if (jobs_.empty()) return;
        Job& job = jobs_.front();  // submit() only appends, which leaves this one in place
        lock.unlock();
        auto start = std::chrono::steady_clock::now();
        std::exception_ptr error;
        try {
            if (job.prepare) job.prepare(job.output);
            start = std::chrono::steady_clock::now();
            const hal::RenderOutput& o = job.output;
            if (!job.files.png.empty()) write_png(job.files.png, o.width, o.height, o.rgba8);
            if (!job.files.qoi.empty()) write_qoi(job.files.qoi, o.width, o.height, o.rgba8);
            if (!job.files.hdr.empty()) write_hdr(job.files.hdr, o.linear);
            if (!job.files.exr.empty()) {
                const bool layers = job.files.exr_layers;
                write_exr(job.files.exr, o.width, o.height, o.linear,
                          layers ? std::span<const Vec3>(o.albedo) : std::span<const Vec3>(),
                          layers ? std::span<const Vec3>(o.normal) : std::span<const Vec3>());
            }
            write_aov(job.files.albedo, o, o.albedo);
            write_aov(job.files.normal, o, o.normal);
            if (!job.files.clay.empty()) {
                const auto clay = clay_rgba8(o.width, o.height, o.normal);
                if (std::filesystem::path(job.files.clay).extension() == ".qoi")
                    write_qoi(job.files.clay, o.width, o.height, clay);
                else write_png(job.files.clay, o.width, o.height, clay);
            }
        } catch (...) {
            error = std::current_exception();
        }
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        lock.lock();
        milliseconds_.push_back(elapsed.count());
        jobs_.pop_front();
        error_ = error;
        changed_.notify_all();
        if (error_) return;
    }
}

}  // namespace sora::io
