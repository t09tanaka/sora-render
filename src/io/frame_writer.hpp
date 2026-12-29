// Finishes and writes frames on a background thread, so that the GPU can start on the next one meanwhile.
#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hal/render_backend.hpp"

namespace sora::io {

class FrameWriter {
    static constexpr std::size_t kPending = 3;

public:
    // Images that exist at once at most: those that wait or are being written, and the one that is being rendered.
    static constexpr std::uint32_t kImages = kPending;
    // Where a frame goes; an empty path means that this kind of file is not wanted.
    struct Files {
        std::string png, qoi, hdr;
        std::string exr{};
        // Raw float32 as `hdr`, or an EXR file if the name ends in .exr.
        std::string albedo{}, normal{};
        bool exr_layers = false;  // the two are also layers of `exr`
        std::string clay{};       // PNG, or QOI if the name ends in .qoi; made from the normal image
    };

    // `pending`: images that exist at once at most, from 2 to kImages. With 2, rendering is one frame ahead.
    explicit FrameWriter(std::uint32_t pending = kImages);
    // Writes what is still waiting. Errors are lost here: call finish() to see them.
    ~FrameWriter();
    FrameWriter(const FrameWriter&) = delete;
    FrameWriter& operator=(const FrameWriter&) = delete;

    // An output to render into. If files take longer than frames, this waits until fewer than `pending` of
    // them are left. Throws the first error of the writing thread.
    hal::RenderOutput acquire();
    // Work on an image before its files are written, such as denoising. It runs on the writing thread, one frame
    // after another in the order of submit(), and what it throws is an error of that thread. All that it uses has
    // to outlive the writer.
    using Prepare = std::function<void(hal::RenderOutput&)>;
    // Lets go of an image as soon as it is written, or at once if nothing wants it, so that a backend can
    // render the next frame into the same memory.
    void submit(hal::RenderOutput output, Files files, Prepare prepare = {});
    // Waits for all files and returns the milliseconds that writing each submitted frame took, in order.
    // Throws the first error of the writing thread.
    std::vector<double> finish();

private:
    struct Job {
        hal::RenderOutput output;
        Files files;
        Prepare prepare;
    };

    void run();
    void check() const;

    const std::size_t pending_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job> jobs_;  // the first one is being written
    std::vector<double> milliseconds_;
    std::exception_ptr error_;
    bool stop_ = false;
    std::thread thread_;  // last, so that it starts after everything it uses
};

}  // namespace sora::io
