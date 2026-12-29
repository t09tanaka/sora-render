// The checks of scripts/temporal_qa.py on frames as they are rendered: flashes, frozen runs and broken frames.
// The arithmetic is that of the script reading lossless frames with its built-in reader, so both report the same.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "sora/shared/vec.h"

namespace sora::scene {

class TemporalQa {
public:
    explicit TemporalQa(std::uint32_t freeze_frames = 15) : freeze_frames_(freeze_frames) {}

    // A written frame, in order. `number` is that of its file. `linear` may be empty; `invalid` says that the renderer
    // has counted NaN or infinite samples.
    void add(std::uint32_t number, std::uint32_t width, std::uint32_t height, std::span<const std::uint8_t> rgba8,
             std::span<const Vec3> linear, bool invalid = false);
    bool ok() const;
    // {"ok": ..., "frames": n, "flicker": [...], "frozen": [...], "abnormal": [...], "non_finite": [...]}
    std::string json() const;

private:
    struct Image {  // RGB, at the size at which frames are analysed
        std::vector<std::uint8_t> rgb;
    };
    struct Found {
        bool present = false;
        double level = 0.0;
        int x = 0, y = 0;
    };
    struct Candidate {
        std::size_t index;
        Found frame, tile;
    };
    struct Run {
        std::uint32_t start, end, length;
    };
    struct Abnormal {
        const char* kind;
        std::uint32_t start, end;
        std::size_t last;  // index of the newest frame of it
    };
    struct Flash {
        std::uint32_t frame;
        double ratio;
        int x, y;
    };

    std::vector<Flash> flicker() const;
    std::vector<Run> frozen() const;

    std::uint32_t freeze_frames_;
    std::uint32_t width_ = 0, height_ = 0;
    int small_width_ = 0, small_height_ = 0;
    std::vector<std::uint32_t> numbers_, non_finite_;
    std::vector<double> steps_, means_;  // between a frame and the one before: the worst tile, and the whole
    std::vector<Candidate> candidates_;
    std::vector<Abnormal> abnormal_;
    std::vector<Run> frozen_;  // runs that have ended
    std::size_t run_start_ = 0;
    std::vector<std::uint8_t> before_, previous_, last_diff_;
};

}  // namespace sora::scene
