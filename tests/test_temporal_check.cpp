// TemporalQa, the in-memory form of scripts/temporal_qa.py, on frames of known content.
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/temporal_qa.hpp"
#include "test_util.hpp"

using namespace sora;
using sora::scene::TemporalQa;

namespace {

constexpr std::uint32_t kWidth = 96, kHeight = 54;
using Frame = std::vector<std::uint8_t>;

// A gradient with a bright bar that moves as `shift` grows, as in tests/test_temporal_qa.py.
Frame picture(std::uint32_t shift) {
    Frame rgba(kWidth * kHeight * 4, 255);
    for (std::uint32_t y = 0; y < kHeight; ++y)
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint32_t value = (x + kWidth - shift % kWidth) % kWidth < 8 ? 220 : 60 + x;
            std::uint8_t* p = &rgba[(y * kWidth + x) * 4];
            p[0] = p[1] = static_cast<std::uint8_t>(value);
            p[2] = static_cast<std::uint8_t>(value / 2);
        }
    return rgba;
}

std::string report(const std::vector<Frame>& frames, std::uint32_t first = 1, std::uint32_t freeze = 15) {
    TemporalQa qa(freeze);
    for (std::size_t i = 0; i < frames.size(); ++i)
        qa.add(first + static_cast<std::uint32_t>(i), kWidth, kHeight, frames[i], {});
    return qa.json();
}

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void steady_motion_is_clean() {
    std::vector<Frame> frames;
    for (std::uint32_t i = 0; i < 20; ++i) frames.push_back(picture(3 * i));
    CHECK(report(frames) == "{\"ok\": true, \"frames\": 20}");
}

void flash_and_broken_frames() {
    std::vector<Frame> frames;
    for (std::uint32_t i = 0; i < 20; ++i) frames.push_back(picture(2 * i));
    for (std::uint32_t y = 30; y < 42; ++y)
        for (std::uint32_t x = 60 * 4; x < 72 * 4; ++x) frames[9][y * kWidth * 4 + x] = 255;
    std::string found = report(frames, 101);
    CHECK(has(found, "\"ok\": false") && has(found, "\"flicker\": [{\"frame\": 110, "));
    CHECK(!has(found, "frozen") && !has(found, "abnormal"));
    frames[9] = Frame(kWidth * kHeight * 4, 0);
    found = report(frames, 101);
    CHECK(has(found, "{\"kind\": \"black\", \"start\": 110, \"end\": 110}"));
}

void frozen_runs() {
    std::vector<Frame> frames;
    for (std::uint32_t i = 0; i < 8; ++i) frames.push_back(picture(3 * i));
    for (std::uint32_t i = 0; i < 20; ++i) frames.push_back(picture(24));
    CHECK(has(report(frames), "\"frozen\": [{\"start\": 9, \"end\": 28, \"length\": 20}]"));
    CHECK(has(report(frames, 1, 21), "\"ok\": true"));
}

void non_finite_samples() {
    const Frame frame = picture(0);
    std::vector<Vec3> linear(kWidth * kHeight, vec3(0.5f, 0.5f, 0.5f));
    TemporalQa qa;
    qa.add(3, kWidth, kHeight, frame, linear);
    CHECK(qa.ok());
    linear[100].y = std::numeric_limits<float>::quiet_NaN();
    qa.add(4, kWidth, kHeight, picture(3), linear);
    qa.add(5, kWidth, kHeight, picture(6), {}, true);
    CHECK(!qa.ok() && has(qa.json(), "\"non_finite\": [4, 5]"));
    CHECK(test::throws([&] { qa.add(6, kWidth, kHeight / 2, Frame(kWidth * kHeight * 2, 0), {}); }));
}

}  // namespace

int main() {
    steady_motion_is_clean();
    flash_and_broken_frames();
    frozen_runs();
    non_finite_samples();
    return test::finish();
}
