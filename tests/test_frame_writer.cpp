// The background writer: every frame arrives complete and in order, memory is reused, errors surface.
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "io/frame_writer.hpp"
#include "io/qoi.hpp"
#include "test_util.hpp"

using namespace sora;
namespace fs = std::filesystem;

namespace {

constexpr std::uint32_t kWidth = 64, kHeight = 40;

// Fills an output, whatever it held before, with an image that is different for every k.
void paint(hal::RenderOutput& out, int k) {
    out.width = kWidth;
    out.height = kHeight;
    out.linear.resize(kWidth * kHeight);
    out.rgba8.resize(kWidth * kHeight * 4);
    for (std::uint32_t i = 0; i < kWidth * kHeight; ++i) {
        out.linear[i] = vec3(static_cast<float>(k), static_cast<float>(i), 0.5f);
        const std::uint8_t pixel[] = {static_cast<std::uint8_t>(k * 7), static_cast<std::uint8_t>(i),
                                      static_cast<std::uint8_t>(i >> 4), 255};
        std::copy(std::begin(pixel), std::end(pixel), &out.rgba8[i * 4]);
    }
}

std::vector<std::uint8_t> read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string name(const fs::path& dir, int k, const char* extension) {
    return (dir / (std::to_string(k) + extension)).string();
}

void all_frames_arrive(const fs::path& dir) {
    constexpr int kFrames = 20;
    io::FrameWriter writer;
    for (int k = 0; k < kFrames; ++k) {
        hal::RenderOutput out = writer.acquire();
        paint(out, k);
        writer.submit(std::move(out), {name(dir, k, ".png"), name(dir, k, ".qoi"), name(dir, k, ".bin")});
    }
    CHECK(writer.finish().size() == kFrames);
    CHECK(writer.finish().empty());  // reported only once
    CHECK(writer.acquire().linear.capacity() >= kWidth * kHeight);  // the memory of a frame already written
    for (int k = 0; k < kFrames; ++k) {
        hal::RenderOutput expected;
        paint(expected, k);
        const io::QoiImage image = io::decode_qoi(read(name(dir, k, ".qoi")));
        CHECK(image.width == kWidth && image.height == kHeight && image.rgba8 == expected.rgba8);
        const auto linear = read(name(dir, k, ".bin"));
        CHECK(linear.size() == expected.linear.size() * sizeof(Vec3));
        CHECK(std::memcmp(linear.data(), expected.linear.data(),
                          std::min(linear.size(), expected.linear.size() * sizeof(Vec3))) == 0);
        CHECK(fs::file_size(name(dir, k, ".png")) > 0);
    }
}

void only_wanted_files_are_written(const fs::path& dir) {
    {
        io::FrameWriter writer;
        for (int k = 100; k < 103; ++k) {
            hal::RenderOutput out;
            paint(out, k);
            writer.submit(std::move(out), {"", name(dir, k, ".qoi"), ""});
        }
    }  // going out of scope finishes what was submitted
    for (int k = 100; k < 103; ++k) {
        CHECK(fs::exists(name(dir, k, ".qoi")));
        CHECK(!fs::exists(name(dir, k, ".png")) && !fs::exists(name(dir, k, ".bin")));
    }
}

void errors_surface(const fs::path& dir) {
    std::ofstream(dir / "file") << "not a directory";
    io::FrameWriter writer;
    hal::RenderOutput out = writer.acquire();
    paint(out, 0);
    writer.submit(std::move(out), {"", (dir / "file" / "0.qoi").string(), ""});
    CHECK(test::throws([&] { writer.finish(); }));
    CHECK(test::throws([&] { writer.acquire(); }));
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "sora-frame-writer-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    all_frames_arrive(dir);
    only_wanted_files_are_written(dir);
    errors_surface(dir);
    fs::remove_all(dir);
    return test::finish();
}
