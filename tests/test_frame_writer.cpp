// The background writer: every frame arrives complete and in order, images are let go of as soon as they
// are not needed, errors surface.
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>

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

// Images in shared memory are neither copied nor kept: a backend may render into it again once they are
// written, and at once if nobody wants them.
void images_are_let_go_of(const fs::path& dir) {
    hal::RenderOutput painted;
    paint(painted, 7);
    const std::shared_ptr<Vec3> linear(new Vec3[kWidth * kHeight], std::default_delete<Vec3[]>());
    const std::shared_ptr<std::uint8_t> rgba8(new std::uint8_t[kWidth * kHeight * 4],
                                              std::default_delete<std::uint8_t[]>());
    std::copy(painted.linear.begin(), painted.linear.end(), linear.get());
    std::copy(painted.rgba8.begin(), painted.rgba8.end(), rgba8.get());

    io::FrameWriter writer;
    hal::RenderOutput out;
    out.width = kWidth;
    out.height = kHeight;
    out.linear.share(linear, kWidth * kHeight);
    out.rgba8.share(rgba8, kWidth * kHeight * 4);
    const hal::RenderOutput copy = out;
    CHECK(copy.linear == painted.linear && copy.linear.data() == linear.get());
    CHECK(linear.use_count() == 3 && rgba8.use_count() == 3);
    writer.submit(std::move(out), {"", name(dir, 200, ".qoi"), ""});
    CHECK(linear.use_count() == 2);  // no file for this one
    writer.finish();
    CHECK(rgba8.use_count() == 2);
    CHECK(io::decode_qoi(read(name(dir, 200, ".qoi"))).rgba8 == painted.rgba8);

    // Arrays that show the same pixels never write into each other's memory by resizing.
    hal::PixelArray<int> a, b;
    a.assign(4, 1);
    b = a;
    CHECK(a == b);
    b.assign(4, 2);
    CHECK(!(a == b) && a[3] == 1 && b[3] == 2);
    const int* memory = a.data();
    a.assign(2, 5);
    CHECK(a.data() == memory && a.size() == 2 && a.capacity() == 4);  // enough room, nobody else looks at it

    // What has been moved away is empty and may be used again.
    hal::PixelArray<int> c = std::move(a);
    CHECK(a.empty() && a.capacity() == 0 && !a.data() && a.begin() == a.end());
    CHECK(c.data() == memory && c.size() == 2);
    b = std::move(c);
    CHECK(c.empty() && c.capacity() == 0 && b.data() == memory && b.size() == 2 && b[1] == 5);
    a.assign(3, 7);
    CHECK(a.size() == 3 && a[2] == 7 && b[1] == 5);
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
    images_are_let_go_of(dir);
    errors_surface(dir);
    fs::remove_all(dir);
    return test::finish();
}
