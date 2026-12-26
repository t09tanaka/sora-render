// QOI codec: byte-exact encodings from the specification, round trips through every op, and
// rejection of malformed or truncated files.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <random>

#include "io/qoi.hpp"
#include "test_util.hpp"

using namespace sora::io;
using Bytes = std::vector<std::uint8_t>;

namespace {

void round_trip(const char* name, std::uint32_t width, std::uint32_t height, const Bytes& rgba) {
    const Bytes file = encode_qoi(width, height, rgba);
    bool opaque = true;
    for (std::size_t i = 3; i < rgba.size(); i += 4) opaque = opaque && rgba[i] == 255;
    const QoiImage image = decode_qoi(file);
    const bool same = image.width == width && image.height == height && image.rgba8 == rgba &&
                      image.channels == (opaque ? 3 : 4) && file[12] == image.channels;
    if (!same) std::printf("  round trip failed: %s\n", name);
    CHECK(same);
}

Bytes generated(std::uint32_t width, std::uint32_t height, auto pixel) {
    Bytes rgba;
    rgba.reserve(static_cast<std::size_t>(width) * height * 4);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x) {
            const auto p = pixel(x, y);
            rgba.insert(rgba.end(), {p[0], p[1], p[2], p[3]});
        }
    return rgba;
}

Bytes concat(std::initializer_list<Bytes> parts) {
    Bytes out;
    for (const Bytes& part : parts) out.insert(out.end(), part.begin(), part.end());
    return out;
}

// The 14-byte header plus the 8-byte end marker from the specification.
Bytes header(std::uint32_t width, std::uint32_t height, std::uint8_t channels) {
    return {'q', 'o', 'i', 'f', static_cast<std::uint8_t>(width >> 24), static_cast<std::uint8_t>(width >> 16),
            static_cast<std::uint8_t>(width >> 8), static_cast<std::uint8_t>(width),
            static_cast<std::uint8_t>(height >> 24), static_cast<std::uint8_t>(height >> 16),
            static_cast<std::uint8_t>(height >> 8), static_cast<std::uint8_t>(height), channels, 0};
}
const Bytes kEnd = {0, 0, 0, 0, 0, 0, 0, 1};

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte(0, 255);

    // Byte-exact expectations, worked out by hand from the specification.
    // 2x1 opaque (10,20,30) twice: RGB op for the first pixel (the difference is too large for DIFF
    // and LUMA), then one RUN op repeating it once (bias -1: 0xc0 means one repeat).
    CHECK((encode_qoi(2, 1, Bytes{10, 20, 30, 255, 10, 20, 30, 255}) ==
           concat({header(2, 1, 3), {0xfe, 10, 20, 30, 0xc0}, kEnd})));
    // 1x1 (1,1,1) against the initial previous pixel (0,0,0): DIFF with all deltas +1, tag 0x40|0x3f.
    CHECK((encode_qoi(1, 1, Bytes{1, 1, 1, 255}) == concat({header(1, 1, 3), {0x7f}, kEnd})));
    // 1x1 (7,5,5): dg = 5 and dr - dg = 2 fit LUMA, so two bytes: 0x80|(5+32), (2+8)<<4 | (0+8).
    CHECK((encode_qoi(1, 1, Bytes{7, 5, 5, 255}) == concat({header(1, 1, 3), {0xa5, 0xa8}, kEnd})));
    // 1x1 with alpha 254 differs in alpha, so RGBA with 4 channels.
    CHECK((encode_qoi(1, 1, Bytes{9, 8, 7, 254}) == concat({header(1, 1, 4), {0xff, 9, 8, 7, 254}, kEnd})));

    // Round trips covering every op.
    round_trip("random rgba noise", 64, 48, generated(64, 48, [&](std::uint32_t, std::uint32_t) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(byte(rng)), std::uint8_t(byte(rng)),
                                                      std::uint8_t(byte(rng)), std::uint8_t(byte(rng))};
               }));
    round_trip("random opaque noise", 33, 17, generated(33, 17, [&](std::uint32_t, std::uint32_t) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(byte(rng)), std::uint8_t(byte(rng)),
                                                      std::uint8_t(byte(rng)), 255};
               }));
    round_trip("flat colour", 100, 100, generated(100, 100, [](std::uint32_t, std::uint32_t) {
                   return std::array<std::uint8_t, 4>{30, 60, 90, 255};
               }));
    round_trip("long runs", 300, 1, generated(300, 1, [](std::uint32_t x, std::uint32_t) {
                   return x < 200 ? std::array<std::uint8_t, 4>{1, 2, 3, 255}
                                  : std::array<std::uint8_t, 4>{4, 5, 6, 255};
               }));
    round_trip("runs of exactly 62 and 63", 130, 1, generated(130, 1, [](std::uint32_t x, std::uint32_t) {
                   return x < 62 || (x >= 124) ? std::array<std::uint8_t, 4>{9, 9, 9, 255}
                                               : std::array<std::uint8_t, 4>{8, 8, 8, 255};
               }));
    round_trip("small gradient (DIFF)", 256, 64, generated(256, 64, [](std::uint32_t x, std::uint32_t y) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(x / 3), std::uint8_t(x / 3 + y / 16),
                                                      std::uint8_t(x / 2), 255};
               }));
    round_trip("medium gradient (LUMA)", 256, 64, generated(256, 64, [](std::uint32_t x, std::uint32_t y) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(x * 5), std::uint8_t(x * 5 + 6 * y),
                                                      std::uint8_t(x * 5 + y), 255};
               }));
    round_trip("wrapping gradient", 256, 4, generated(256, 4, [](std::uint32_t x, std::uint32_t y) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(x * 3 + y), std::uint8_t(250 + x), std::uint8_t(x),
                                                      255};
               }));
    round_trip("alpha varies", 40, 40, generated(40, 40, [](std::uint32_t x, std::uint32_t y) {
                   return std::array<std::uint8_t, 4>{std::uint8_t(x * 6), std::uint8_t(y * 6), 128,
                                                      std::uint8_t((x + y) * 3)};
               }));
    round_trip("palette hits (INDEX)", 200, 50, generated(200, 50, [&](std::uint32_t x, std::uint32_t y) {
                   const std::uint8_t k = static_cast<std::uint8_t>((x * 7 + y * 13) % 5);
                   return std::array<std::uint8_t, 4>{std::uint8_t(k * 50), std::uint8_t(255 - k * 40),
                                                      std::uint8_t(k * 3), 255};
               }));
    round_trip("1x1 opaque", 1, 1, {5, 6, 7, 255});
    round_trip("1x1 transparent", 1, 1, {5, 6, 7, 0});
    round_trip("zero alpha pixels", 16, 16, generated(16, 16, [](std::uint32_t, std::uint32_t) {
                   return std::array<std::uint8_t, 4>{0, 0, 0, 0};
               }));

    // The encoder must stay fast on a 720p frame; the timing is printed, not checked.
    {
        const Bytes frame = generated(1280, 720, [&](std::uint32_t x, std::uint32_t y) {
            return std::array<std::uint8_t, 4>{std::uint8_t(x / 5 + byte(rng) % 3), std::uint8_t(y / 4),
                                               std::uint8_t(x ^ y), 255};
        });
        const auto start = std::chrono::steady_clock::now();
        const Bytes file = encode_qoi(1280, 720, frame);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::printf("qoi: encode 1280x720 %.2f ms (%zu bytes)\n", ms, file.size());
        CHECK(decode_qoi(file).rgba8 == frame);
    }

    // Truncation: every proper prefix of a valid file must be rejected, never read past its end.
    {
        const Bytes file = encode_qoi(5, 4, generated(5, 4, [&](std::uint32_t x, std::uint32_t y) {
            return std::array<std::uint8_t, 4>{std::uint8_t(byte(rng)), std::uint8_t(x * y), std::uint8_t(byte(rng)),
                                               std::uint8_t(x == y ? 255 : 128)};
        }));
        for (std::size_t length = 0; length < file.size(); ++length) {
            const Bytes prefix(file.begin(), file.begin() + static_cast<std::ptrdiff_t>(length));
            CHECK(test::throws([&] { decode_qoi(prefix); }));
        }
        CHECK(!test::throws([&] { decode_qoi(file); }));
    }

    // Corrupt headers and tails.
    {
        const Bytes good = encode_qoi(2, 1, Bytes{10, 20, 30, 255, 10, 20, 30, 255});
        Bytes bad = good;
        bad[0] = 'x';
        CHECK(test::throws([&] { decode_qoi(bad); }));  // magic
        bad = good;
        bad[4] = bad[5] = bad[6] = bad[7] = 0;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // zero width
        bad = good;
        bad[8] = bad[9] = bad[10] = bad[11] = 0;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // zero height
        bad = good;
        bad[4] = bad[5] = bad[6] = bad[7] = 0xff;
        bad[8] = bad[9] = bad[10] = bad[11] = 0xff;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // width * height above the limit
        bad = good;
        bad[12] = 5;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // channels
        bad = good;
        bad.back() = 0;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // missing end marker
        bad = good;
        bad[4] = 0;
        bad[7] = 3;
        CHECK(test::throws([&] { decode_qoi(bad); }));  // width 3 claims pixels the data does not hold
        CHECK(test::throws([&] { decode_qoi(Bytes(10, 0)); }));  // shorter than header plus marker
    }

    // Encoder argument checks.
    CHECK(test::throws([] { encode_qoi(0, 1, {}); }));
    CHECK(test::throws([] { encode_qoi(2, 1, Bytes{1, 2, 3, 4}); }));

    // File output: missing parent directories are created.
    {
        const auto dir = std::filesystem::temp_directory_path() / "sora-qoi-test";
        std::filesystem::remove_all(dir);
        const Bytes rgba = generated(3, 2, [](std::uint32_t x, std::uint32_t y) {
            return std::array<std::uint8_t, 4>{std::uint8_t(x * 40), std::uint8_t(y * 90), 7, 255};
        });
        const std::string path = (dir / "nested" / "image.qoi").string();
        write_qoi(path, 3, 2, rgba);
        std::ifstream in(path, std::ios::binary);
        const Bytes read((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(read == encode_qoi(3, 2, rgba));
        CHECK(decode_qoi(read).rgba8 == rgba);
        std::filesystem::remove_all(dir);
    }

    return test::finish();
}
