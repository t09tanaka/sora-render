// .cube parsing and trilinear lookup, sRGB transfer and emulsion grain statistics.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>

#include "io/lut.hpp"
#include "sora/shared/film.h"
#include "sora/shared/tonemap.h"
#include "test_util.hpp"

using namespace sora;
using hal::Lut3d;
using io::load_cube;
using io::parse_cube;

namespace {

std::mt19937 gen(12345);
float uniform01() { return std::uniform_real_distribution<float>(0.0f, 1.0f)(gen); }

// Writes a LUT of `n` points per axis in Adobe order (red fastest), with `f` giving each output.
std::string make_cube(int n, const std::function<Vec3(float, float, float)>& f, const char* eol = "\n") {
    std::ostringstream s;
    s << std::setprecision(9);
    s << "LUT_3D_SIZE " << n << eol;
    for (int b = 0; b < n; ++b)
        for (int g = 0; g < n; ++g)
            for (int r = 0; r < n; ++r) {
                const float fr = (float)r / (float)(n - 1), fg = (float)g / (float)(n - 1),
                            fb = (float)b / (float)(n - 1);
                const Vec3 o = f(fr, fg, fb);
                s << o.x << ' ' << o.y << ' ' << o.z << eol;
            }
    return s.str();
}

std::string identity_cube(int n) {
    return make_cube(n, [](float r, float g, float b) { return vec3(r, g, b); });
}

// The message from parse_cube, or "" if it accepted the text.
std::string error_of(const std::string& text) {
    try {
        parse_cube(text);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

void check_close(Vec3 a, Vec3 b, float tolerance) {
    CHECK(std::abs(a.x - b.x) <= tolerance);
    CHECK(std::abs(a.y - b.y) <= tolerance);
    CHECK(std::abs(a.z - b.z) <= tolerance);
}

void test_parsing() {
    const Lut3d id2 = parse_cube(identity_cube(2));
    CHECK(id2.size == 2 && id2.table.size() == 8);
    CHECK(id2.table[1] == vec3(1, 0, 0));
    CHECK(id2.table[2] == vec3(0, 1, 0));
    CHECK(id2.table[4] == vec3(0, 0, 1));

    const Lut3d id17 = parse_cube(identity_cube(17));
    CHECK(id17.size == 17 && id17.table.size() == 17 * 17 * 17);
    CHECK(id17.domain_min == vec3(0, 0, 0) && id17.domain_max == vec3(1, 1, 1));

    // Comments, CRLF, title, whitespace and a domain header.
    const std::string decorated =
        "# leading comment\r\nTITLE \"test lut\"\r\n\r\n  LUT_3D_SIZE 2   # size\r\n"
        "DOMAIN_MIN 0 0 0\r\nDOMAIN_MAX 1 1 1\r\n\t0 0 0\r\n1 0 0 # red\r\n0 1 0\r\n1 1 0\r\n"
        "0 0 1\r\n1 0 1\r\n0 1 1\r\n  1 1 1  \r\n";
    const Lut3d dec = parse_cube(decorated);
    CHECK(dec.size == 2 && dec.table.size() == 8 && dec.table[7] == vec3(1, 1, 1));

    // LUT_3D_INPUT_RANGE sets both domains.
    const std::string ranged =
        "LUT_3D_INPUT_RANGE 0 2\nLUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    const Lut3d r = parse_cube(ranged);
    CHECK(r.domain_min == vec3(0, 0, 0) && r.domain_max == vec3(2, 2, 2));
    // Input 1 is the middle of [0, 2]: halfway between the first and second grid points.
    check_close(hal::apply_lut(r, vec3(1, 1, 1)), vec3(0.5f, 0.5f, 0.5f), 1e-6f);

    // Rejections, each with a message naming the problem and, where there is one, the line.
    CHECK(contains(error_of("LUT_1D_SIZE 4\n"), "1D"));
    CHECK(contains(error_of("0 0 0\nLUT_3D_SIZE 2\n"), "line 1"));
    CHECK(contains(error_of("LUT_3D_SIZE 1\n"), "2 to 256"));
    CHECK(contains(error_of("LUT_3D_SIZE 257\n"), "2 to 256"));
    CHECK(contains(error_of("LUT_3D_SIZE two\n"), "line 1"));
    CHECK(contains(error_of("LUT_3D_SIZE\n"), "line 1"));
    CHECK(contains(error_of("0 0 0\n"), "line 1"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\nFOO 1\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\n0 0 x\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\n0 0 1e\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\ninf 0 0\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\nnan 0 0\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\n0 0 0 0\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\n0 0\n"), "line 2"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\n0 0 0\n0 0 0\n"), "too few"));
    CHECK(contains(error_of(identity_cube(2) + "0 0 0\n"), "too many"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 0 1 1\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
                            "0 0 1\n1 0 1\n0 1 1\n1 1 1\n"),
                   "DOMAIN_MAX"));
    CHECK(contains(error_of("LUT_3D_INPUT_RANGE 1 1\n" + identity_cube(2)), "DOMAIN_MAX"));
    CHECK(contains(error_of("LUT_3D_SIZE 2 3\n"), "line 1"));
    CHECK(contains(error_of("LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n"), "duplicate"));
    CHECK(test::throws([] { load_cube("/nonexistent/sora-test/missing.cube"); }));
}

void test_load_file() {
    const auto path = std::filesystem::temp_directory_path() / "sora-film-test" / "identity.cube";
    std::filesystem::create_directories(path.parent_path());
    {
        std::ofstream out(path, std::ios::binary);
        out << identity_cube(3);
    }
    const Lut3d loaded = load_cube(path.string());
    CHECK(loaded.size == 3 && loaded.table.size() == 27);
    std::filesystem::remove_all(path.parent_path());
}

// Row-major order is red fastest, so output k = r + 2g + 4b is file line k.
void test_order() {
    std::ostringstream s;
    s << "LUT_3D_SIZE 2\n";
    for (int k = 0; k < 8; ++k) s << k << " 0 0\n";
    const Lut3d lut = parse_cube(s.str());
    for (int k = 0; k < 8; ++k) CHECK(lut.table[k].x == (float)k);
    CHECK(hal::apply_lut(lut, vec3(1, 0, 0)).x == 1.0f);
    CHECK(hal::apply_lut(lut, vec3(0, 1, 0)).x == 2.0f);
    CHECK(hal::apply_lut(lut, vec3(0, 0, 1)).x == 4.0f);
    CHECK(hal::apply_lut(lut, vec3(1, 1, 1)).x == 7.0f);
}

void test_interpolation() {
    const Lut3d identity = parse_cube(identity_cube(17));
    float worst = 0;
    for (int i = 0; i < 2000; ++i) {
        const Vec3 c = vec3(uniform01(), uniform01(), uniform01());
        const Vec3 o = hal::apply_lut(identity, c);
        worst = std::max({worst, std::abs(o.x - c.x), std::abs(o.y - c.y), std::abs(o.z - c.z)});
    }
    CHECK(worst <= 1e-6f);

    // Trilinear interpolation reproduces affine functions exactly.
    const auto affine = [](float r, float g, float b) {
        return vec3(0.5f * r + 0.1f * g + 0.2f * b + 0.05f, 0.25f * g - 0.1f * r + 0.3f,
                    0.7f * b + 0.2f * r - 0.4f * g);
    };
    const Lut3d lin = parse_cube(make_cube(9, affine));
    float worst_affine = 0;
    for (int i = 0; i < 2000; ++i) {
        const float r = uniform01(), g = uniform01(), b = uniform01();
        const Vec3 o = hal::apply_lut(lin, vec3(r, g, b)), e = affine(r, g, b);
        worst_affine = std::max({worst_affine, std::abs(o.x - e.x), std::abs(o.y - e.y), std::abs(o.z - e.z)});
    }
    CHECK(worst_affine <= 1e-5f);

    // Outside the domain the input is clamped to the nearest corner.
    check_close(hal::apply_lut(identity, vec3(-5, 0.5f, 7)), vec3(0, 0.5f, 1), 1e-6f);
    // NaN goes to the lower end and the result is finite.
    const Vec3 nan_out = hal::apply_lut(identity, vec3(NAN, 0.5f, 0.5f));
    CHECK(std::isfinite(nan_out.x) && std::isfinite(nan_out.y) && std::isfinite(nan_out.z));
    check_close(nan_out, vec3(0, 0.5f, 0.5f), 1e-6f);

    Lut3d broken;
    CHECK(test::throws([&] { hal::validate(broken); }));
}

void test_srgb() {
    float worst = 0;
    for (int i = 0; i <= 1000; ++i) {
        const float v = (float)i / 1000.0f;
        worst = std::max(worst, std::abs(srgb_encode(srgb_decode(v)) - v));
    }
    CHECK(worst <= 1e-5f);
    CHECK(std::abs(srgb_decode(0.5f) - 0.214041f) <= 1e-4f);
    CHECK(std::isfinite(srgb_decode(NAN)) && std::isfinite(srgb_encode(NAN)));
}

// The grain fields have zero mean and unit variance at lattice corners and cell centres alike, and they
// are independent of each other.
void test_grain_statistics() {
    constexpr int kSide = 512;
    for (float offset : {0.0f, 0.5f}) {
        double sum[3] = {}, product[3][3] = {};
        for (int j = 0; j < kSide; ++j)
            for (int i = 0; i < kSide; ++i) {
                const Vec3 v = grain_fields(0, (float)i + offset, (float)j + offset);
                const float g[] = {v.x, v.y, v.z};
                for (int a = 0; a < 3; ++a) {
                    sum[a] += g[a];
                    for (int b = 0; b < 3; ++b) product[a][b] += g[a] * g[b];
                }
            }
        const double n = kSide * kSide;
        for (int a = 0; a < 3; ++a) {
            std::printf("grain field %d at %.1f: mean %+.4f variance %.4f covariance with the next %+.4f\n", a, offset,
                        sum[a] / n, product[a][a] / n, product[a][(a + 1) % 3] / n);
            CHECK(std::abs(sum[a] / n) < 0.02);
            CHECK(std::abs(product[a][a] / n - 1.0) < 0.03);
            CHECK(std::abs(product[a][(a + 1) % 3] / n) < 0.02);
        }
    }

    // Two frames differ, and the same inputs give the same output.
    int differing = 0;
    for (int i = 0; i < 64; ++i) {
        const float x = (float)i * 0.37f, y = (float)i * 0.71f;
        if (!(grain_fields(0, x, y) == grain_fields(1, x, y))) ++differing;
        CHECK(grain_fields(3, x, y) == grain_fields(3, x, y));
    }
    CHECK(differing == 64);
    const Vec3 a = apply_grain(vec3(0.3f, 0.5f, 0.7f), 0.2f, 5, 10.5f, 20.25f);
    const Vec3 b = apply_grain(vec3(0.3f, 0.5f, 0.7f), 0.2f, 5, 10.5f, 20.25f);
    CHECK(a == b);
    CHECK(!(apply_grain(vec3(0.3f, 0.5f, 0.7f), 0.2f, 6, 10.5f, 20.25f) == a));
}

void test_grain_mean_light() {
    constexpr int kSide = 512;
    for (float level : {0.1f, 0.18f, 0.5f, 0.8f}) {
        const Vec3 display = vec3(srgb_encode(level));
        double sum[3] = {};
        for (int y = 0; y < kSide; ++y)
            for (int x = 0; x < kSide; ++x) {
                const Vec3 c = apply_grain(display, 0.1f, 3, (float)x, (float)y);
                sum[0] += srgb_decode(c.x);
                sum[1] += srgb_decode(c.y);
                sum[2] += srgb_decode(c.z);
            }
        std::printf("grain mean light at %.2f:", level);
        for (double total : sum) {
            const double mean = total / (kSide * kSide);
            std::printf(" %+.3f%%", 100 * (mean / level - 1));
            CHECK(std::abs(mean / level - 1) < 0.003);
        }
        std::printf("\n");
    }
}

void test_grain_identity() {
    for (int i = 0; i < 1000; ++i) {
        const Vec3 d = vec3(uniform01(), uniform01(), uniform01());
        const Vec3 o = apply_grain(d, 0.0f, 7, (float)i * 1.3f, (float)i * 0.4f);
        CHECK(float_bits(o.x) == float_bits(d.x) && float_bits(o.y) == float_bits(d.y) &&
              float_bits(o.z) == float_bits(d.z));
    }
    // Pure black and pure white carry no grain.
    check_close(apply_grain(vec3(0), 0.5f, 1, 3.3f, 4.4f), vec3(0), 1e-6f);
    check_close(apply_grain(vec3(1), 0.5f, 1, 3.3f, 4.4f), vec3(1), 1e-6f);
}

// The look changes nothing but the 8-bit image, and the GPU applies the same look as apply_look().
void test_look_on_gpu() {
    const auto warm = [](float r, float g, float b) { return vec3(0.1f + 0.9f * r, g * g, 0.8f * b); };
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(scene::make_builtin_scene("multilight").session.current());
    for (hal::RenderMode mode : {hal::RenderMode::kPathTrace, hal::RenderMode::kFast}) {
        hal::RenderConfig config;
        config.mode = mode;
        config.width = 320;
        config.height = 180;
        config.spp = 2;
        config.exposure_ev = 0.5f;
        config.seed = 7;
        hal::RenderOutput plain, styled;
        backend->render(config, plain);
        config.look.lut = std::make_shared<const Lut3d>(parse_cube(make_cube(5, warm)));
        config.look.grain = 0.2f;
        backend->render(config, styled);
        CHECK(styled.linear == plain.linear);
        CHECK(styled.stats.mean_luminance == plain.stats.mean_luminance);

        int worst = 0, worst_plain = 0;
        std::size_t changed = 0;
        for (std::uint32_t i = 0; i < 320 * 180; ++i) {
            const Vec3 display = tonemap_agx(plain.linear[i], std::exp2(config.exposure_ev));
            const Vec3 look = hal::apply_look(config.look, display, config.seed, i % 320, i / 320, 180);
            const float a[] = {look.x, look.y, look.z}, b[] = {display.x, display.y, display.z};
            for (std::size_t c = 0; c < 3; ++c) {
                worst = std::max(worst, std::abs(static_cast<int>(quantize_unorm8(a[c])) - styled.rgba8[i * 4 + c]));
                worst_plain =
                    std::max(worst_plain, std::abs(static_cast<int>(quantize_unorm8(b[c])) - plain.rgba8[i * 4 + c]));
                changed += styled.rgba8[i * 4 + c] != plain.rgba8[i * 4 + c];
            }
        }
        std::printf("look on the GPU and the CPU: %d of 255 apart at most, %d without a look\n", worst, worst_plain);
        CHECK(worst <= 1 && worst_plain <= 1);
        CHECK(changed > 320 * 180);
    }
    CHECK(test::throws([&] {
        hal::RenderConfig config;
        config.look.grain = 1.5f;
        hal::RenderOutput out;
        backend->render(config, out);
    }));
}

}  // namespace

int main() {
    test_parsing();
    test_load_file();
    test_order();
    test_interpolation();
    test_srgb();
    test_grain_identity();
    test_grain_statistics();
    test_grain_mean_light();
    test_look_on_gpu();
    return test::finish();
}
