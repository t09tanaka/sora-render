#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__APPLE__)
#include <xlocale.h>
#else
#include <locale.h>
#endif

#include "io/lut.hpp"

namespace sora::io {

namespace {

[[noreturn]] void fail(std::size_t line, const std::string& what) {
    throw std::runtime_error("cube line " + std::to_string(line) + ": " + what);
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r'; }

// Whitespace-separated tokens of one line, with the comment (from '#') already removed.
std::vector<std::string_view> tokens_of(std::string_view line) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && is_space(line[i])) ++i;
        const std::size_t start = i;
        while (i < line.size() && !is_space(line[i])) ++i;
        if (i > start) out.push_back(line.substr(start, i - start));
    }
    return out;
}

// Always in the C locale. Rejects trailing characters, hexadecimal and non-finite values.
float parse_float(std::string_view token, std::size_t line) {
    const std::string text(token);
    char* end = nullptr;
#if defined(__APPLE__)
    const float value = strtof_l(text.c_str(), &end, nullptr);
#else
    // glibc requires a valid locale handle, even for the C locale.
    struct NumericLocale {
        locale_t handle = newlocale(LC_NUMERIC_MASK, "C", nullptr);
        ~NumericLocale() { if (handle) freelocale(handle); }
    };
    static const NumericLocale numeric;
    if (!numeric.handle) throw std::runtime_error("cannot create C locale");
    const float value = strtof_l(text.c_str(), &end, numeric.handle);
#endif
    if (text.find_first_not_of("+-.0123456789eE") != std::string::npos || end != text.c_str() + text.size() ||
        !std::isfinite(value))
        fail(line, "malformed or non-finite number '" + text + "'");
    return value;
}

Vec3 parse_triple(const std::vector<std::string_view>& t, std::size_t line) {
    return vec3(parse_float(t[0], line), parse_float(t[1], line), parse_float(t[2], line));
}

bool is_data_start(std::string_view token) {
    const char c = token.front();
    return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.';
}

}  // namespace

hal::Lut3d parse_cube(const std::string& text) {
    hal::Lut3d lut;
    bool have_size = false;
    std::uint64_t expected = 0;

    std::size_t line_no = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string_view line(text.data() + pos, eol - pos);
        pos = eol + 1;
        ++line_no;

        const std::size_t hash_pos = line.find('#');
        if (hash_pos != std::string_view::npos) line = line.substr(0, hash_pos);
        const std::vector<std::string_view> t = tokens_of(line);
        if (t.empty()) continue;

        if (is_data_start(t[0])) {
            if (!have_size) fail(line_no, "data before LUT_3D_SIZE");
            if (t.size() != 3) fail(line_no, "a data line needs exactly three values");
            if (lut.table.size() >= expected)
                fail(line_no, "too many entries (expected " + std::to_string(expected) + ")");
            lut.table.push_back(parse_triple(t, line_no));
            continue;
        }

        const std::string_view key = t[0];
        if (key == "TITLE") {
            // The title is informational only.
        } else if (key == "LUT_3D_SIZE") {
            if (t.size() != 2) fail(line_no, "LUT_3D_SIZE takes one value");
            if (have_size) fail(line_no, "duplicate LUT_3D_SIZE");
            std::uint32_t n = 0;
            const auto result = std::from_chars(t[1].data(), t[1].data() + t[1].size(), n);
            if (result.ec != std::errc() || result.ptr != t[1].data() + t[1].size() || n < 2 || n > 256)
                fail(line_no, "LUT_3D_SIZE must be an integer from 2 to 256");
            lut.size = n;
            expected = static_cast<std::uint64_t>(n) * n * n;
            lut.table.reserve(static_cast<std::size_t>(expected));
            have_size = true;
        } else if (key == "LUT_1D_SIZE") {
            fail(line_no, "1D LUTs are not supported");
        } else if (key == "DOMAIN_MIN") {
            if (t.size() != 4) fail(line_no, "DOMAIN_MIN takes three values");
            lut.domain_min = parse_triple({t[1], t[2], t[3]}, line_no);
        } else if (key == "DOMAIN_MAX") {
            if (t.size() != 4) fail(line_no, "DOMAIN_MAX takes three values");
            lut.domain_max = parse_triple({t[1], t[2], t[3]}, line_no);
        } else if (key == "LUT_3D_INPUT_RANGE") {
            if (t.size() != 3) fail(line_no, "LUT_3D_INPUT_RANGE takes two values");
            const float lo = parse_float(t[1], line_no);
            const float hi = parse_float(t[2], line_no);
            lut.domain_min = vec3(lo);
            lut.domain_max = vec3(hi);
        } else {
            fail(line_no, "unknown keyword '" + std::string(key) + "'");
        }
    }

    if (!have_size) throw std::runtime_error("cube: missing LUT_3D_SIZE");
    if (lut.table.size() != expected)
        throw std::runtime_error("cube: too few entries (expected " + std::to_string(expected) + ", got " +
                                 std::to_string(lut.table.size()) + ")");
    if (!(lut.domain_max.x > lut.domain_min.x && lut.domain_max.y > lut.domain_min.y &&
          lut.domain_max.z > lut.domain_min.z))
        throw std::runtime_error("cube: DOMAIN_MAX must be greater than DOMAIN_MIN on every axis");
    return lut;
}

hal::Lut3d load_cube(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (file.bad()) throw std::runtime_error("cannot read " + path);
    return parse_cube(text);
}

}  // namespace sora::io
