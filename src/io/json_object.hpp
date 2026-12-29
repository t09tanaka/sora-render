// Strict reading of JSON: every key has to be known and every value of the right type. The same code on every platform,
// so that a file means the same everywhere.
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "sora/shared/vec.h"

namespace sora::io {

namespace json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Value> items;
    std::map<std::string, Value> members;  // of keys that occur twice, the first one counts
};

// The length of the UTF-8 sequence at the start of `s`, or zero if there is no well-formed one.
inline std::size_t utf8_length(std::string_view s) {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(s[i]); };
    const unsigned first = byte(0);
    if (first < 0x80) return 1;
    const std::size_t length = first >= 0xc2 && first <= 0xdf ? 2 : first >= 0xe0 && first <= 0xef ? 3
                               : first >= 0xf0 && first <= 0xf4 ? 4 : 0;
    if (length == 0 || s.size() < length) return 0;
    for (std::size_t i = 1; i < length; ++i)
        if ((byte(i) & 0xc0) != 0x80) return 0;
    if ((first == 0xe0 && byte(1) < 0xa0) || (first == 0xed && byte(1) > 0x9f) || (first == 0xf0 && byte(1) < 0x90) ||
        (first == 0xf4 && byte(1) > 0x8f))
        return 0;  // overlong, a surrogate, or beyond Unicode
    return length;
}

inline bool valid_utf8(std::string_view s) {
    while (!s.empty()) {
        const std::size_t n = utf8_length(s);
        if (n == 0) return false;
        s.remove_prefix(n);
    }
    return true;
}

// RFC 8259, plus what macOS has always let pass here: a byte order mark and a comma after the last element.
class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Value document() {
        if (text_.starts_with("\xef\xbb\xbf")) p_ = 3;
        Value root = value(0);
        space();
        if (p_ != text_.size()) fail("data after the document");
        return root;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        std::size_t line = 1;
        for (std::size_t i = 0; i < p_ && i < text_.size(); ++i) line += text_[i] == '\n';
        throw std::runtime_error(what + " in line " + std::to_string(line));
    }
    char peek() const { return p_ < text_.size() ? text_[p_] : '\0'; }
    void space() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r') ++p_;
    }
    bool take(char c) {
        space();
        if (p_ >= text_.size() || text_[p_] != c) return false;
        ++p_;
        return true;
    }
    void expect(char c) {
        if (!take(c)) fail(std::string("expected '") + c + "'");
    }
    bool word(std::string_view w) {
        if (!text_.substr(p_).starts_with(w)) return false;
        p_ += w.size();
        return true;
    }

    Value value(int depth) {
        if (depth > 512) fail("nested too deeply");
        Value v;
        if (take('{')) {
            v.type = Value::Type::Object;
            if (take('}')) return v;
            do {
                std::string key = string();
                expect(':');
                v.members.emplace(std::move(key), value(depth + 1));
                if (!take(',')) {
                    expect('}');
                    return v;
                }
            } while (!take('}'));
        } else if (take('[')) {
            v.type = Value::Type::Array;
            if (take(']')) return v;
            do {
                v.items.push_back(value(depth + 1));
                if (!take(',')) {
                    expect(']');
                    return v;
                }
            } while (!take(']'));
        } else if (peek() == '"') {
            v.type = Value::Type::String;
            v.string = string();
        } else if (word("true")) {
            v.type = Value::Type::Bool;
            v.boolean = true;
        } else if (word("false")) {
            v.type = Value::Type::Bool;
        } else if (!word("null")) {
            v.type = Value::Type::Number;
            v.number = number();
        }
        return v;
    }

    double number() {
        const std::size_t start = p_;
        const auto digits = [&] {
            const std::size_t first = p_;
            while (peek() >= '0' && peek() <= '9') ++p_;
            if (p_ == first) fail("malformed value");
        };
        if (peek() == '-') ++p_;
        if (peek() == '0') ++p_;
        else digits();
        if (peek() == '.') {
            ++p_;
            digits();
        }
        if (peek() == 'e' || peek() == 'E') {
            ++p_;
            if (peek() == '+' || peek() == '-') ++p_;
            digits();
        }
        double v = 0;
        const auto result = std::from_chars(text_.data() + start, text_.data() + p_, v);
        if (result.ec != std::errc{}) fail("number out of range");
        return v;
    }

    unsigned hex4() {
        unsigned code = 0;
        if (p_ + 4 > text_.size()) fail("malformed \\u escape");
        const char* first = text_.data() + p_;
        if (std::from_chars(first, first + 4, code, 16).ptr != first + 4) fail("malformed \\u escape");
        p_ += 4;
        return code;
    }
    static void append(std::string& out, unsigned c) {
        const auto put = [&](unsigned byte) { out += static_cast<char>(byte); };
        if (c < 0x80) {
            put(c);
        } else if (c < 0x800) {
            put(0xc0 | c >> 6);
            put(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            put(0xe0 | c >> 12);
            put(0x80 | (c >> 6 & 0x3f));
            put(0x80 | (c & 0x3f));
        } else {
            put(0xf0 | c >> 18);
            put(0x80 | (c >> 12 & 0x3f));
            put(0x80 | (c >> 6 & 0x3f));
            put(0x80 | (c & 0x3f));
        }
    }
    std::string string() {
        expect('"');
        std::string out;
        while (peek() != '"') {
            if (p_ >= text_.size()) fail("unterminated string");
            if (static_cast<unsigned char>(text_[p_]) < 0x20) fail("control character in a string");
            if (text_[p_] != '\\') {
                const std::size_t n = utf8_length(text_.substr(p_));
                if (n == 0) fail("a string that is not valid UTF-8");
                out.append(text_.substr(p_, n));
                p_ += n;
                continue;
            }
            ++p_;
            const char c = peek();
            ++p_;
            if (c == 'n') out += '\n';
            else if (c == 't') out += '\t';
            else if (c == 'r') out += '\r';
            else if (c == 'b') out += '\b';
            else if (c == 'f') out += '\f';
            else if (c == '"' || c == '\\' || c == '/') out += c;
            else if (c == 'u') {
                unsigned code = hex4();
                if (code >= 0xd800 && code < 0xdc00) {
                    if (!word("\\u")) fail("half of a surrogate pair");
                    const unsigned low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) fail("half of a surrogate pair");
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                } else if (code >= 0xdc00 && code <= 0xdfff) {
                    fail("half of a surrogate pair");
                }
                append(out, code);
            } else fail("unknown escape");
        }
        ++p_;
        return out;
    }

    std::string_view text_;
    std::size_t p_ = 0;
};

}  // namespace json

class JsonObject {
public:
    // `title` begins all error messages.
    static JsonObject load(const std::string& path, const std::string& title) {
        std::error_code ignored;
        std::ifstream file(path, std::ios::binary);
        if (!file || std::filesystem::is_directory(path, ignored)) {
            // Some file systems refuse names that are no UTF-8, and this says why.
            if (!json::valid_utf8(path)) throw std::runtime_error("the path is not valid UTF-8: " + path);
            throw std::runtime_error("cannot read " + path);
        }
        const std::string text(std::istreambuf_iterator<char>(file), {});
        std::shared_ptr<const json::Value> root;
        try {
            root = std::make_shared<const json::Value>(json::Parser(text).document());
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(title + ": " + e.what());
        }
        if (root->type != json::Value::Type::Object) throw std::runtime_error(title + ": root must be an object");
        const json::Value* values = root.get();
        return {title, "", std::move(root), values};
    }

    [[noreturn]] void fail(const std::string& key, const std::string& problem) const {
        throw std::runtime_error(title_ + ": \"" + prefix_ + key + "\" " + problem);
    }

    std::optional<float> number(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        return to_number(key, *value);
    }
    std::optional<double> real(const std::string& key) {  // for what single precision is too coarse
        const json::Value* value = take(key);
        if (!value) return {};
        return to_double(key, *value);
    }
    std::optional<std::uint32_t> integer(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        return to_integer(key, *value);
    }
    std::optional<Vec3> triple(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        return to_triple(key, *value);
    }
    std::optional<std::string> string(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        if (value->type != json::Value::Type::String) fail(key, "must be a string");
        if (has_nul(value->string)) fail(key, "must not contain a NUL character");
        return value->string;
    }
    std::optional<bool> boolean(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        if (value->type != json::Value::Type::Bool) fail(key, "must be true or false");
        return value->boolean;
    }
    bool has(const std::string& key) const { return find(key) != nullptr; }
    bool is_string(const std::string& key) const {
        const json::Value* value = find(key);
        return value && value->type == json::Value::Type::String;
    }
    // Is the value null? If it is, the key counts as read.
    bool null(const std::string& key) {
        const json::Value* value = find(key);
        if (!value || value->type != json::Value::Type::Null) return false;
        take(key);
        return true;
    }
    std::optional<JsonObject> object(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        return to_object(key, *value);
    }
    // Arrays of numbers, of points and of objects.
    std::vector<std::uint32_t> integers(const std::string& key) {
        std::vector<std::uint32_t> list;
        for (const json::Value& v : array(key)) list.push_back(to_integer(key, v));
        return list;
    }
    std::vector<float> numbers(const std::string& key) {
        std::vector<float> list;
        for (const json::Value& v : array(key)) list.push_back(to_number(key, v));
        return list;
    }
    std::vector<Vec3> triples(const std::string& key) {
        std::vector<Vec3> list;
        for (const json::Value& v : array(key)) list.push_back(to_triple(key, v));
        return list;
    }
    std::vector<Vec2> pairs(const std::string& key) {
        std::vector<Vec2> list;
        for (const json::Value& v : array(key)) {
            require_count(key, v, 2);
            list.push_back(vec2(to_number(key, v.items[0]), to_number(key, v.items[1])));
        }
        return list;
    }
    std::vector<JsonObject> objects(const std::string& key) {
        std::vector<JsonObject> list;
        for (const json::Value& v : array(key)) list.push_back(to_object(key + "[" + std::to_string(list.size()) + "]", v));
        return list;
    }
    // A number that stands for three equal ones, or a triple.
    std::optional<Vec3> scale(const std::string& key) {
        const json::Value* value = take(key);
        if (!value) return {};
        if (value->type == json::Value::Type::Array) return to_triple(key, *value);
        return vec3(to_number(key, *value));
    }

    std::vector<std::string> keys() const {  // sorted, which decides the order of textures, materials and meshes
        std::vector<std::string> list;
        for (const auto& member : values_->members) list.push_back(member.first);
        return list;
    }
    // Every key must have been asked for by now.
    void finish() const {
        for (const auto& member : values_->members)
            if (!taken_.contains(member.first)) fail(member.first.c_str(), "is not a known key");
    }

private:
    JsonObject(std::string title, std::string prefix, std::shared_ptr<const json::Value> root, const json::Value* values)
        : title_(std::move(title)), prefix_(std::move(prefix)), root_(std::move(root)), values_(values) {
        for (const auto& member : values_->members)
            if (has_nul(member.first)) fail(member.first.c_str(), "is not a known key: it contains a NUL character");
    }

    // JSON may spell one as \u0000. No name of a file or of anything else has one.
    static bool has_nul(const std::string& s) { return s.find('\0') != std::string::npos; }

    const json::Value* find(const std::string& key) const {
        const auto it = values_->members.find(key);
        return it == values_->members.end() ? nullptr : &it->second;
    }
    const json::Value* take(const std::string& key) {
        taken_.insert(key);
        return find(key);
    }
    const std::vector<json::Value>& array(const std::string& key) {
        static const std::vector<json::Value> none;
        const json::Value* value = take(key);
        if (!value) return none;
        if (value->type != json::Value::Type::Array) fail(key, "must be an array");
        return value->items;
    }
    void require_count(const std::string& key, const json::Value& value, std::size_t count) const {
        if (value.type != json::Value::Type::Array || value.items.size() != count)
            fail(key, "must be an array of " + std::to_string(count) + " numbers");
    }
    double to_double(const std::string& key, const json::Value& value) const {
        if (value.type != json::Value::Type::Number) fail(key, "must be a number");
        return value.number;
    }
    float to_number(const std::string& key, const json::Value& value) const {
        const float v = static_cast<float>(to_double(key, value));
        if (!std::isfinite(v)) fail(key, "must be finite");  // 1e50 is a number, but not one of these
        return v;
    }
    std::uint32_t to_integer(const std::string& key, const json::Value& value) const {
        const double v = to_double(key, value);
        if (v < 0 || v > UINT32_MAX || v != std::floor(v)) fail(key, "must be a non-negative integer");
        return static_cast<std::uint32_t>(v);
    }
    Vec3 to_triple(const std::string& key, const json::Value& value) const {
        require_count(key, value, 3);
        return vec3(to_number(key, value.items[0]), to_number(key, value.items[1]), to_number(key, value.items[2]));
    }
    JsonObject to_object(const std::string& key, const json::Value& value) const {
        if (value.type != json::Value::Type::Object) fail(key, "must be an object");
        return {title_, prefix_ + key + ".", root_, &value};
    }

    std::string title_, prefix_;
    std::shared_ptr<const json::Value> root_;  // keeps what values_ points into
    const json::Value* values_;
    std::set<std::string> taken_;
};

}  // namespace sora::io
