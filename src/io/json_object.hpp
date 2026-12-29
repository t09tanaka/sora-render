// Strict reading of JSON through Foundation: every key has to be known and every value of the right type. For
// Objective-C++ files with ARC.
#pragma once

#import <Foundation/Foundation.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "sora/shared/vec.h"

namespace sora::io {

// For the paths that go to Foundation. It has no string for bytes that are no UTF-8, and most of its functions abort the
// program when they get nil instead.
inline NSString* path_string(const std::string& path) {
    NSString* s = @(path.c_str());
    if (!s) throw std::runtime_error("the path is not valid UTF-8: " + path);
    return s;
}

class JsonObject {
public:
    // `title` begins all error messages.
    static JsonObject load(const std::string& path, const std::string& title) {
        NSData* data = [NSData dataWithContentsOfFile:path_string(path)];
        if (!data) throw std::runtime_error("cannot read " + path);
        NSError* error = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
        if (!root) throw std::runtime_error(title + ": " + error.localizedDescription.UTF8String);
        if (![root isKindOfClass:[NSDictionary class]]) throw std::runtime_error(title + ": root must be an object");
        return {title, "", root};
    }

    [[noreturn]] void fail(const std::string& key, const std::string& problem) const {
        throw std::runtime_error(title_ + ": \"" + prefix_ + key + "\" " + problem);
    }

    std::optional<float> number(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        return to_number(key, value);
    }
    std::optional<double> real(const std::string& key) {  // for what single precision is too coarse
        id value = take(key);
        if (!value) return {};
        return to_double(key, value);
    }
    std::optional<std::uint32_t> integer(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        return to_integer(key, value);
    }
    std::optional<Vec3> triple(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        return to_triple(key, value);
    }
    std::optional<std::string> string(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        if (![value isKindOfClass:[NSString class]]) fail(key, "must be a string");
        if (has_nul(value)) fail(key, "must not contain a NUL character");
        return std::string([value UTF8String]);
    }
    std::optional<bool> boolean(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        if (CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID()) fail(key, "must be true or false");
        return [value boolValue];
    }
    bool has(const std::string& key) const { return values_[@(key.c_str())] != nil; }
    bool is_string(const std::string& key) const { return [values_[@(key.c_str())] isKindOfClass:[NSString class]]; }
    // Is the value null? If it is, the key counts as read.
    bool null(const std::string& key) {
        if (![values_[@(key.c_str())] isKindOfClass:[NSNull class]]) return false;
        take(key);
        return true;
    }
    std::optional<JsonObject> object(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        return to_object(key, value);
    }
    // Arrays of numbers, of points and of objects.
    std::vector<std::uint32_t> integers(const std::string& key) {
        std::vector<std::uint32_t> list;
        for (id v in array(key)) list.push_back(to_integer(key, v));
        return list;
    }
    std::vector<float> numbers(const std::string& key) {
        std::vector<float> list;
        for (id v in array(key)) list.push_back(to_number(key, v));
        return list;
    }
    std::vector<Vec3> triples(const std::string& key) {
        std::vector<Vec3> list;
        for (id v in array(key)) list.push_back(to_triple(key, v));
        return list;
    }
    std::vector<Vec2> pairs(const std::string& key) {
        std::vector<Vec2> list;
        for (id v in array(key)) {
            require_count(key, v, 2);
            list.push_back(vec2(to_number(key, v[0]), to_number(key, v[1])));
        }
        return list;
    }
    std::vector<JsonObject> objects(const std::string& key) {
        std::vector<JsonObject> list;
        for (id v in array(key)) list.push_back(to_object(key + "[" + std::to_string(list.size()) + "]", v));
        return list;
    }
    // A number that stands for three equal ones, or a triple.
    std::optional<Vec3> scale(const std::string& key) {
        id value = take(key);
        if (!value) return {};
        if ([value isKindOfClass:[NSArray class]]) return to_triple(key, value);
        return vec3(to_number(key, value));
    }

    std::vector<std::string> keys() const {
        std::vector<std::string> list;
        for (NSString* key in [[values_ allKeys] sortedArrayUsingSelector:@selector(compare:)])
            list.push_back(key.UTF8String);
        return list;
    }
    // Every key must have been asked for by now.
    void finish() const {
        for (NSString* key in values_)
            if (![taken_ containsObject:key]) fail(key.UTF8String, "is not a known key");
    }

private:
    JsonObject(std::string title, std::string prefix, NSDictionary* values)
        : title_(std::move(title)), prefix_(std::move(prefix)), values_(values), taken_([NSMutableSet set]) {
        for (NSString* key in values_)
            if (has_nul(key)) fail(key.UTF8String, "is not a known key: it contains a NUL character");
    }

    // JSON may spell one as \u0000. What follows it would be lost in a C string, and with it the way back to the value.
    static bool has_nul(NSString* s) {
        return std::strlen(s.UTF8String) != [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    }

    id take(const std::string& key) {
        NSString* name = @(key.c_str());
        [taken_ addObject:name];
        return values_[name];
    }
    NSArray* array(const std::string& key) {
        id value = take(key);
        if (value && ![value isKindOfClass:[NSArray class]]) fail(key, "must be an array");
        return value;
    }
    void require_count(const std::string& key, id value, NSUInteger count) const {
        if (![value isKindOfClass:[NSArray class]] || [value count] != count)
            fail(key, "must be an array of " + std::to_string(count) + " numbers");
    }
    double to_double(const std::string& key, id value) const {
        // NSJSONSerialization represents true/false as NSNumber too; reject those.
        if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
            fail(key, "must be a number");
        return [value doubleValue];
    }
    float to_number(const std::string& key, id value) const {
        const float v = static_cast<float>(to_double(key, value));
        if (!std::isfinite(v)) fail(key, "must be finite");  // 1e50 is a number, but not one of these
        return v;
    }
    std::uint32_t to_integer(const std::string& key, id value) const {
        const double v = to_double(key, value);
        if (v < 0 || v > UINT32_MAX || v != std::floor(v)) fail(key, "must be a non-negative integer");
        return static_cast<std::uint32_t>(v);
    }
    Vec3 to_triple(const std::string& key, id value) const {
        require_count(key, value, 3);
        return vec3(to_number(key, value[0]), to_number(key, value[1]), to_number(key, value[2]));
    }
    JsonObject to_object(const std::string& key, id value) const {
        if (![value isKindOfClass:[NSDictionary class]]) fail(key, "must be an object");
        return {title_, prefix_ + key + ".", value};
    }

    std::string title_, prefix_;
    NSDictionary* values_;
    NSMutableSet* taken_;
};

}  // namespace sora::io
