// PNG through ImageIO and JSON parsing through Foundation: no third-party code on macOS.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "io/io.hpp"

namespace sora::io {

void write_png(const std::string& path, std::uint32_t width, std::uint32_t height,
               const std::vector<std::uint8_t>& rgba8) {
    if (rgba8.size() != std::size_t{width} * height * 4) throw std::invalid_argument("write_png: size mismatch");
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    bool ok = false;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, rgba8.data(), rgba8.size(), nullptr);
        CGImageRef image =
            CGImageCreate(width, height, 8, 32, std::size_t{width} * 4, space,
                          static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrderDefault, provider,
                          nullptr, false, kCGRenderingIntentDefault);
        CGImageDestinationRef file =
            CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
        if (image && file) {
            CGImageDestinationAddImage(file, image, nullptr);
            ok = CGImageDestinationFinalize(file);
        }
        if (file) CFRelease(file);
        CGImageRelease(image);
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(space);
    }
    if (!ok) throw std::runtime_error("cannot write " + path);
}

namespace {

[[noreturn]] void bad(const std::string& key, const char* expected) {
    throw std::runtime_error("shot JSON: \"" + key + "\" " + expected);
}

double number(const std::string& key, id value) {
    // NSJSONSerialization represents true/false as NSNumber too; reject those.
    if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
        bad(key, "must be a number");
    return [value doubleValue];
}

std::uint32_t integer(const std::string& key, id value) {
    const double v = number(key, value);
    if (v < 0 || v > UINT32_MAX || v != std::floor(v)) bad(key, "must be a non-negative integer");
    return static_cast<std::uint32_t>(v);
}

Vec3 triple(const std::string& key, id value) {
    if (![value isKindOfClass:[NSArray class]] || [value count] != 3) bad(key, "must be an array of three numbers");
    return vec3(static_cast<float>(number(key, value[0])), static_cast<float>(number(key, value[1])),
                static_cast<float>(number(key, value[2])));
}

}  // namespace

Shot load_shot(const std::string& path) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:@(path.c_str())];
        if (!data) throw std::runtime_error("cannot read " + path);
        NSError* error = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
        if (!root) throw std::runtime_error("shot JSON: " + std::string(error.localizedDescription.UTF8String));
        if (![root isKindOfClass:[NSDictionary class]]) throw std::runtime_error("shot JSON: root must be an object");

        Shot shot;
        for (NSString* name in root) {
            const std::string key = name.UTF8String;
            id value = root[name];
            if (key == "camera") {
                if (![value isKindOfClass:[NSDictionary class]]) bad(key, "must be an object");
                for (NSString* sub in value) {
                    const std::string k = sub.UTF8String;
                    if (k == "position") shot.camera_position = triple("camera.position", value[sub]);
                    else if (k == "target") shot.camera_target = triple("camera.target", value[sub]);
                    else if (k == "up") shot.camera_up = triple("camera.up", value[sub]);
                    else if (k == "vfov_deg") {
                        shot.camera_vfov_deg = static_cast<float>(number("camera.vfov_deg", value[sub]));
                        if (!(*shot.camera_vfov_deg > 0.0f && *shot.camera_vfov_deg < 180.0f))
                            bad("camera.vfov_deg", "must be between 0 and 180");
                    } else bad("camera." + k, "is not a known key");
                }
            } else if (key == "exposure_ev") shot.exposure_ev = static_cast<float>(number(key, value));
            else if (key == "time") shot.time = static_cast<float>(number(key, value));
            else if (key == "spp") shot.spp = integer(key, value);
            else if (key == "max_bounces") shot.max_bounces = integer(key, value);
            else if (key == "seed") shot.seed = integer(key, value);
            else bad(key, "is not a known key");
        }
        return shot;
    }
}

}  // namespace sora::io
