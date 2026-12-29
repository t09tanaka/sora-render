// Images through ImageIO, and batch files through Foundation: no third-party code on macOS.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "io/io.hpp"
#include "io/json_object.hpp"
#include "io/qoi.hpp"

namespace sora::io {

namespace {

// For the paths that go to Foundation. It has no string for bytes that are no UTF-8, and most of its functions abort the
// program when they get nil instead.
NSString* path_string(const std::string& path) {
    NSString* s = @(path.c_str());
    if (!s) throw std::runtime_error("the path is not valid UTF-8: " + path);
    return s;
}

}  // namespace

void write_png(const std::string& path, std::uint32_t width, std::uint32_t height,
               std::span<const std::uint8_t> rgba8) {
    if (rgba8.size() != std::size_t{width} * height * 4) throw std::invalid_argument("write_png: size mismatch");
    NSString* name = path_string(path);
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    bool ok = false;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:name];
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

// The same pixels with other notes on what they mean, or null. The caller releases it.
CGImageRef relabelled(CGImageRef image, CGColorSpaceRef space, CGImageAlphaInfo alpha) {
    const CGBitmapInfo info = (CGImageGetBitmapInfo(image) & ~kCGBitmapAlphaInfoMask) | static_cast<CGBitmapInfo>(alpha);
    return CGImageCreate(CGImageGetWidth(image), CGImageGetHeight(image), CGImageGetBitsPerComponent(image),
                         CGImageGetBitsPerPixel(image), CGImageGetBytesPerRow(image), space, info,
                         CGImageGetDataProvider(image), CGImageGetDecode(image), false, kCGRenderingIntentDefault);
}

// Draws the image into `values`, premultiplied RGBA floats in the colours of `space`.
bool draw(CGImageRef image, CGColorSpaceRef space, std::vector<float>& values) {
    const std::size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    values.assign(width * height * 4, 0.0f);
    const auto layout = static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) | kCGBitmapFloatComponents |
                        kCGBitmapByteOrder32Host;
    CGContextRef context = CGBitmapContextCreate(values.data(), width, height, 32, width * 16, space, layout);
    if (!context) return false;
    CGContextSetBlendMode(context, kCGBlendModeCopy);
    CGContextDrawImage(context, CGRectMake(0, 0, static_cast<double>(width), static_cast<double>(height)), image);
    CGContextRelease(context);
    return true;
}

// The image as RGBA floats, not premultiplied. Colours are converted to linear sRGB unless `raw`, which keeps the
// numbers of the file whatever colour space it claims to have.
std::vector<float> draw_floats(CGImageRef image, bool raw) {
    CGColorSpaceRef own = CGImageGetColorSpace(image);
    const CGColorSpaceModel model = own ? CGColorSpaceGetModel(own) : kCGColorSpaceModelUnknown;
    const bool gray = raw && model == kCGColorSpaceModelMonochrome;
    CGColorSpaceRef space = raw && model == kCGColorSpaceModelRGB ? CGColorSpaceRetain(own)
                            : raw && !gray ? CGColorSpaceCreateWithName(kCGColorSpaceExtendedSRGB)
                                           : CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
    // Gray that calls itself linear stays as it is on its way into a linear space.
    CGColorSpaceRef label = gray ? CGColorSpaceCreateWithName(kCGColorSpaceLinearGray) : CGColorSpaceRetain(own);
    CGImageRef source = gray ? relabelled(image, label, CGImageGetAlphaInfo(image)) : CGImageRetain(image);
    std::vector<float> values, alpha;
    bool ok = source && draw(source, space, values);
    // Drawing multiplies colours by alpha, which loses those of transparent pixels. So they are drawn again without it.
    CGImageRef opaque = ok && CGImageGetAlphaInfo(image) == kCGImageAlphaLast
                            ? relabelled(image, label, kCGImageAlphaNoneSkipLast)
                            : nullptr;
    if (opaque) {
        alpha.resize(values.size() / 4);
        for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = values[i * 4 + 3];
        ok = draw(opaque, space, values);
    }
    CGImageRelease(opaque);
    CGImageRelease(source);
    CGColorSpaceRelease(label);
    CGColorSpaceRelease(space);
    if (!ok) return {};
    for (std::size_t i = 0; i < values.size(); i += 4) {
        const float multiplied_by = values[i + 3];  // one if drawn without alpha
        for (std::size_t k = 0; k < 3; ++k) {
            const float v = multiplied_by > 0.0f ? values[i + k] / multiplied_by : 0.0f;
            values[i + k] = std::isfinite(v) ? std::max(v, 0.0f) : 0.0f;
        }
        if (opaque) values[i + 3] = alpha[i / 4];
    }
    return values;
}

// The bytes of an image as they are in the file, or nothing if they have an unusual layout. Unlike drawing, this keeps
// the colours of transparent pixels.
std::vector<std::uint8_t> plain_bytes(CGImageRef image) {
    CGColorSpaceRef space = CGImageGetColorSpace(image);
    const CGColorSpaceModel model = space ? CGColorSpaceGetModel(space) : kCGColorSpaceModelUnknown;
    const std::size_t channels = CGImageGetBitsPerPixel(image) / 8, stride = CGImageGetBytesPerRow(image);
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
    const CGBitmapInfo order = CGImageGetBitmapInfo(image) & kCGBitmapByteOrderMask;
    const bool gray = model == kCGColorSpaceModelMonochrome && channels <= 2;
    const bool rgb = model == kCGColorSpaceModelRGB && (channels == 3 || channels == 4);
    const bool has_alpha = channels == 2 || channels == 4;
    if (CGImageGetBitsPerComponent(image) != 8 || !(gray || rgb) ||
        (order != kCGBitmapByteOrderDefault && !(channels == 4 && order == kCGBitmapByteOrder32Big)) ||
        !(alpha == kCGImageAlphaNone || (has_alpha && (alpha == kCGImageAlphaLast || alpha == kCGImageAlphaNoneSkipLast))))
        return {};
    CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(image));
    if (!data) return {};
    const std::size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    std::vector<std::uint8_t> out;
    if (static_cast<std::size_t>(CFDataGetLength(data)) >= stride * (height - 1) + width * channels) {
        out.reserve(width * height * 4);
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                const std::uint8_t* p = CFDataGetBytePtr(data) + y * stride + x * channels;
                const std::uint8_t a = alpha == kCGImageAlphaLast ? p[channels - 1] : std::uint8_t{255};
                out.insert(out.end(), {p[0], p[gray ? 0 : 1], p[gray ? 0 : 2], a});
            }
    }
    CFRelease(data);
    return out;
}

scene::TextureDesc from_bytes(std::uint32_t width, std::uint32_t height, std::vector<std::uint8_t> rgba8, bool srgb) {
    scene::TextureDesc t{width, height, {}, {}};
    (srgb ? t.srgb8 : t.unorm8) = std::move(rgba8);
    return t;
}

}  // namespace

namespace {

// The first image of the source, which this releases.
scene::TextureDesc read_image(CGImageSourceRef source, bool srgb, const std::string& name) {
    scene::TextureDesc texture;
    NSDictionary* options = @{(__bridge NSString*)kCGImageSourceShouldAllowFloat : @YES};
    CGImageRef image = source ? CGImageSourceCreateImageAtIndex(source, 0, (__bridge CFDictionaryRef)options) : nullptr;
    // So far only the header has been read. The pixels take memory from here on.
    const bool too_large =
        image && (CGImageGetWidth(image) > scene::kMaxTextureSide || CGImageGetHeight(image) > scene::kMaxTextureSide);
    if (image && !too_large) {
        const auto width = static_cast<std::uint32_t>(CGImageGetWidth(image));
        const auto height = static_cast<std::uint32_t>(CGImageGetHeight(image));
        std::vector<std::uint8_t> bytes = plain_bytes(image);
        if (!bytes.empty()) texture = from_bytes(width, height, std::move(bytes), srgb);
        else if (std::vector<float> values = draw_floats(image, !srgb); !values.empty())
            texture = {width, height, std::move(values), {}};
    }
    CGImageRelease(image);
    if (source) CFRelease(source);
    if (too_large)
        throw std::runtime_error(name + ": images may have at most " + std::to_string(scene::kMaxTextureSide) +
                                 " pixels along a side");
    if (texture.width == 0) throw std::runtime_error("cannot read image " + name);
    return texture;
}

}  // namespace

scene::TextureDesc load_image(const std::string& path, bool srgb) {
    if (std::filesystem::path(path).extension() == ".qoi") {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot read " + path);
        QoiImage image = decode_qoi({std::istreambuf_iterator<char>(file), {}}, scene::kMaxTextureSide);
        return from_bytes(image.width, image.height, std::move(image.rgba8), srgb);
    }
    NSString* name = path_string(path);
    @autoreleasepool {
        return read_image(CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:name], nullptr), srgb, path);
    }
}

scene::TextureDesc decode_image(std::span<const std::uint8_t> file, bool srgb, const std::string& name) {
    @autoreleasepool {
        CFDataRef data = CFDataCreate(nullptr, file.data(), static_cast<CFIndex>(file.size()));
        CGImageSourceRef source = data ? CGImageSourceCreateWithData(data, nullptr) : nullptr;
        if (data) CFRelease(data);
        return scene::compact(read_image(source, srgb, name));
    }
}
bool can_decode_images() { return true; }

void in_memory_pool(const std::function<void()>& work) {
    std::exception_ptr error;
    @autoreleasepool {
        try {
            work();
        } catch (...) {
            error = std::current_exception();  // leaving the pool by an exception would not drain it
        }
    }
    if (error) std::rethrow_exception(error);
}

std::vector<BatchJob> load_batch(const std::string& path) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:path_string(path)];
        if (!data) throw std::runtime_error("cannot read " + path);
        NSError* error = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
        if (!root) throw std::runtime_error("batch JSON: " + std::string(error.localizedDescription.UTF8String));
        if (![root isKindOfClass:[NSArray class]] || [root count] == 0)
            throw std::runtime_error("batch JSON: the root must be an array of jobs");
        std::vector<BatchJob> jobs;
        for (id item in (NSArray*)root) {
            const std::string where = "batch JSON: job " + std::to_string(jobs.size()) + ": ";
            if (![item isKindOfClass:[NSDictionary class]]) throw std::runtime_error(where + "must be an object");
            NSDictionary* object = item;
            BatchJob job;
            std::vector<std::string> extra;
            for (NSString* name in [[object allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
                const std::string key = name.UTF8String;
                id value = object[name];
                const auto text = [&](id v) -> std::string {
                    if (![v isKindOfClass:[NSString class]] ||
                        std::strlen([v UTF8String]) != [v lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
                        throw std::runtime_error(where + key + " must be a string");
                    return [v UTF8String];
                };
                if (key == "extra_args") {
                    if (![value isKindOfClass:[NSArray class]])
                        throw std::runtime_error(where + "extra_args must be an array of strings");
                    for (id v in (NSArray*)value) extra.push_back(text(v));
                    continue;
                }
                const bool number = key == "frames" || key == "width" || key == "height" || key == "spp" ||
                                    key == "seed" || key == "warmup";
                if (!number && key != "scene" && key != "scene_file" && key != "gltf" && key != "out" &&
                    key != "frame_range" && key != "mode")
                    throw std::runtime_error(where + key + " is not a known key");
                std::string flag = "--" + key;
                std::replace(flag.begin(), flag.end(), '_', '-');
                job.args.push_back(flag);
                if (!number) {
                    job.args.push_back(text(value));
                    continue;
                }
                if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
                    throw std::runtime_error(where + key + " must be a number");
                job.args.push_back([value stringValue].UTF8String);  // the command line says what it accepts
            }
            job.args.insert(job.args.end(), extra.begin(), extra.end());
            jobs.push_back(std::move(job));
        }
        return jobs;
    }
}

Shot load_shot(const std::string& path) {
    @autoreleasepool {
        JsonObject root = JsonObject::load(path, "shot JSON");
        Shot shot;
        if (auto camera = root.object("camera")) {
            shot.camera_position = camera->triple("position");
            shot.camera_target = camera->triple("target");
            shot.camera_up = camera->triple("up");
            shot.camera_vfov_deg = camera->number("vfov_deg");
            if (shot.camera_vfov_deg && !(*shot.camera_vfov_deg > 0.0f && *shot.camera_vfov_deg < 180.0f))
                camera->fail("vfov_deg", "must be between 0 and 180");
            shot.aperture = camera->number("aperture");
            shot.f_stop = camera->number("f_stop");
            shot.focus_distance = camera->number("focus_distance");
            shot.aperture_blades = camera->integer("aperture_blades");
            if (shot.aperture && shot.f_stop) camera->fail("f_stop", "and aperture exclude each other");
            if (shot.aperture && !(*shot.aperture >= 0.0f)) camera->fail("aperture", "must not be negative");
            if (shot.f_stop && !(*shot.f_stop > 0.0f)) camera->fail("f_stop", "must be positive");
            shot.lens.sensor_height_mm = camera->number("sensor_height_mm");
            shot.lens.focal_length_mm = camera->number("focal_length_mm");
            shot.lens.anamorphic_squeeze = camera->number("anamorphic_squeeze");
            shot.lens.catseye = camera->number("catseye");
            shot.lens.distortion_k1 = camera->number("distortion_k1");
            shot.lens.distortion_k2 = camera->number("distortion_k2");
            shot.lens.breathing = camera->number("breathing");
            shot.lens.handheld = camera->number("handheld");
            if (shot.camera_vfov_deg && shot.lens.focal_length_mm)
                camera->fail("focal_length_mm", "and vfov_deg exclude each other");
            camera->finish();
        }
        shot.exposure_ev = root.number("exposure_ev");
        shot.time = root.number("time");
        shot.spp = root.integer("spp");
        shot.max_bounces = root.integer("max_bounces");
        shot.seed = root.integer("seed");
        shot.shutter_angle = root.number("shutter_angle");
        if (shot.shutter_angle && !(*shot.shutter_angle >= 0.0f && *shot.shutter_angle <= 360.0f))
            root.fail("shutter_angle", "must be from 0 to 360");
        shot.shutter_steps = root.integer("shutter_steps");
        shot.fps = root.real("fps");
        if (shot.fps && !valid_fps(*shot.fps)) root.fail("fps", "must be from 1 to 1000");
        root.finish();
        return shot;
    }
}

LensProfile load_lens_profile(const std::string& path) {
    @autoreleasepool {
        JsonObject root = JsonObject::load(path, "lens profile JSON");
        LensProfile p;
        root.string("name");
        root.string("comment");
        p.sensor_height_mm = root.number("sensor_height_mm");
        p.focal_length_mm = root.number("focal_length_mm");
        p.f_stop = root.number("f_stop");
        p.focus_distance = root.number("focus_distance");
        p.aperture_blades = root.integer("aperture_blades");
        p.anamorphic_squeeze = root.number("anamorphic_squeeze");
        p.catseye = root.number("catseye");
        p.distortion_k1 = root.number("distortion_k1");
        p.distortion_k2 = root.number("distortion_k2");
        p.breathing = root.number("breathing");
        p.handheld = root.number("handheld");
        root.finish();
        return p;
    }
}

}  // namespace sora::io
