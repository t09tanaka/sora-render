#include "hal/denoise.hpp"

#include <stdexcept>

#if defined(SORA_HAS_OIDN)
#include <OpenImageDenoise/oidn.hpp>
#include <string>
#endif

namespace sora::hal {

namespace {

void check_images(const RenderOutput& out) {
    const std::size_t pixels = std::size_t{out.width} * out.height;
    if (out.linear.size() != pixels || out.albedo.size() != pixels || out.normal.size() != pixels)
        throw std::invalid_argument("denoising needs the image and its albedo and normal images");
}

}  // namespace

#if defined(SORA_HAS_OIDN)

bool oidn_available() { return true; }

void denoise_oidn(RenderOutput& out) {
    check_images(out);
    // The CPU device takes none of the GPU memory that the renderer is allowed.
    static const oidn::DeviceRef device = [] {
        oidn::DeviceRef d = oidn::newDevice(oidn::DeviceType::CPU);
        d.commit();
        return d;
    }();
    const auto check = [] {
        const char* message = nullptr;
        if (device.getError(message) != oidn::Error::None)
            throw std::runtime_error(std::string("OpenImageDenoise: ") + (message ? message : "unknown error"));
    };
    check();
    const std::size_t bytes = out.linear.size() * sizeof(Vec3);
    const auto copy = [&](const Vec3* pixels) {
        oidn::BufferRef buffer = device.newBuffer(bytes);
        check();
        buffer.write(0, bytes, pixels);
        return buffer;
    };
    const oidn::BufferRef color = copy(out.linear.data()), albedo = copy(out.albedo.data()),
                          normal = copy(out.normal.data());
    oidn::FilterRef filter = device.newFilter("RT");
    const auto image = [&](const char* name, const oidn::BufferRef& buffer) {
        filter.setImage(name, buffer, oidn::Format::Float3, out.width, out.height, 0, sizeof(Vec3));
    };
    image("color", color);
    image("albedo", albedo);
    image("normal", normal);
    image("output", color);
    filter.set("hdr", true);
    filter.set("cleanAux", false);  // the two have the noise of their edges
    filter.commit();
    filter.execute();
    check();
    color.read(0, bytes, out.linear.data());
    check();
}

#else

bool oidn_available() { return false; }

void denoise_oidn(RenderOutput& out) {
    check_images(out);
    throw std::runtime_error(
        "this build has no OpenImageDenoise; configure with -DSORA_ENABLE_OIDN=ON where it is installed, or "
        "denoise the file of --out-exr --aov on with scripts/denoise_exr_blender.py");
}

#endif

}  // namespace sora::hal
