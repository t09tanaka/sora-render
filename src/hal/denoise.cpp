#include "hal/denoise.hpp"

#include <stdexcept>

#if defined(SORA_HAS_OIDN)
#include <OpenImageDenoise/oidn.hpp>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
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

namespace {

// The device and, for the size of the last image, the buffers and the committed filter. Frames of one sequence
// share them: making the filter anew takes a good part of the time of a small denoise.
struct Denoiser {
    std::mutex mutex;
    oidn::DeviceRef device;  // before what is made on it
    oidn::BufferRef color, albedo, normal;
    oidn::FilterRef filter;
    std::uint32_t width = 0, height = 0;
    std::uint64_t builds = 0;

    bool gpu() const { return device.get<oidn::DeviceType>("type") != oidn::DeviceType::CPU; }

    void forget() {
        filter = {};
        color = albedo = normal = {};
        width = height = 0;
    }

    std::string error() {
        const char* message = nullptr;
        if (device.getError(message) == oidn::Error::None) return {};
        return message ? message : "unknown error";
    }

    bool open(oidn::DeviceType type) {
        forget();
        device = oidn::newDevice(type);
        if (device) device.commit();
        const char* message = nullptr;
        if (device && device.getError(message) == oidn::Error::None) return true;
        if (!device) oidn::getError(message);  // of the thread, which is where a failed newDevice leaves it
        device = {};
        return false;
    }

    void open_cpu() {
        if (!open(oidn::DeviceType::CPU)) throw std::runtime_error("OpenImageDenoise: no CPU device");
    }

    // A GPU if the library has a device for one that works, else the CPU. SORA_OIDN_DEVICE=cpu keeps it off the
    // GPU, whose memory it would share with the renderer.
    void ensure_device() {
        if (device) return;
        const char* wanted = std::getenv("SORA_OIDN_DEVICE");
        if (wanted && std::string_view(wanted) == "cpu") return open_cpu();
        if (!open(oidn::DeviceType::Default)) open_cpu();
    }

    // Leaves the denoised image in `color`. Returns what went wrong, or nothing.
    std::string execute(const RenderOutput& out) {
        const std::size_t bytes = out.linear.size() * sizeof(Vec3);
        if (!filter || out.width != width || out.height != height) {
            forget();
            color = device.newBuffer(bytes);
            albedo = device.newBuffer(bytes);
            normal = device.newBuffer(bytes);
            if (std::string e = error(); !e.empty()) return e;
            filter = device.newFilter("RT");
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
            if (std::string e = error(); !e.empty()) return e;
            width = out.width;
            height = out.height;
            ++builds;
        }
        color.write(0, bytes, out.linear.data());
        albedo.write(0, bytes, out.albedo.data());
        normal.write(0, bytes, out.normal.data());
        filter.execute();
        return error();
    }
};

// Never destroyed: the libraries behind a GPU device may be gone before static objects are.
Denoiser& denoiser() {
    static Denoiser* const d = new Denoiser;
    return *d;
}

}  // namespace

bool oidn_available() { return true; }

bool oidn_uses_gpu() {
    Denoiser& d = denoiser();
    const std::lock_guard lock(d.mutex);
    d.ensure_device();
    return d.gpu();
}

std::uint64_t oidn_filter_builds() {
    Denoiser& d = denoiser();
    const std::lock_guard lock(d.mutex);
    return d.builds;
}

void denoise_oidn(RenderOutput& out) {
    check_images(out);
    Denoiser& d = denoiser();
    const std::lock_guard lock(d.mutex);
    d.ensure_device();
    std::string error = d.execute(out);  // out is as it was until this has worked
    if (!error.empty() && d.gpu()) {     // out of memory, or a driver that does not do what it says
        std::fprintf(stderr, "sora: OpenImageDenoise on the GPU failed (%s), going on with the CPU\n", error.c_str());
        d.open_cpu();
        error = d.execute(out);
    }
    if (error.empty()) {
        d.color.read(0, out.linear.size() * sizeof(Vec3), out.linear.data());
        error = d.error();
    }
    if (!error.empty()) {
        d.forget();
        throw std::runtime_error("OpenImageDenoise: " + error);
    }
}

#else

bool oidn_available() { return false; }

bool oidn_uses_gpu() { return false; }

std::uint64_t oidn_filter_builds() { return 0; }

void denoise_oidn(RenderOutput& out) {
    check_images(out);
    throw std::runtime_error(
        "this build has no OpenImageDenoise; configure with -DSORA_ENABLE_OIDN=ON where it is installed, or "
        "denoise the file of --out-exr --aov on with scripts/denoise_exr_blender.py");
}

#endif

}  // namespace sora::hal
