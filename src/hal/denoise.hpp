// OpenImageDenoise for the path tracing mode, only in builds with SORA_ENABLE_OIDN.
#pragma once

#include "hal/render_backend.hpp"

namespace sora::hal {

bool oidn_available();

// Denoises out.linear with the help of out.albedo and out.normal, on a GPU if OpenImageDenoise can use one and
// else on the CPU, or always on the CPU with SORA_OIDN_DEVICE=cpu in the environment. The displayed image stays
// as it was until develop(). The buffers and the filter are kept for the next image of the same size. May be
// called from any thread. Throws std::runtime_error without OpenImageDenoise, std::invalid_argument without the
// two other images.
void denoise_oidn(RenderOutput& out);

// Whether denoise_oidn() runs on a GPU. False without OpenImageDenoise.
bool oidn_uses_gpu();
// How often denoise_oidn() has had to make its filter, which the tests look at.
std::uint64_t oidn_filter_builds();

}  // namespace sora::hal
