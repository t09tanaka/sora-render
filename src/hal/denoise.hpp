// OpenImageDenoise for the path tracing mode, only in builds with SORA_ENABLE_OIDN.
#pragma once

#include "hal/render_backend.hpp"

namespace sora::hal {

bool oidn_available();

// Denoises out.linear with the help of out.albedo and out.normal, on the CPU. The displayed image stays as it
// was until develop(). Throws std::runtime_error without OpenImageDenoise, std::invalid_argument without the
// two other images.
void denoise_oidn(RenderOutput& out);

}  // namespace sora::hal
