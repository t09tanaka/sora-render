// The tests of the fast mode in SORA_TESTS once more, for the CUDA backend.
#include "test_util.hpp"

namespace sora::hal {
namespace {

// The fast mode under test next to a path tracer that is known to be right and quick. Without a GPU the kernels of the
// CUDA backend run on the CPU, which would take minutes for a reference image.
class FastModeOfCuda final : public RenderBackend {
public:
    const char* name() const override { return "cuda"; }
    UploadStats upload_snapshot(const scene::Snapshot& snapshot) override {
        reference_->upload_snapshot(snapshot);
        return cuda_->upload_snapshot(snapshot);
    }
    void render(const RenderConfig& config, RenderOutput& output) override {
        (config.mode == RenderMode::kFast ? cuda_ : reference_)->render(config, output);
    }

private:
    std::unique_ptr<RenderBackend> cuda_ = make_cuda_backend();
#if defined(SORA_HAS_METAL)
    std::unique_ptr<RenderBackend> reference_ = make_metal_backend();
#else
    std::unique_ptr<RenderBackend> reference_ = make_cuda_backend();
#endif
};

std::unique_ptr<RenderBackend> make_tested_backend() { return std::make_unique<FastModeOfCuda>(); }

}  // namespace
}  // namespace sora::hal

#define make_metal_backend make_tested_backend
#include SORA_TESTS
