// Images as the backends sample them: one per use, in the smallest format that keeps the values, with all smaller
// versions of itself. How they are looked up: include/sora/shared/texture.h.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "core/scene.hpp"
#include "sora/shared/texture.h"

namespace sora::scene {

// What an image is read for decides which channels are kept and what the mean of several texels is.
enum class TextureUse {
    Color,        // RGB and alpha: the mean of linear colours, each as far as it is there
    Roughness,    // green: the mean of alpha^2 = roughness^4, in the first channel of what is kept
    Metallic,     // blue: the plain mean, likewise
    Normal,       // directions: the direction of their sum, and how far they spread around it
    Environment,  // as Color, but only the image itself, because light samples count on its texels
};

struct TextureView {
    std::shared_ptr<const TextureDesc> image;  // or null
    TextureUse use = TextureUse::Color;
    friend bool operator==(const TextureView&, const TextureView&) = default;
};

struct TextureViews {
    std::vector<TextureView> list;    // the environment map, or an empty one, and then whatever materials use
    std::vector<Material> materials;  // of the snapshot, by slot, with indices into this list
};
inline constexpr std::uint32_t kEnvironmentView = 0;
TextureViews texture_views(const SceneState& state);

enum class TexelFormat { R8, RG8, RGBA8, R16, RG16, RGBA16, R32F, RG32F, RGBA32F };  // integers stand for [0, 1]
std::uint32_t channels_of(TexelFormat format);
std::uint32_t bytes_per_texel(TexelFormat format);

struct BakedTexture {
    std::uint32_t width = 0, height = 0;
    TexelFormat format = TexelFormat::RGBA8;
    TextureUse use = TextureUse::Color;
    bool srgb = false;  // RGB is encoded
    std::vector<std::vector<std::uint8_t>> levels;  // level k has the size level_side() of the image
    // Of normal maps: stored_spread() for each texel of level k + 1, as R8.
    std::vector<std::vector<std::uint8_t>> spread;

    std::uint64_t bytes() const;
};
BakedTexture bake(const TextureView& view);
// The size and format that bake() chooses, and for how many levels, without doing the work.
struct BakedLayout {
    std::uint32_t width, height, levels;
    TexelFormat format;
};
BakedLayout baked_layout(const TextureView& view);

}  // namespace sora::scene
