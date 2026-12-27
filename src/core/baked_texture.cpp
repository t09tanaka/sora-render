#include "core/baked_texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace sora::scene {
namespace {

// Texels on their way through the levels: sums that may simply be averaged.
struct Mean {
    std::array<float, 5> v{};  // Color: RGB times weight, weight, alpha. Others: the value or direction
};

// Colours of texels that are not there still count a little, for places where nothing is.
constexpr float kLeastWeight = 1e-3f;

std::uint32_t used_channels(TextureUse use) {
    return use == TextureUse::Normal ? 2 : use == TextureUse::Roughness || use == TextureUse::Metallic ? 1 : 4;
}

float linear_to_srgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; }

std::uint32_t quantized(float v, float most) {
    return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * most + 0.5f);
}

// The texel of an image in the channels of its use, without decoding colours.
class Source {
public:
    Source(const TextureDesc& t, TextureUse use) : t_(t), use_(use) {
        for (std::size_t i = 0; i < 256; ++i) unit_[i] = static_cast<float>(i) / 255.0f;
    }
    std::array<float, 4> stored(std::size_t i) const {
        std::array<float, 4> v;
        if (!t_.linear.empty()) std::copy_n(&t_.linear[i * 4], 4, v.begin());
        else v = bytes(t_.srgb8.empty() ? &t_.unorm8[i * 4] : &t_.srgb8[i * 4]);
        if (use_ == TextureUse::Color || use_ == TextureUse::Environment) return v;
        const auto linear = [&](float c) { return t_.srgb8.empty() ? c : srgb_to_linear(c); };
        if (use_ == TextureUse::Roughness) return {linear(v[1]), 0, 0, 0};
        if (use_ == TextureUse::Metallic) return {linear(v[2]), 0, 0, 0};
        return {linear(v[0]), linear(v[1]), linear(v[2]), 0};
    }
    // Are all values, as far as they are used, multiples of one over `most`? Then integers lose nothing.
    bool fits(std::uint32_t most) const {
        const float scale = static_cast<float>(most);
        const std::size_t channels = use_ == TextureUse::Normal ? 3 : used_channels(use_);
        const std::size_t texels = std::size_t{t_.width} * t_.height;
        for (std::size_t i = 0; i < texels; ++i) {
            const auto v = stored(i);
            for (std::size_t k = 0; k < channels; ++k)
                if (!(v[k] <= 1.0f) || static_cast<float>(quantized(v[k], scale)) / scale != v[k]) return false;
        }
        return true;
    }

private:
    std::array<float, 4> bytes(const std::uint8_t* p) const { return {unit_[p[0]], unit_[p[1]], unit_[p[2]], unit_[p[3]]}; }

    const TextureDesc& t_;
    TextureUse use_;
    std::array<float, 256> unit_;
};

TexelFormat with_channels(std::uint32_t channels, TexelFormat r, TexelFormat rg, TexelFormat rgba) {
    return channels == 1 ? r : channels == 2 ? rg : rgba;
}

// The part of texel `i` out of `count` that covers part of texel k out of `fine`, both along the same side.
struct Overlap {
    std::uint32_t first, count;
    std::array<float, 4> weight;  // adds up to one
};
Overlap overlap(std::uint32_t i, std::uint32_t count, std::uint32_t fine) {
    if (fine == count) return {i, 1, {1.0f}};
    if (fine == 2 * count) return {2 * i, 2, {0.5f, 0.5f}};
    // Halving rounds down, so a texel covers more than two of an odd number, but always less than four.
    const double size = static_cast<double>(fine) / count, from = i * size, to = from + size;
    Overlap o{static_cast<std::uint32_t>(from), 0, {}};
    for (std::uint32_t k = o.first; k < fine && k < to - 1e-9 && o.count < 4; ++k)
        o.weight[o.count++] = static_cast<float>((std::min(to, k + 1.0) - std::max(from, static_cast<double>(k))) / size);
    return o;
}

class Baker {
public:
    Baker(const TextureView& view) : use_(view.use), source_(*view.image, view.use) {
        const TextureDesc& image = *view.image;
        out_.width = image.width;
        out_.height = image.height;
        out_.use = use_;
        const bool color = use_ == TextureUse::Color || use_ == TextureUse::Environment;
        out_.srgb = color && !image.srgb8.empty();
        const std::uint32_t channels = used_channels(use_);
        if (!image.unorm8.empty() || out_.srgb || source_.fits(255))
            out_.format = with_channels(channels, TexelFormat::R8, TexelFormat::RG8, TexelFormat::RGBA8);
        else if (source_.fits(65535))
            out_.format = with_channels(channels, TexelFormat::R16, TexelFormat::RG16, TexelFormat::RGBA16);
        else
            out_.format = with_channels(channels, TexelFormat::R32F, TexelFormat::RG32F, TexelFormat::RGBA32F);
        if (out_.srgb)
            for (std::size_t i = 0; i < 256; ++i) decoded_[i] = srgb_to_linear(static_cast<float>(i) / 255.0f);
    }

    BakedLayout layout() const {
        std::uint32_t levels = 1;
        if (use_ != TextureUse::Environment)
            while (level_side(out_.width, levels - 1) > 1 || level_side(out_.height, levels - 1) > 1) ++levels;
        return {out_.width, out_.height, levels, out_.format};
    }

    BakedTexture run() {
        const std::size_t texels = std::size_t{out_.width} * out_.height;
        std::vector<std::uint8_t>& image = out_.levels.emplace_back(texels * bytes_per_texel(out_.format));
        for (std::size_t i = 0; i < texels; ++i)
            write(image, i, use_ == TextureUse::Normal ? stored_direction(i) : source_.stored(i));
        if (use_ == TextureUse::Environment) return std::move(out_);

        std::vector<Mean> finer, coarse;
        for (std::uint32_t level = 1; level_side(out_.width, level - 1) > 1 || level_side(out_.height, level - 1) > 1; ++level) {
            if (level == 1) coarse = halve(level, [&](std::size_t i) { return first(i); });
            else coarse = halve(level, [&](std::size_t i) { return finer[i]; });
            store(coarse);
            finer = std::move(coarse);
        }
        return std::move(out_);
    }

private:
    Vec3 unit_direction(std::size_t i) const {
        const auto c = source_.stored(i);
        return normalize(vec3(2 * c[0] - 1, 2 * c[1] - 1, std::max(2 * c[2] - 1, 1e-3f)));
    }
    // Two components stand for all three, which is right as they are if their length is one but for rounding.
    std::array<float, 4> stored_direction(std::size_t i) const {
        const auto c = source_.stored(i);
        const float size = length(vec3(2 * c[0] - 1, 2 * c[1] - 1, 2 * c[2] - 1));
        const float rounding = out_.format == TexelFormat::RG8 ? 0.02f : out_.format == TexelFormat::RG16 ? 1e-3f : 0.0f;
        if (std::abs(size - 1.0f) <= rounding && c[2] >= 0.5f) return c;
        const Vec3 n = unit_direction(i);
        return {0.5f + 0.5f * n.x, 0.5f + 0.5f * n.y, 0, 0};
    }

    Mean first(std::size_t i) const {
        if (use_ == TextureUse::Normal) {
            const Vec3 n = unit_direction(i);
            return {{n.x, n.y, n.z}};
        }
        const auto c = source_.stored(i);
        if (use_ == TextureUse::Roughness) return {{fourth_power(c[0])}};
        if (use_ == TextureUse::Metallic) return {{c[0]}};
        const float w = std::max(c[3], kLeastWeight);
        const auto value = [&](float v) { return w * (out_.srgb ? decoded_[quantized(v, 255.0f)] : v); };
        return {{value(c[0]), value(c[1]), value(c[2]), w, c[3]}};
    }

    template <class Fine>
    std::vector<Mean> halve(std::uint32_t level, Fine fine) const {
        const std::uint32_t width = level_side(out_.width, level), height = level_side(out_.height, level);
        const std::uint32_t fine_width = level_side(out_.width, level - 1), fine_height = level_side(out_.height, level - 1);
        std::vector<Mean> out(std::size_t{width} * height);
        std::vector<Overlap> columns(width);
        for (std::uint32_t x = 0; x < width; ++x) columns[x] = overlap(x, width, fine_width);
        for (std::uint32_t y = 0; y < height; ++y) {
            const Overlap rows = overlap(y, height, fine_height);
            for (std::uint32_t x = 0; x < width; ++x) {
                Mean& sum = out[std::size_t{y} * width + x];
                for (std::uint32_t j = 0; j < rows.count; ++j)
                    for (std::uint32_t i = 0; i < columns[x].count; ++i) {
                        const Mean m = fine(std::size_t{rows.first + j} * fine_width + columns[x].first + i);
                        const float w = rows.weight[j] * columns[x].weight[i];
                        for (std::size_t k = 0; k < sum.v.size(); ++k) sum.v[k] += w * m.v[k];
                    }
            }
        }
        return out;
    }

    void store(const std::vector<Mean>& means) {
        std::vector<std::uint8_t>& level = out_.levels.emplace_back(means.size() * bytes_per_texel(out_.format));
        if (use_ == TextureUse::Normal) out_.spread.emplace_back(means.size());
        for (std::size_t i = 0; i < means.size(); ++i) {
            const auto& v = means[i].v;
            if (use_ == TextureUse::Normal) {
                const float size = std::min(length(vec3(v[0], v[1], v[2])), 1.0f);
                const float scale = size > 1e-6f ? 0.5f / size : 0.0f;
                write(level, i, {0.5f + scale * v[0], 0.5f + scale * v[1], 0, 0});
                out_.spread.back()[i] = static_cast<std::uint8_t>(quantized(stored_spread(size), 255.0f));
            } else if (use_ == TextureUse::Color) {
                const auto value = [&](float c) { return out_.srgb ? linear_to_srgb(c / v[3]) : c / v[3]; };
                write(level, i, {value(v[0]), value(v[1]), value(v[2]), v[4]});
            } else {
                write(level, i, {use_ == TextureUse::Roughness ? fourth_root(v[0]) : v[0], 0, 0, 0});
            }
        }
    }

    void write(std::vector<std::uint8_t>& level, std::size_t i, const std::array<float, 4>& v) const {
        const std::uint32_t channels = channels_of(out_.format), size = bytes_per_texel(out_.format) / channels;
        std::uint8_t* p = &level[i * channels * size];
        for (std::size_t k = 0; k < channels; ++k, p += size) {
            const auto small = static_cast<std::uint8_t>(quantized(v[k], 255.0f));
            const auto large = static_cast<std::uint16_t>(quantized(v[k], 65535.0f));
            if (size == 1) *p = small;
            else if (size == 2) std::memcpy(p, &large, 2);
            else std::memcpy(p, &v[k], 4);
        }
    }

    TextureUse use_;
    Source source_;
    std::array<float, 256> decoded_{};
    BakedTexture out_;
};

}  // namespace

std::uint32_t channels_of(TexelFormat format) {
    constexpr std::array<std::uint32_t, 3> kChannels = {1, 2, 4};
    return kChannels[static_cast<std::size_t>(format) % 3];
}
std::uint32_t bytes_per_texel(TexelFormat format) { return channels_of(format) << (static_cast<std::uint32_t>(format) / 3); }

std::uint64_t BakedTexture::bytes() const {
    std::uint64_t sum = 0;
    for (const auto* list : {&levels, &spread})
        for (const auto& level : *list) sum += level.size();
    return sum;
}

TextureViews texture_views(const SceneState& state) {
    TextureViews views;
    views.list.push_back({state.environment_map, TextureUse::Environment});
    const auto view = [&](std::uint32_t& texture, TextureUse use) {
        if (texture == kNoTexture) return;
        const TextureView wanted{state.textures[texture].value->data, use};
        auto it = std::find(views.list.begin(), views.list.end(), wanted);
        if (it == views.list.end()) it = views.list.insert(it, wanted);
        texture = static_cast<std::uint32_t>(it - views.list.begin());
    };
    for (const auto& slot : state.materials) {
        Material m = slot.value.value_or(Material{});
        view(m.base_color_tex, TextureUse::Color);
        view(m.roughness_tex, TextureUse::Roughness);
        view(m.metallic_tex, TextureUse::Metallic);
        view(m.emission_tex, TextureUse::Color);
        view(m.normal_tex, TextureUse::Normal);
        views.materials.push_back(m);
    }
    return views;
}

BakedTexture bake(const TextureView& view) { return Baker(view).run(); }

BakedLayout baked_layout(const TextureView& view) { return Baker(view).layout(); }

}  // namespace sora::scene
