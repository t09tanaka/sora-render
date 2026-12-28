#include "core/asset_cache.hpp"

#include <filesystem>
#include <utility>

namespace sora::scene {

namespace {

// Empty if the path names no file.
std::string key_of(const std::string& path, const std::string& variant) {
    std::error_code error;
    const std::filesystem::path file = std::filesystem::weakly_canonical(path, error);
    if (error) return {};
    const auto size = std::filesystem::file_size(file, error);
    if (error) return {};
    const auto written = std::filesystem::last_write_time(file, error);
    if (error) return {};
    std::string key = file.string();
    for (const std::string& part : {variant, std::to_string(size), std::to_string(static_cast<long long>(written.time_since_epoch().count()))})
        key += '\0' + part;
    return key;
}

std::uint64_t bytes_of(const TextureDesc& t) {
    return t.linear.size() * sizeof(float) + t.srgb8.size() + t.unorm8.size();
}

}  // namespace

std::shared_ptr<const TextureDesc> AssetCache::image(const std::string& path, const std::string& variant,
                                                     const std::function<TextureDesc()>& load) {
    const std::string key = key_of(path, variant);
    if (const auto found = by_key_.find(key); !key.empty() && found != by_key_.end()) {
        ++stats_.image_hits;
        entries_.splice(entries_.begin(), entries_, found->second);
        return found->second->image;
    }
    auto image = std::make_shared<const TextureDesc>(load());
    if (key.empty()) return image;
    ++stats_.image_misses;
    entries_.push_front({key, image, {}, bytes_of(*image)});
    by_key_[key] = entries_.begin();
    by_image_[image.get()] = entries_.begin();
    stats_.bytes += entries_.front().bytes;
    trim();
    return image;
}

std::shared_ptr<const BakedTexture> AssetCache::baked(const TextureView& view) {
    const auto found = by_image_.find(view.image.get());
    if (found == by_image_.end()) return std::make_shared<const BakedTexture>(bake(view));
    const Entries::iterator entry = found->second;
    entries_.splice(entries_.begin(), entries_, entry);
    if (const auto done = entry->baked.find(view.use); done != entry->baked.end()) {
        ++stats_.bake_hits;
        return done->second;
    }
    ++stats_.bake_misses;
    auto baked = std::make_shared<const BakedTexture>(bake(view));
    entry->baked[view.use] = baked;
    entry->bytes += baked->bytes();
    stats_.bytes += baked->bytes();
    trim();
    return baked;
}

// What the scene that is being rendered uses stays alive with it; the cache only lets go of it.
void AssetCache::trim() {
    while (stats_.bytes > limit_ && !entries_.empty()) {
        const Entry& last = entries_.back();
        stats_.bytes -= last.bytes;
        ++stats_.evictions;
        by_key_.erase(last.key);
        by_image_.erase(last.image.get());
        entries_.pop_back();
    }
}

std::shared_ptr<const TextureDesc> cached_image(const std::string& path, const std::string& variant,
                                                const std::function<TextureDesc()>& load) {
    if (AssetCache* cache = AssetCache::current()) return cache->image(path, variant, load);
    return std::make_shared<const TextureDesc>(load());
}

std::shared_ptr<const BakedTexture> cached_bake(const TextureView& view) {
    if (AssetCache* cache = AssetCache::current()) return cache->baked(view);
    return std::make_shared<const BakedTexture>(bake(view));
}

}  // namespace sora::scene
