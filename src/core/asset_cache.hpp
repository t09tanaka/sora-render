// Images that several renders of one process share: decoded once per file, and their baked form once per use.
// Nothing is kept unless a cache is installed, so that a single render behaves as ever.
#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <string>

#include "core/baked_texture.hpp"
#include "core/scene.hpp"

namespace sora::scene {

class AssetCache {
public:
    struct Stats {
        std::uint64_t image_hits = 0, image_misses = 0, bake_hits = 0, bake_misses = 0, bytes = 0, evictions = 0;
    };

    // Images and their baked forms take at most `limit_bytes` of host memory; the least recently used go first.
    explicit AssetCache(std::uint64_t limit_bytes) : limit_(limit_bytes) {}

    // What load() makes of the file, from the cache if it has not changed since. `variant` tells apart the ways of
    // reading it. A path that names no file is left to load() to report.
    std::shared_ptr<const TextureDesc> image(const std::string& path, const std::string& variant,
                                             const std::function<TextureDesc()>& load);
    // bake() of an image that image() has given out; of others, without keeping it.
    std::shared_ptr<const BakedTexture> baked(const TextureView& view);
    const Stats& stats() const { return stats_; }

    // The cache of this process, or null.
    static AssetCache* current() { return current_; }
    static void install(AssetCache* cache) { current_ = cache; }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const TextureDesc> image;
        std::map<TextureUse, std::shared_ptr<const BakedTexture>> baked;
        std::uint64_t bytes = 0;
    };
    using Entries = std::list<Entry>;  // the most recently used first

    void trim();

    static inline AssetCache* current_ = nullptr;
    std::uint64_t limit_;
    Entries entries_;
    std::map<std::string, Entries::iterator> by_key_;
    std::map<const TextureDesc*, Entries::iterator> by_image_;
    Stats stats_;
};

// image() of the current cache, or just load().
std::shared_ptr<const TextureDesc> cached_image(const std::string& path, const std::string& variant,
                                                const std::function<TextureDesc()>& load);
// baked() of the current cache, or just bake().
std::shared_ptr<const BakedTexture> cached_bake(const TextureView& view);

}  // namespace sora::scene
