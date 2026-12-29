// AssetCache: one decoding per file and reading, one baking per use, and no more bytes than it was given.
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "core/asset_cache.hpp"
#include "test_util.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

int loads = 0;

TextureDesc load() {
    ++loads;
    return {4, 4, {}, {}, std::vector<std::uint8_t>(64, 200)};
}

std::string file(const std::string& name, const std::string& content) {
    const auto path = std::filesystem::temp_directory_path() / ("sora_asset_cache_" + std::to_string(getpid()) + "_" + name);
    std::ofstream(path, std::ios::binary) << content;
    return path.string();
}

void shares_what_was_read() {
    const std::string a = file("a", "one");
    AssetCache cache(1u << 20);
    AssetCache::install(&cache);
    loads = 0;
    const auto first = cached_image(a, "linear", load);
    // The same file by another name.
    const auto path = std::filesystem::path(a);
    const auto again = cached_image((path.parent_path() / "." / path.filename()).string(), "linear", load);
    CHECK(loads == 1 && first == again);
    CHECK(cached_image(a, "srgb", load) != first && loads == 2);
    const auto baked = cached_bake({first, TextureUse::Color});
    CHECK(cached_bake({first, TextureUse::Color}) == baked);
    CHECK(cached_bake({first, TextureUse::Roughness}) != baked);
    CHECK(baked->levels == bake({first, TextureUse::Color}).levels);
    CHECK(cache.stats().image_hits == 1 && cache.stats().image_misses == 2);
    CHECK(cache.stats().bake_hits == 1 && cache.stats().bake_misses == 2);
    file("a", "another one");  // a file that has changed is read again
    CHECK(cached_image(a, "linear", load) != first && loads == 3);
    AssetCache::install(nullptr);
    CHECK(cached_image(a, "linear", load) != cached_image(a, "linear", load));
}

void keeps_to_its_limit() {
    const std::string a = file("a", "one"), b = file("b", "two"), c = file("c", "three");
    AssetCache cache(128);  // two of these images
    loads = 0;
    const auto first = cache.image(a, "", load);
    cache.image(b, "", load);
    cache.image(a, "", load);
    cache.image(c, "", load);  // b has not been used for the longest time
    CHECK(cache.stats().bytes == 128 && cache.stats().evictions == 1 && loads == 3);
    CHECK(cache.image(a, "", load) == first && loads == 3);
    cache.image(b, "", load);
    CHECK(loads == 4);
    AssetCache none(0);
    const auto image = none.image(a, "", load);
    CHECK(image && none.stats().bytes == 0);
    CHECK(none.baked({image, TextureUse::Color}) != nullptr);
}

}  // namespace

int main() {
    shares_what_was_read();
    keeps_to_its_limit();
    for (const char* name : {"a", "b", "c"}) std::filesystem::remove(file(name, ""));
    return test::finish();
}
