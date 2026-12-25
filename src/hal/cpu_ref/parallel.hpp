#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace sora::hal {

// Runs body(i) for i in [0, count) on all cores. The body must not throw.
template <class Body>
void parallel_for(std::uint32_t count, const Body& body) {
    constexpr std::uint32_t kChunk = 1024;
    const std::uint32_t chunks = (count + kChunk - 1) / kChunk;
    const std::uint32_t workers = std::min(chunks, std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<std::uint32_t> next{0};
    auto run = [&] {
        for (std::uint32_t c = next++; c < chunks; c = next++) {
            const std::uint32_t end = std::min(count, (c + 1) * kChunk);
            for (std::uint32_t i = c * kChunk; i < end; ++i) body(i);
        }
    };
    if (workers <= 1) return run();
    std::vector<std::jthread> pool;
    for (std::uint32_t w = 1; w < workers; ++w) pool.emplace_back(run);
    run();
}

}  // namespace sora::hal
