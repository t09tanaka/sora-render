#include "core/temporal_qa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace sora::scene {

namespace {

// As in scripts/temporal_qa.py, which explains them.
constexpr int kWidth = 320, kTilesX = 16, kTilesY = 9;
constexpr double kFrameRatio = 4.0, kFrameFloor = 3.0, kTileRatio = 3.0, kTileFloor = 8.0, kBridge = 0.5;
constexpr std::size_t kMaxFlashes = 50;

using Bytes = std::vector<std::uint8_t>;

// Area average of the RGB of RGBA bytes.
Bytes shrink(std::span<const std::uint8_t> rgba, int width, int height, int small_width, int small_height) {
    Bytes out(std::size_t(small_width) * small_height * 3);
    std::vector<int> xs(small_width + 1);
    for (int x = 0; x <= small_width; ++x) xs[x] = static_cast<int>(std::int64_t{x} * width / small_width);
    std::size_t i = 0;
    for (int y = 0; y < small_height; ++y) {
        const int top = static_cast<int>(std::int64_t{y} * height / small_height);
        const int bottom = static_cast<int>(std::int64_t{y + 1} * height / small_height);
        for (int x = 0; x < small_width; ++x) {
            std::uint64_t sum[3] = {};
            for (int row = top; row < bottom; ++row)
                for (int column = xs[x]; column < xs[x + 1]; ++column) {
                    const std::size_t at = (std::size_t(row) * width + column) * 4;
                    for (int c = 0; c < 3; ++c) sum[c] += rgba[at + c];
                }
            const std::uint64_t count = std::uint64_t(xs[x + 1] - xs[x]) * (bottom - top);
            for (int c = 0; c < 3; ++c) out[i++] = static_cast<std::uint8_t>((sum[c] + count / 2) / count);
        }
    }
    return out;
}

std::vector<int> edges(int length, int parts) {
    parts = std::min(parts, length);
    std::vector<int> at(parts + 1);
    for (int i = 0; i <= parts; ++i) at[i] = i * length / parts;
    return at;
}

Bytes difference(const Bytes& a, const Bytes& b) {
    Bytes out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = static_cast<std::uint8_t>(std::abs(int{a[i]} - int{b[i]}));
    return out;
}

std::vector<double> tile_means(const Bytes& diff, int width, int height) {
    const std::vector<int> xs = edges(width, kTilesX), ys = edges(height, kTilesY);
    std::vector<double> means;
    for (std::size_t row = 0; row + 1 < ys.size(); ++row)
        for (std::size_t column = 0; column + 1 < xs.size(); ++column) {
            std::uint64_t total = 0;
            for (int y = ys[row]; y < ys[row + 1]; ++y)
                for (std::size_t i = (std::size_t(y) * width + xs[column]) * 3;
                     i < (std::size_t(y) * width + xs[column + 1]) * 3; ++i)
                    total += diff[i];
            const int count = (ys[row + 1] - ys[row]) * (xs[column + 1] - xs[column]) * 3;
            means.push_back(static_cast<double>(total) / count);
        }
    return means;
}

double mean(const Bytes& diff) {
    return static_cast<double>(std::accumulate(diff.begin(), diff.end(), std::uint64_t{0})) / diff.size();
}

// Where in a rectangle a frame differs most from both neighbours.
std::pair<int, int> peak_of(const Bytes& before, const Bytes& after, int width, int left, int right, int top, int bottom) {
    std::tuple<int, int, int> best{-1, 0, 0};
    for (int y = top; y < bottom; ++y)
        for (int x = left; x < right; ++x)
            for (std::size_t i = (std::size_t(y) * width + x) * 3, end = i + 3; i < end; ++i)
                best = std::max(best, std::tuple{int{std::min(before[i], after[i])}, x, y});
    return {std::get<1>(best), std::get<2>(best)};
}

const char* abnormal_kind(const Bytes& frame) {
    const auto [lowest, highest] = std::minmax_element(frame.begin(), frame.end());
    if (*highest < 8) return "black";
    if (*lowest > 247) return "white";
    for (std::size_t channel = 0; channel < 3; ++channel) {
        int low = 255, high = 0;
        for (std::size_t i = channel; i < frame.size(); i += 3)
            low = std::min<int>(low, frame[i]), high = std::max<int>(high, frame[i]);
        if (high - low > 1) return nullptr;
    }
    return "constant";
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n == 0) return 0.0;
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

}  // namespace

void TemporalQa::add(std::uint32_t number, std::uint32_t width, std::uint32_t height,
                     std::span<const std::uint8_t> rgba8, std::span<const Vec3> linear, bool invalid) {
    if (width == 0 || height == 0 || rgba8.size() != std::size_t{width} * height * 4)
        throw std::invalid_argument("temporal QA: a frame without its image");
    if (numbers_.empty()) {
        width_ = width, height_ = height;
        small_width_ = static_cast<int>(std::min<std::uint32_t>(width, kWidth));
        small_height_ = width <= kWidth ? static_cast<int>(height)
                                        : std::max(1, static_cast<int>(std::nearbyint(double(height) * kWidth / width)));
    } else if (width != width_ || height != height_) {
        throw std::invalid_argument("temporal QA: frames differ in size");
    }
    const std::size_t index = numbers_.size();
    numbers_.push_back(number);
    const bool broken = invalid || std::any_of(linear.begin(), linear.end(), [](const Vec3& v) {
                            return !(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z));
                        });
    if (broken) non_finite_.push_back(number);

    Bytes frame = shrink(rgba8, static_cast<int>(width), static_cast<int>(height), small_width_, small_height_);
    if (const char* kind = abnormal_kind(frame)) {
        if (!abnormal_.empty() && abnormal_.back().kind == std::string_view(kind) && abnormal_.back().last + 1 == index)
            abnormal_.back().end = number, abnormal_.back().last = index;
        else
            abnormal_.push_back({kind, number, number, index});
    }
    if (!previous_.empty()) {
        Bytes diff = difference(previous_, frame);
        const std::vector<double> tiles = tile_means(diff, small_width_, small_height_);
        steps_.push_back(*std::max_element(tiles.begin(), tiles.end()));
        means_.push_back(mean(diff));
        if (*std::max_element(diff.begin(), diff.end()) > 0) {
            const std::size_t length = index - run_start_;
            if (length >= freeze_frames_)
                frozen_.push_back({numbers_[run_start_], numbers_[index - 1], static_cast<std::uint32_t>(length)});
            run_start_ = index;
        }
        const std::size_t n = steps_.size();
        if (!before_.empty() && std::min(steps_[n - 2], steps_[n - 1]) > kFrameFloor) {
            // The frame before this one, against both of its neighbours while those agree.
            const Bytes bridge = difference(before_, frame);
            const int w = small_width_, h = small_height_;
            Candidate candidate{index - 1, {}, {}};
            const double a = mean(last_diff_), b = mean(diff), c = mean(bridge);
            if (std::min(a, b) > kFrameFloor && c < kBridge * std::min(a, b)) {
                const auto [x, y] = peak_of(last_diff_, diff, w, 0, w, 0, h);
                candidate.frame = {true, std::min(a, b), x, y};
            }
            const std::vector<double> first = tile_means(last_diff_, w, h), across = tile_means(bridge, w, h);
            double best = 0.0;
            std::size_t tile = 0;
            for (std::size_t i = 0; i < first.size(); ++i) {
                const double level = std::min(first[i], tiles[i]);
                if (level > kTileFloor && across[i] < kBridge * level && level > best) best = level, tile = i;
            }
            if (best > 0.0) {
                const std::vector<int> xs = edges(w, kTilesX), ys = edges(h, kTilesY);
                const std::size_t row = tile / (xs.size() - 1), column = tile % (xs.size() - 1);
                const auto [x, y] =
                    peak_of(last_diff_, diff, w, xs[column], xs[column + 1], ys[row], ys[row + 1]);
                candidate.tile = {true, best, x, y};
            }
            if (candidate.frame.present || candidate.tile.present) candidates_.push_back(candidate);
        }
        last_diff_ = std::move(diff);
    }
    before_ = std::move(previous_);
    previous_ = std::move(frame);
}

std::vector<TemporalQa::Flash> TemporalQa::flicker() const {
    // Of the moving steps, leaving out those into and out of flashes, which would raise their own baseline.
    const auto baseline = [this](const std::vector<double>& values, bool tile) {
        std::set<std::size_t> spiking;
        for (const Candidate& c : candidates_)
            if ((tile ? c.tile : c.frame).present) spiking.insert(c.index - 1), spiking.insert(c.index);
        // A moving object looks like this in a tile, but never over the whole frame.
        if (tile && 2 * spiking.size() > values.size()) spiking.clear();
        std::vector<double> moving;
        for (std::size_t step = 0; step < values.size(); ++step)
            if (values[step] > 0.0 && !spiking.count(step)) moving.push_back(values[step]);
        return median(std::move(moving));
    };
    const double of_frame = baseline(means_, false), of_tile = baseline(steps_, true);
    std::vector<Flash> flashes;
    for (const Candidate& c : candidates_) {
        std::tuple<double, int, int> worst{-1.0, 0, 0};
        const auto judge = [&worst](const Found& found, double base, double ratio) {
            if (found.present && found.level > ratio * base)
                worst = std::max(worst, std::tuple{found.level / std::max(base, 1.0), found.x, found.y});
        };
        judge(c.frame, of_frame, kFrameRatio);
        judge(c.tile, of_tile, kTileRatio);
        const auto [ratio, x, y] = worst;
        if (ratio < 0.0) continue;
        char rounded[64];
        std::snprintf(rounded, sizeof rounded, "%.1f", ratio);
        flashes.push_back({numbers_[c.index], std::strtod(rounded, nullptr),
                           static_cast<int>((x + 0.5) * width_ / small_width_),
                           static_cast<int>((y + 0.5) * height_ / small_height_)});
    }
    return flashes;
}

std::vector<TemporalQa::Run> TemporalQa::frozen() const {
    std::vector<Run> runs = frozen_;
    if (const std::size_t length = numbers_.size() - run_start_; !numbers_.empty() && length >= freeze_frames_)
        runs.push_back({numbers_[run_start_], numbers_.back(), static_cast<std::uint32_t>(length)});
    return runs;
}

bool TemporalQa::ok() const {
    return flicker().empty() && frozen().empty() && abnormal_.empty() && non_finite_.empty();
}

std::string TemporalQa::json() const {
    const auto number = [](auto value) { return std::to_string(value); };
    std::string out = std::string("{\"ok\": ") + (ok() ? "true" : "false") + ", \"frames\": " + number(numbers_.size());
    const auto list = [&out](const char* name, const std::vector<std::string>& items) {
        if (items.empty()) return;
        out += std::string(", \"") + name + "\": [";
        for (std::size_t i = 0; i < items.size(); ++i) out += (i > 0 ? ", " : "") + items[i];
        out += "]";
    };
    std::vector<std::string> items;
    const std::vector<Flash> flashes = flicker();
    for (std::size_t i = 0; i < std::min(flashes.size(), kMaxFlashes); ++i) {
        const Flash& f = flashes[i];
        char ratio[64];
        std::snprintf(ratio, sizeof ratio, "%.1f", f.ratio);
        items.push_back("{\"frame\": " + number(f.frame) + ", \"ratio\": " + ratio + ", \"x\": " + number(f.x) +
                        ", \"y\": " + number(f.y) + "}");
    }
    list("flicker", items);
    if (flashes.size() > kMaxFlashes) out += ", \"flicker_total\": " + number(flashes.size());
    items.clear();
    for (const Run& r : frozen())
        items.push_back("{\"start\": " + number(r.start) + ", \"end\": " + number(r.end) +
                        ", \"length\": " + number(r.length) + "}");
    list("frozen", items);
    items.clear();
    for (const Abnormal& a : abnormal_)
        items.push_back(std::string("{\"kind\": \"") + a.kind + "\", \"start\": " + number(a.start) +
                        ", \"end\": " + number(a.end) + "}");
    list("abnormal", items);
    items.clear();
    for (std::uint32_t frame : non_finite_) items.push_back(number(frame));
    list("non_finite", items);
    return out + "}";
}

}  // namespace sora::scene
