// Adaptive sampling of the path tracer: which samples it takes, that both backends take the same ones, and above all that it
// does not move the mean of the image. The last is only worth something next to a rule that does, so there is one here.
#include "test_util.hpp"

#include <cstring>
#include <memory>
#include <random>

using namespace sora;
using namespace sora::scene;

namespace {

constexpr int kSize = 64;

std::unique_ptr<hal::RenderBackend> metal, cpu;

hal::RenderConfig settings(std::uint32_t spp, float threshold) {
    hal::RenderConfig c;
    c.width = c.height = kSize;
    c.spp = spp;
    c.max_bounces = 4;
    c.adaptive = true;
    c.adaptive_threshold = threshold;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0 &&
          out.stats.light_mismatch_count == 0);
    return out;
}

double mean_spp(const hal::RenderOutput& out) { return static_cast<double>(out.stats.samples) / static_cast<double>(out.linear.size()); }

// Largest difference between two images, for each pixel in relation to its brightness.
double worst_difference(const hal::PixelArray<Vec3>& a, const hal::PixelArray<Vec3>& b) {
    CHECK(a.size() == b.size() && a.size() > 0);
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, static_cast<double>(max_magnitude(a[i] - b[i]) / (1e-3f + max_magnitude(b[i]))));
    return worst;
}

// Wherever noise comes from: a small bright lamp whose reflection has an edge on a glossy plate, a checkered floor, a dark
// flat wall that only sees it by way of others, and a thing that moves.
Snapshot stage(SceneSession& session, bool textured = true) {
    SceneDelta delta;
    const auto add = [&](Mesh m, const MaterialDesc& material, const MotionTransform& at) {
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, std::move(m));
        const auto handle = session.reserve_material();
        delta.set_material(handle, material);
        delta.set_instance(session.reserve_instance(), {mesh, handle, at, true});
    };
    const auto matte = [](Vec3 color) { return make_material(color, 1.0f, 0.0f, 0.0f); };
    MaterialDesc floor = matte({0.8f, 0.7f, 0.6f});
    if (textured) {
        TextureDesc checks{8, 8, {}, {}};
        for (int i = 0; i < 64; ++i) {
            const float v = (i / 8 + i) % 2 ? 1.0f : 0.1f;
            checks.linear.insert(checks.linear.end(), {v, v, v, 1.0f});
        }
        const auto texture = session.reserve_texture();
        delta.set_texture(texture, std::move(checks));
        floor.base_color_tex = texture.index;
    }
    add(make_quad(), floor, still(scaling({6, 1, 6})));
    add(make_quad(), matte(vec3(0.02f)), still(translation({0, 2, -2}) * rotation_x(0.5f * kPi) * scaling({6, 1, 4})));
    add(make_quad(), make_emitter({400, 350, 300}), still(translation({0.6f, 2.6f, -0.4f}) * rotation_x(kPi) * scaling({0.12f, 1, 0.12f})));
    add(make_box(), make_material(vec3(0.9f), 0.12f, 1.0f, 0.0f),
        still(translation({-0.9f, 0.5f, -0.6f}) * rotation_x(0.35f) * scaling({1.0f, 0.9f, 0.08f})));
    const Affine open = translation({0.9f, 0.4f, 0.2f}) * scaling({0.4f, 0.8f, 0.4f});
    add(make_box(), matte({0.2f, 0.5f, 0.8f}), {open, translation({0.2f, 0, 0}) * open});
    delta.set_camera({{0.2f, 1.6f, 4.0f}, {0, 0.9f, 0}, {0, 1, 0}, 42.0f});
    return session.commit(std::move(delta));
}

void test_plan() {
    std::mt19937 random(7);
    for (const auto [width, height, least, most, capacity] :
         {std::array<std::uint32_t, 5>{37, 23, 4, 16, 1000}, {1, 1, 4, 16, 8}, {64, 3, 1, 7, 64 * 3 * 7}, {29, 7, 4, 100, 3}, {16, 16, 6, 300, 700}}) {
        hal::RenderConfig c = settings(most, 0.1f);
        c.width = width;
        c.height = height;
        c.adaptive_min_spp = least;
        const std::uint32_t n = width * height;
        std::vector<float> pilot(n);
        const float scale = static_cast<float>(most) * 8.0f * 0.01f, samples = static_cast<float>(least);
        // Smooth, so that neighbours agree and all numbers of samples occur.
        for (std::uint32_t i = 0; i < n; ++i) {
            const float across = static_cast<float>(i % width) / static_cast<float>(width);
            const float variance = scale * across * across * across * (static_cast<float>(random() % 1000) / 1000.0f);
            pilot[i] = (random() % 2 ? 1.0f : -1.0f) * std::sqrt(variance * samples);
        }
        std::vector<std::uint32_t> counts(n), pixels(n);
        const auto plan = [&] { return hal::plan_extra_samples(c, pilot, counts, pixels, capacity); };
        const auto waves = plan();

        // Every sample from the pilot to the last one of its pixel is taken exactly once.
        std::vector<std::uint32_t> taken(std::size_t{n} * most, 0);
        std::uint64_t wanted = 0;
        for (const WaveParams& w : waves) {
            CHECK(w.first_sample >= least && w.first_sample + w.sample_count <= most);
            CHECK(w.pixel_count > 0 && w.sample_count > 0 && w.pixel_count * w.sample_count <= capacity);
            for (std::uint32_t path = 0; path < w.pixel_count * w.sample_count; ++path)
                ++taken[std::size_t{pixels[wave_pixel(w, path)]} * most + wave_sample(w, path)];
        }
        std::uint32_t lowest = most, highest = least;
        bool right = true;
        for (std::uint32_t i = 0; i < n; ++i) {
            CHECK(counts[i] >= least && counts[i] <= most);
            lowest = std::min(lowest, counts[i]);
            highest = std::max(highest, counts[i]);
            wanted += counts[i] - least;
            for (std::uint32_t s = 0; s < most; ++s) right &= taken[std::size_t{i} * most + s] == (s >= least && s < counts[i]);
        }
        CHECK(right);
        CHECK(hal::path_count(waves) == wanted);
        if (n > 1) CHECK(lowest == least && highest > least);

        // What a pixel has seen decides about its neighbours, but never about itself.
        const auto before = counts;
        for (std::uint32_t k = 0; k < 8; ++k) {
            const std::uint32_t p = random() % n;
            const float kept = pilot[p];
            pilot[p] = 1e4f;
            plan();
            CHECK(counts[p] == before[p]);
            const std::uint32_t beside = p % width > 0 ? p - 1 : p + 1;
            if (width > 1) CHECK(counts[beside] == most);
            pilot[p] = kept;
        }
    }
}

// The extremes are uniform images, which finds samples that are missing, taken twice or divided by the wrong number, and
// textures that are blurred by other samples than those of --spp.
void test_extremes() {
    SceneSession session;
    const Snapshot snapshot = stage(session);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        backend->upload_snapshot(snapshot);
        for (const std::uint32_t wave : {kMaxWaveRays, 1000u}) {
            hal::RenderConfig c = settings(16, 0.0f);
            c.aov = true;
            c.verify = true;
            c.max_wave_rays = wave;
            hal::RenderConfig uniform = c;
            uniform.adaptive = false;
            const auto all = render(*backend, c), all_uniform = render(*backend, uniform);
            CHECK(all.stats.samples == all_uniform.stats.samples && all.stats.path_rays == all_uniform.stats.path_rays);
            CHECK(worst_difference(all.linear, all_uniform.linear) < 1e-4);
            CHECK(worst_difference(all.albedo, all_uniform.albedo) < 1e-4);
            CHECK(worst_difference(all.normal, all_uniform.normal) < 1e-4);
            c.adaptive_threshold = 10.0f;
            uniform.spp = c.adaptive_min_spp;
            uniform.texture_filter_spp = c.spp;
            const auto few = render(*backend, c), few_uniform = render(*backend, uniform);
            CHECK(mean_spp(few) == c.adaptive_min_spp && few.stats.path_rays == few_uniform.stats.path_rays);
            CHECK(worst_difference(few.linear, few_uniform.linear) < 1e-4);
            CHECK(worst_difference(few.albedo, few_uniform.albedo) < 1e-4);
        }
        // A frame in parts, each with a share of the pilot.
        for (const float threshold : {0.0f, 10.0f}) {
            hal::RenderConfig c = settings(16, threshold), uniform = c;
            uniform.adaptive = false;
            if (threshold > 0.0f) uniform.spp = c.adaptive_min_spp;
            uniform.texture_filter_spp = c.spp;
            hal::RenderOutput parts, uniform_parts;
            const auto same = [](float, float) { return SceneDelta(); };
            hal::render_in_steps(*backend, session, c, 2u, same, parts);
            hal::render_in_steps(*backend, session, uniform, 2u, same, uniform_parts);
            CHECK(parts.stats.samples == uniform_parts.stats.samples);
            CHECK(worst_difference(parts.linear, uniform_parts.linear) < 1e-4);
        }
        // Nothing to share out: as if it were off, bit for bit.
        hal::RenderConfig c = settings(4, 0.02f);
        const auto on = render(*backend, c);
        c.adaptive = false;
        const auto off = render(*backend, c);
        CHECK(std::memcmp(on.linear.data(), off.linear.data(), on.linear.size() * sizeof(Vec3)) == 0);
    }
}

void test_backends_agree() {
    SceneSession session;
    const Snapshot snapshot = stage(session);
    hal::RenderConfig c = settings(32, 0.01f);
    c.aov = true;
    hal::RenderOutput out[2];
    int k = 0;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        backend->upload_snapshot(snapshot);
        out[k++] = render(*backend, c);
        // In waves of a few paths each, which take their pixels from all over the list, and with a stage per encoder.
        hal::RenderConfig pieces = c;
        pieces.max_wave_rays = 700;
        pieces.profile = true;
        const auto cut = render(*backend, pieces);
        CHECK(cut.stats.waves > 50 && cut.stats.samples == out[k - 1].stats.samples && cut.stats.path_rays == out[k - 1].stats.path_rays);
        CHECK(worst_difference(cut.linear, out[k - 1].linear) < 1e-4);
        CHECK(worst_difference(cut.albedo, out[k - 1].albedo) < 1e-4);
    }
    std::printf("metal vs layer A: %.3f and %.3f samples per pixel\n", mean_spp(out[0]), mean_spp(out[1]));
    CHECK(mean_spp(out[0]) > 8 && mean_spp(out[0]) < 28);  // or this says nothing
    CHECK(std::abs(mean_spp(out[0]) / mean_spp(out[1]) - 1) < 2e-3);
    for (const auto image : {&hal::RenderOutput::linear, &hal::RenderOutput::albedo, &hal::RenderOutput::normal}) {
        double difference = 0, total = 0;
        for (std::size_t i = 0; i < out[0].linear.size(); ++i) {
            const Vec3 d = (out[0].*image)[i] - (out[1].*image)[i];
            difference += std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
            total += max_magnitude((out[1].*image)[i]);
        }
        std::printf("  relative L1 difference %.2e\n", difference / total);
        CHECK(difference / total < 3e-3);
    }
}

// Mean brightness over the pixels of a mask.
double mean_over(const test::Image& image, const std::vector<int>& classes, int wanted) {
    double sum = 0;
    int count = 0;
    for (std::size_t i = 0; i < classes.size(); ++i) {
        if (classes[i] != wanted) continue;
        sum += luminance({static_cast<float>(image[3 * i]), static_cast<float>(image[3 * i + 1]), static_cast<float>(image[3 * i + 2])});
        ++count;
    }
    return sum / std::max(count, 1);
}

void test_unbiased() {
    constexpr int kReplicates = 400;
    constexpr float kThreshold = 0.02f;
    SceneSession session;
    metal->upload_snapshot(stage(session, false));
    hal::RenderConfig c = settings(16, kThreshold);
    double spent = 0;
    const auto adaptive = test::replicate(kReplicates, [&](int i) {
        c.seed = 1000 + static_cast<std::uint32_t>(i);
        const auto out = render(*metal, c);
        spent += mean_spp(out) / kReplicates;
        return test::to_image(out);
    });
    std::printf("adaptive: %.2f samples per pixel\n", spent);
    CHECK(spent > 5 && spent < 14);

    hal::RenderConfig uniform = c;
    uniform.adaptive = false;
    uniform.spp = 64;
    const auto reference = test::replicate_backend(*metal, uniform, kReplicates, 50000);

    // The rule that adaptive.h forbids: the variance of its own first samples decides whether a pixel gets more. Images of
    // 1, 2, 3 and 4 samples per pixel hold the first samples of the one with 16.
    double naive_spent = 0;
    const auto naive = test::replicate(kReplicates, [&](int i) {
        uniform.seed = 1000 + static_cast<std::uint32_t>(i);
        const auto at = [&](std::uint32_t spp) {
            uniform.spp = spp;
            return render(*metal, uniform);
        };
        const hal::RenderOutput first[] = {at(1), at(2), at(3), at(4)}, more[] = {at(8), at(12), at(16)};
        std::vector<double> image;
        for (std::size_t p = 0; p < first[0].linear.size(); ++p) {
            float shown = 0.0f, shown2 = 0.0f;
            Vec3 before = vec3(0.0f);
            for (int s = 0; s < 4; ++s) {
                const Vec3 sum = first[s].linear[p] * static_cast<float>(s + 1), x = sum - before;
                const float y = shown_sample({f_max(x.x, 0), f_max(x.y, 0), f_max(x.z, 0)}, 1.0f);
                shown += y;
                shown2 += y * y;
                before = sum;
            }
            const std::uint32_t n = adaptive_samples(f_max(shown2 - shown * shown / 4, 0.0f) / 3, kThreshold, 4, 16);
            naive_spent += n / (static_cast<double>(first[0].linear.size()) * kReplicates);
            const Vec3 v = n == 4 ? first[3].linear[p] : more[n / 4 - 2].linear[p];
            image.insert(image.end(), {v.x, v.y, v.z});
        }
        return image;
    });
    std::printf("the forbidden rule: %.2f samples per pixel\n", naive_spent);

    test::compare("adaptive vs uniform", kSize, kSize, adaptive, reference);

    // The same for the dark, the middle and the bright third of the image, and for its few brightest pixels. Another image
    // tells which those are: in the reference, pixels are among the bright ones also because their noise happens to be.
    uniform.spp = 8192;
    uniform.seed = 90000;
    const test::Image truth = test::to_image(render(*metal, uniform));
    std::vector<double> luma;
    for (std::size_t i = 0; i < truth.size(); i += 3)
        luma.push_back(0.2126 * truth[i] + 0.7152 * truth[i + 1] + 0.0722 * truth[i + 2]);
    std::vector<double> sorted = luma;
    std::sort(sorted.begin(), sorted.end());
    std::vector<int> classes;
    for (const double v : luma)
        classes.push_back(v >= sorted[sorted.size() * 98 / 100] ? 3 : v >= sorted[sorted.size() * 2 / 3] ? 2 : v >= sorted[sorted.size() / 3]);
    double worst_naive = 0;
    for (const int k : {0, 1, 2, 3}) {
        const auto statistic = [&](const test::Image& image) { return mean_over(image, classes, k); };
        const auto truth_there = test::estimate(reference, statistic), there = test::estimate(adaptive, statistic),
                   naive_there = test::estimate(naive, statistic);
        const double z = test::z_score(there, truth_there), z_naive = test::z_score(naive_there, truth_there);
        static const char* kNames[] = {"dark", "middle", "bright", "brightest"};
        std::printf("  %-9s %.6f  adaptive %+.3f%% z %+.2f   forbidden rule %+.3f%% z %+.2f\n", kNames[k], truth_there.mean,
                    100 * (there.mean / truth_there.mean - 1), z, 100 * (naive_there.mean / truth_there.mean - 1), z_naive);
        CHECK(std::abs(z) <= 3.5);
        worst_naive = std::max(worst_naive, std::abs(z_naive));
    }
    CHECK(worst_naive > 5.0);  // so this test would see a bias
}

void test_limits() {
    const auto refused = [](auto&& change) {
        hal::RenderConfig c = settings(16, 0.02f);
        change(c);
        return test::throws([&] { hal::validate(c); });
    };
    CHECK(!refused([](hal::RenderConfig&) {}));
    CHECK(refused([](hal::RenderConfig& c) { c.sampler = kSamplerBlueNoise; }));
    CHECK(refused([](hal::RenderConfig& c) { c.mode = hal::RenderMode::kFast; }));
    CHECK(refused([](hal::RenderConfig& c) { c.adaptive_min_spp = 0; }));
    CHECK(refused([](hal::RenderConfig& c) { c.adaptive_threshold = -0.1f; }));
    CHECK(refused([](hal::RenderConfig& c) { c.adaptive_threshold = NAN; }));
    CHECK(!refused([](hal::RenderConfig& c) { c.sampler = kSamplerPcg; }));

    SceneSession session;
    const Snapshot snapshot = stage(session);
    hal::RenderConfig c = settings(16, 0.02f);
    c.width = 1080;
    c.height = 1920;
    const auto on = metal->estimate_memory(c, *snapshot.state, {});
    c.adaptive = false;
    const auto off = metal->estimate_memory(c, *snapshot.state, {});
    const std::uint64_t pixels = std::uint64_t{c.width} * c.height, extra = on->total() - off->total();
    CHECK(extra >= 12 * pixels && extra <= 12 * pixels + 65536);

    // What it says is what it takes.
    metal->upload_snapshot(snapshot);
    const std::uint64_t before = render(*metal, c).stats.peak_gpu_bytes;
    c.adaptive = true;
    const std::uint64_t after = render(*metal, c).stats.peak_gpu_bytes;
    std::printf("memory: %.1f MiB more estimated, %.1f measured\n", static_cast<double>(extra) / 1048576.0,
                static_cast<double>(after - before) / 1048576.0);
    CHECK(after >= before + extra && after <= before + extra + (32u << 20));  // some is the driver's
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    test_plan();
    test_limits();
    test_extremes();
    test_backends_agree();
    test_unbiased();
    return test::finish();
}
