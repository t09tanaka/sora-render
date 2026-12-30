"""Tests of the benchmark harness: metrics, gates, locking and the sora-cli outputs it relies on.

    python3 -m unittest discover -s tests -p "test_*.py"

Tests that need sora-cli use $SORA_CLI, else build/sora-cli, and are skipped when neither exists.
Everything else runs on synthetic images and a stand-in CLI. Nothing here touches bench/.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_pt_gate as pt_gate  # noqa: E402
import bench_vs_blender as bench  # noqa: E402
import sora_image  # noqa: E402

CLI = Path(os.environ.get("SORA_CLI") or ROOT / "build" / "sora-cli").resolve()
QUIET = {"active_renderers": 0, "other_cpu_percent": 20.0, "load_1m": 1.0, "cores": 8}
BUSY = {**QUIET, "load_1m": 200.0}
STEADY_MS = [900.0] + [100.0] * 7  # the first frame is the warm-up


def noisy(image, sigma, seed):
    return np.clip(image + np.random.default_rng(seed).normal(0, sigma, image.shape), 0, None).astype(np.float32)


class Metrics(unittest.TestCase):
    def setUp(self):
        ramp = np.linspace(0.02, 1.0, 64, dtype=np.float32)
        self.image = np.repeat(np.outer(ramp, ramp)[:, :, None], 3, axis=2).astype(np.float32)

    def test_identical_images(self):
        m = bench.score([self.image] * 2, [self.image] * 2, 0.0)
        self.assertEqual(m["psnr_db"], sora_image.PSNR_CAP_DB)
        self.assertAlmostEqual(m["ssim"], 1.0, places=6)
        self.assertEqual(m["rel_mse"], 0.0)
        self.assertEqual(m["temporal_flicker"], 0.0)

    def test_noise_lowers_quality(self):
        little = bench.score([noisy(self.image, 0.01, 1), noisy(self.image, 0.01, 2)], [self.image] * 2, 0.0)
        much = bench.score([noisy(self.image, 0.1, 1), noisy(self.image, 0.1, 2)], [self.image] * 2, 0.0)
        for key in ("psnr_db", "ssim"):
            self.assertGreater(little[key], much[key])
        for key in ("rel_mse", "temporal_flicker"):
            self.assertLess(little[key], much[key])

    def test_flicker_ignores_static_error_and_scene_motion(self):
        moving = [self.image, np.roll(self.image, 3, axis=1)]
        self.assertEqual(sora_image.temporal_changes(moving, moving), ([0.0], [0.0]))
        offset = [frame * 0.9 for frame in [self.image] * 2]
        self.assertEqual(sora_image.temporal_changes(offset, [self.image] * 2), ([0.0], [0.0]))

    def test_static_colour_error_is_not_flicker_but_boiling_colour_is(self):
        tint = np.array([-0.05 * 0.0722 / 0.2126, 0, 0.05], np.float32)  # zero luma
        reference = [np.full((16, 16, 3), 0.5, np.float32)] * 3
        luma, rgb = sora_image.temporal_changes([r + tint for r in reference], reference)
        self.assertLess(max(luma + rgb), 1e-9)
        luma, rgb = sora_image.temporal_changes([r + s * tint for r, s in zip(reference, (1, -1, 1))], reference)
        self.assertLess(max(luma), 1e-6)
        self.assertGreater(min(rgb), 0.09)

    def test_tiles_cover_partial_edges(self):
        values = np.zeros((130, 70))
        values[128:, 64:] = 1.0
        means = sora_image.tile_means(values)
        self.assertEqual(means.shape, (3, 2))
        self.assertEqual(means[2, 1], 1.0)
        self.assertEqual(means.sum(), 1.0)

    def test_psnr_averages_error_not_decibels(self):
        broken = np.clip(self.image + 0.5, 0, None)
        m = bench.score([self.image] * 7 + [broken], [self.image] * 8, 0.0)
        self.assertLess(m["worst_frame_psnr_db"], 20.0)
        self.assertAlmostEqual(m["psnr_db"], m["worst_frame_psnr_db"] + 10 * np.log10(8), places=6)

    def test_tiny_images_are_rejected(self):
        small = np.zeros((10, 64, 3), np.float32)
        with self.assertRaisesRegex(ValueError, "11x11"):
            sora_image.ssim(small, small)

    def test_invalid_samples_are_counted(self):
        bad = self.image.copy()
        bad[0, 0, 0] = np.nan
        bad[0, 1, 0] = np.inf
        m = bench.score([bad, self.image], [self.image] * 2, 0.0)
        self.assertEqual((m["image_nan_count"], m["image_inf_count"]), (1, 1))

    def test_shift_detection(self):
        image = noisy(self.image, 0.2, 3)
        self.assertEqual(bench.shift_pixels(np.roll(image, (2, -5), axis=(0, 1)), image), [2, -5])


def box_blur(image, radius):
    kernel = 2 * radius + 1
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel), axis=(0, 1))
    return windows.mean(axis=(-1, -2)).astype(np.float32)


class Synthetic:
    """A small moving sequence with shadows, texture and emitters; 64 divides neither dimension."""
    width, height = 200, 136

    @classmethod
    def golden(cls):
        rng = np.random.default_rng(7)
        y, x = np.mgrid[0:cls.height, 0:cls.width + 8]
        world = 0.1 + 0.05 * np.sin(x / 9.0) * np.cos(y / 7.0) + 0.05 * ((x // 4 + y // 4) % 2)
        world *= rng.uniform(0.85, 1.15, world.shape)
        world[:, 150:185] *= 0.06  # shadow
        world[20:28, 20:60] = 26.0  # emitter
        world = world[:, :, None] * np.array([1.0, 0.9, 0.8])
        return [world[:, k:k + cls.width].astype(np.float32) for k in range(bench.FRAMES)]

    @staticmethod
    def rendered(golden, seed):
        """What an honest renderer returns: the golden times a little noise."""
        rng = np.random.default_rng(seed)
        return [(g * rng.normal(1.0, 0.03, g.shape)).clip(0).astype(np.float32) for g in golden]


CLEAN_COUNTERS = {"sample_nan_count": 0, "sample_inf_count": 0, "time_mismatch_count": 0}


class Gates(unittest.TestCase):
    """Every way of breaking an image that must never pass, on a perfect and on a noisy render."""

    @classmethod
    def setUpClass(cls):
        cls.golden = Synthetic.golden()
        cls.baseline = bench.score(Synthetic.rendered(cls.golden, 1), cls.golden, 0.0)
        cls.sources = {"golden": cls.golden, "noisy": Synthetic.rendered(cls.golden, 2)}

    def failed(self, frames, **counters):
        run = {**bench.score(frames, self.golden, 0.0), **CLEAN_COUNTERS, **counters}
        return {name for name, gate in bench.quality_gates(run, self.baseline).items() if not gate[0]}

    def assert_fails(self, damage, *gates):
        for name, frames in self.sources.items():
            with self.subTest(source=name):
                self.assertLessEqual(set(gates), self.failed(damage([f.copy() for f in frames])))

    @staticmethod
    def last(change):
        return lambda frames: frames[:-1] + [change(frames[-2], frames[-1])]

    @staticmethod
    def every(change):
        return lambda frames: [change(f) for f in frames]

    def test_honest_renders_pass(self):
        for name, frames in self.sources.items():
            with self.subTest(source=name):
                self.assertEqual(self.failed(frames), set())

    def test_faint_noise_is_not_lost_detail(self):
        # A denoised baseline is smooth, so its gradients are cleaner than those of any converged but
        # undenoised render. That difference is invisible and must not fail the render.
        def smooth(golden, seed):
            noise = np.random.default_rng(seed).normal(0.0, 0.3, golden.shape).astype(np.float32)
            return golden * (1.0 + box_blur(noise, 4))
        baseline = bench.score([smooth(g, k) for k, g in enumerate(self.golden)], self.golden, 0.0)
        rng = np.random.default_rng(3)
        converged = [(g * rng.normal(1.0, 0.02, g.shape)).astype(np.float32) for g in self.golden]
        run = {**bench.score(converged, self.golden, 0.0), **CLEAN_COUNTERS}
        gates = bench.quality_gates(run, baseline)
        self.assertEqual([k for k, gate in gates.items() if not gate[0]], [])
        self.assertGreater(bench.tile_excess_db(run["tile_gradient_mse"], baseline["tile_gradient_mse"], 1e-5), 2.0)

    def test_frozen_last_frame(self):
        self.assert_fails(self.last(lambda previous, _: previous), "worst_frame_psnr_db", "worst_transition_flicker")

    def test_ghost_in_last_frame(self):
        self.assert_fails(self.last(lambda previous, frame: 0.65 * frame + 0.35 * previous),
                          "worst_frame_psnr_db", "worst_transition_flicker", "worst_transition_rgb_flicker")

    def test_highlights_clamped(self):
        self.assert_fails(self.every(lambda f: np.minimum(f, 1.0)), "exposure_bias", "band_bias_excess")

    def test_firefly(self):
        def spike(frames):
            frames[3][60, 100] = 1e5
            return frames
        self.assert_fails(spike, "rel_mse", "worst_frame_rel_mse", "band_bias_excess")

    def test_negative_radiance(self):
        def negative(frames):
            frames[3][60, 100, 1] = -0.5
            return frames
        self.assert_fails(negative, "no_negative")

    def test_exposure_shift(self):
        for gain in (1.07, 1.03, 0.97):
            self.assert_fails(self.every(lambda f: f * np.float32(gain)), "exposure_bias")

    def test_lifted_shadows(self):
        self.assert_fails(self.every(lambda f: np.maximum(f, 0.019)), "band_bias_excess")

    def test_local_blur(self):
        area = np.s_[20:116, 52:148]

        def blur(frame):
            frame[area] = box_blur(frame, 4)[area]
            return frame
        self.assert_fails(self.every(blur), "tile_excess_db", "tile_detail_excess_db")

    def test_black_patch(self):
        def patch(frames):
            frames[4][52:84, 84:116] = 0.0
            return frames
        self.assert_fails(patch, "worst_tile_psnr_db", "tile_excess_db")

    def test_damage_in_partial_edge_tiles(self):
        def corner(frames):
            frames[2][128:, 192:] = 0.5
            return frames
        self.assert_fails(corner, "worst_tile_psnr_db", "tile_excess_db")

    def test_isoluminant_colour_boiling(self):
        def boil(frames):
            for k, frame in enumerate(frames):
                blue = (-1) ** k * 0.5 * frame[:, :, 2]
                frame[:, :, 2] += blue
                frame[:, :, 0] -= blue * 0.0722 / 0.2126
            return frames
        self.assert_fails(boil, "rgb_flicker", "worst_transition_rgb_flicker")

    def test_invalid_pixels_and_samples(self):
        broken = [f.copy() for f in self.golden]
        broken[0][0, 0, 0], broken[1][0, 0, 0] = np.nan, np.inf
        self.assertLessEqual({"no_nan", "no_inf"}, self.failed(broken))
        self.assertEqual(self.failed(self.golden, sample_nan_count=1), {"no_nan"})
        self.assertEqual(self.failed(self.golden, sample_inf_count=1), {"no_inf"})
        self.assertEqual(self.failed(self.golden, time_mismatch_count=1), {"no_time_mismatch"})

    def test_each_gate_can_fail_alone(self):
        base = self.baseline
        good = {**base, **CLEAN_COUNTERS}

        def scaled(key, factor):
            return {key: (np.array(base[key]) * factor).tolist()}
        changes = {
            "psnr_db": {"psnr_db": base["psnr_db"] - 0.51},
            "worst_frame_psnr_db": {"worst_frame_psnr_db": base["worst_frame_psnr_db"] - 1.01},
            "ssim": {"ssim": max(0.92, base["ssim"] - 0.015) - 1e-4},
            **{key: scaled(key, factor) for key, factor in (
                ("temporal_flicker", 1.16), ("worst_transition_flicker", 1.26), ("rgb_flicker", 1.16),
                ("worst_transition_rgb_flicker", 1.26), ("rel_mse", 1.26), ("worst_frame_rel_mse", 1.51))},
            "exposure_bias": {"exposure_bias": 0.021},
            "worst_frame_exposure_bias": {"worst_frame_exposure_bias": 0.031},
            "band_bias_excess": {"band_bias_max": [base["band_bias_max"][0] + 0.021, *base["band_bias_max"][1:]]},
            "worst_tile_psnr_db": {"worst_tile_psnr_db": base["worst_tile_psnr_db"] - 1.01},
            "tile_excess_db": {"tile_mse":
                               np.maximum(np.array(base["tile_mse"]) * 2.01, 2.01 * bench.INVISIBLE_MSE).tolist()},
            "tile_detail_excess_db": {"tile_gradient_mse":
                                      np.maximum(np.array(base["tile_gradient_mse"]) * 1.6,
                                                 1.6 * bench.INVISIBLE_GRADIENT_MSE).tolist()},
            "no_negative": {"negative_count": 1},
            "no_nan": {"image_nan_count": 1},
            "no_inf": {"image_inf_count": 1},
            "no_time_mismatch": {"time_mismatch_count": 1},
        }
        self.assertEqual(set(changes), set(bench.quality_gates(good, base)))
        for name, change in changes.items():
            gates = bench.quality_gates({**good, **change}, base)
            self.assertEqual([k for k, gate in gates.items() if not gate[0]], [name])

    def test_ssim_has_an_absolute_floor(self):
        run = {**self.baseline, **CLEAN_COUNTERS, "ssim": 0.919}
        self.assertFalse(bench.quality_gates(run, {**self.baseline, "ssim": 0.5})["ssim"][0])


class Timing(unittest.TestCase):
    def problems(self, frame_ms=STEADY_MS, **change):
        return bench.timing_problems({"before": QUIET, "after": {**QUIET, **change}}, frame_ms)

    def test_quiet_and_steady_is_valid(self):
        self.assertEqual(self.problems(), [])

    def test_each_sign_of_contention(self):
        self.assertEqual(len(self.problems(active_renderers=1)), 1)
        self.assertEqual(len(self.problems(other_cpu_percent=300.0)), 1)
        self.assertEqual(len(self.problems(load_1m=13.0)), 1)
        self.assertEqual(len(self.problems([900.0] + [100.0] * 6 + [126.0])), 1)

    def test_only_active_renderers_count(self):
        listing = f"  1  4.9 /Applications/Blender.app/Contents/MacOS/Blender\n{os.getpid()} 99.0 python3\n"
        for cpu, expected in (("4.9", 0), ("85.0", 1)):
            result = types.SimpleNamespace(stdout=listing.replace("4.9", cpu))
            with mock.patch.object(bench.subprocess, "run", return_value=result):
                sample = bench.contention()
            self.assertEqual((sample["active_renderers"], sample["other_cpu_percent"]), (expected, float(cpu)))


class Alignment(unittest.TestCase):
    good = {"shift_dy_dx": [0, 0], "mean_rgb_ratio": [1.003, 1.002, 0.98], "psnr_db": 40.7}

    def test_limits(self):
        self.assertEqual(bench.alignment_problems(self.good), [])
        for change in ({"shift_dy_dx": [0, 1]}, {"mean_rgb_ratio": [1.0, 1.0, 1.031]}, {"psnr_db": 39.4},
                       {"psnr_db": float("nan")}):
            self.assertEqual(len(bench.alignment_problems({**self.good, **change})), 1, change)


# Stands in for sora-cli: copies prepared frames and reports prepared counters.
STUB = """#!{python}
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {scripts!r})
import sora_image
data = Path(__file__).parent
options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
with open(data / "calls.jsonl", "a") as calls:
    calls.write(json.dumps(options) + "\\n")
if "--export-scene-json" in options:
    shutil.copy(data / "scene.json", options["--export-scene-json"])
    sys.exit(0)
config = json.loads((data / "config.json").read_text())
frames = np.load(data / "frames.npy")
if options.get("--seed") == "{golden_seed}" and (data / "golden.npy").is_file():
    frames = np.load(data / "golden.npy")
def write(path, image):
    sora_image.save_hdr(path + ".bin", image)
    sora_image.write_png(path + ".png", sora_image.to_u8(sora_image.tonemap_agx(image)))
base = options.get("--out-hdr", "")[:-len(".bin")]
if not base:
    pass
elif "--frame" in options:
    write(base, frames[int(options["--frame"])])
else:
    first = int(options.get("--frame-range", "0:").split(":")[0])
    for k, image in enumerate(frames):
        write(base + "_%04d" % (first + k), image)
if "--diagnostics-json" in options:
    counters = [dict(nan_count=0, inf_count=0, time_mismatch_count=0, exposure_ev=0.0) for _ in frames]
    counters[0].update(config["counters"])
    for frame, parts in zip(counters, config.get("parts", [])):
        frame.update(parts)
    behind = config.get("behind_ms") or [0.0] * len(config["frame_ms"])
    Path(options["--diagnostics-json"]).write_text(json.dumps(
        dict(frame_ms=config["frame_ms"], behind_ms=behind, frames=counters)))
sys.exit(config["exit_code"])
"""


class Harness(unittest.TestCase):
    """End-to-end runs of the script against a stand-in CLI in a temporary bench directory."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.template = Path(cls.temp.name) / "template"
        cls.golden = Synthetic.golden()
        stub = cls.template / "stub"
        stub.mkdir(parents=True)
        (stub / "sora-cli").write_text(STUB.format(python=sys.executable, scripts=str(ROOT / "scripts"),
                                                   golden_seed=bench.GOLDEN_SEED))
        (stub / "sora-cli").chmod(0o755)
        (stub / "scene.json").write_text('{"exposure_ev": 0}')
        cls.prepare(stub, cls.golden)
        with cls().patched():
            code, _ = cls.main(cls.template, "--lock", "--width", "200", "--height", "136")
        assert code == 0

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=self.temp.name)) / "work"
        shutil.copytree(self.template, self.dir)
        self.bench = self.dir / "bench"
        patches = self.patched()
        patches.__enter__()
        self.addCleanup(patches.__exit__, None, None, None)

    @staticmethod
    def prepare(stub, frames, exit_code=0, frame_ms=STEADY_MS, parts=(), behind_ms=None, **counters):
        np.save(stub / "frames.npy", np.stack(frames))
        (stub / "config.json").write_text(json.dumps(
            {"exit_code": exit_code, "frame_ms": frame_ms, "parts": list(parts), "counters": counters,
             "behind_ms": behind_ms}))

    def calls(self):
        """Options of every run of the stand-in CLI so far."""
        return [json.loads(line) for line in (self.dir / "stub" / "calls.jsonl").read_text().splitlines()]

    def fake_blender(self, _, out_dir, scene_json, spp, denoise, frames=None):
        out_dir.mkdir(parents=True)
        images = Synthetic.rendered(self.golden, spp) if denoise else self.golden
        for k in frames or range(bench.FRAMES):
            sora_image.save_hdr(out_dir / f"frame_{k:04d}.bin", images[k])
        return ({"steady_ms_per_frame": 200.0, "warmup_frame_ms": 900.0, "frame_ms": [900.0] + [200.0] * 7,
                 "blender_version": "0", "devices": []}, 2500.0, {"before": QUIET, "after": QUIET})

    @contextlib.contextmanager
    def patched(self):
        with mock.patch.object(bench, "contention", lambda: dict(QUIET)), \
                mock.patch.object(bench.Bench, "run_blender", lambda _, *a, **k: self.fake_blender(*a, **k)):
            yield

    @staticmethod
    def main(directory, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                code = bench.main(["--bench-dir", str(directory / "bench"), "--blender", sys.executable,
                                   "--cli", str(directory / "stub" / "sora-cli"), *args])
            except SystemExit as error:  # argparse
                code = error.code
        return code, output.getvalue()

    def run_bench(self, *args):
        return self.main(self.dir, *args)

    def history(self):
        path = self.bench / "history.jsonl"

        def reject(token):
            raise ValueError(token)
        lines = path.read_text().splitlines() if path.exists() else []
        return [json.loads(line, parse_constant=reject) for line in lines]

    def files(self):
        return {str(p.relative_to(self.bench)): bench.sha256(p) for p in self.bench.rglob("*") if p.is_file()}

    # --- scoring a run ---

    def test_good_run(self):
        code, output = self.run_bench("--label", "good")
        self.assertEqual(code, 0, output)
        record, = self.history()
        self.assertTrue(record["QUALITY_PASS"] and record["TIMING_VALID"])
        self.assertEqual((record["speedup_vs_blender"], record["raw_speedup_unverified"]), (2.0, None))
        self.assertEqual((record["steady_ms_per_frame"], record["warmup_frame_ms"]), (100.0, 900.0))
        self.assertTrue((self.bench / "compare_good.jpg").is_file())
        self.assertTrue((self.bench / "runs" / "good" / "result.json").is_file())
        self.assertEqual(list(self.bench.rglob(".*")), [])  # no staging leftovers

    def test_candidate_options_reach_only_the_run_under_test(self):
        self.assertNotIn("--mode", {flag for call in self.calls() for flag in call})  # the golden of setUpClass
        code, output = self.run_bench("--label", "fast", "--mode", "fast", "--cli-args=--restir off --denoise on")
        self.assertEqual(code, 0, output)
        export, render = self.calls()[-2:]
        self.assertNotIn("--mode", export)
        self.assertEqual([render[f] for f in ("--mode", "--spp", "--restir", "--denoise")], ["fast", "1", "off", "on"])
        record, = self.history()
        self.assertEqual((record["mode"], record["spp"], record["cli_args"]),
                         ("fast", 1, ["--restir", "off", "--denoise", "on"]))
        self.run_bench("--label", "pt")
        self.assertEqual([self.calls()[-1][f] for f in ("--mode", "--spp")], ["pt", "64"])

    def test_options_of_the_harness_cannot_be_overridden(self):
        before = self.files(), len(self.calls())
        for extra in ("--spp 4096", "--seed 100000", "--out-hdr x.bin", "--scene=furnace", "--lut a.cube", "--mode pt",
                      "--frame-range 0:8", "--warmup 8", "--sensor super35", "--focal-length 50", "--lens-profile a.json",
                      "--anamorphic 2", "--catseye 1", "--distortion -0.1", "--distortion-k2 0.1", "--breathing 1",
                      "--handheld 1", "--tone-map film", "--film-stock log"):
            with self.subTest(extra=extra):
                code, output = self.run_bench("--label", "x", "--mode", "fast", "--cli-args=" + extra)
                self.assertEqual(code, 2)
                self.assertIn("must not contain", output)
        self.assertEqual((self.files(), len(self.calls())), before)

    def test_work_behind_the_renderer_is_counted_once(self):
        # denoise_ms and post_ms also hold work that frame_ms already has, so only behind_ms is added.
        parts = [{"denoise_ms": 40.0, "post_ms": 7.0}] * 8
        self.prepare(self.dir / "stub", self.golden, parts=parts, behind_ms=[5.0] * 8)
        for label, cli_args in (("spaced", "--denoise oidn"), ("joined", "--denoise=oidn"), ("none", "")):
            code, output = self.run_bench("--label", label, f"--cli-args={cli_args}")
            self.assertEqual(code, 0, output)
        self.assertEqual([r["steady_ms_per_frame"] for r in self.history()], [105.0] * 3)

    def test_breakdown_leaves_the_first_frame_out(self):
        parts = [{**{key: 500.0 for key in bench.BREAKDOWN}, "mean_spp": 64.0}]
        steady = {key: float(i) for i, key in enumerate(bench.BREAKDOWN)}
        parts += [{**steady, "mean_spp": 2.0 + k % 2} for k in range(1, 8)]
        self.prepare(self.dir / "stub", self.golden, parts=parts)
        code, output = self.run_bench("--label", "parts")
        self.assertEqual(code, 0, output)
        record, = self.history()
        self.assertEqual(record["breakdown_ms"], steady)
        self.assertAlmostEqual(record["mean_spp"], 2.0 + 4 / 7)
        self.assertEqual((record["first_frame_spp"], record["fastest_frame_ms"]), (64.0, 100.0))
        self.assertIn("trace_ms 1.00", output)

    def test_speedup_needs_a_quiet_machine(self):
        with mock.patch.object(bench, "contention", lambda: dict(BUSY)):
            code, _ = self.run_bench("--label", "busy")
        record, = self.history()
        self.assertEqual((code, record["QUALITY_PASS"], record["TIMING_VALID"]), (0, True, False))
        self.assertIsNone(record["speedup_vs_blender"])
        self.assertEqual(record["raw_speedup_unverified"], 2.0)

    def test_speedup_needs_steady_frames(self):
        self.prepare(self.dir / "stub", self.golden, frame_ms=[900.0] + [100.0] * 6 + [1000.0])
        self.run_bench("--label", "jitter")
        record, = self.history()
        self.assertFalse(record["TIMING_VALID"])
        self.assertIsNone(record["speedup_vs_blender"])

    def test_speedup_needs_quality(self):
        self.prepare(self.dir / "stub", [np.minimum(f, 1.0) for f in self.golden])
        code, _ = self.run_bench("--label", "clamped")
        record, = self.history()
        self.assertEqual((code, record["QUALITY_PASS"], record["TIMING_VALID"]), (1, False, True))
        self.assertIsNone(record["speedup_vs_blender"])

    def test_exit_code_3_is_recorded_as_a_quality_failure(self):
        self.prepare(self.dir / "stub", self.golden, exit_code=3, nan_count=2, inf_count=1, time_mismatch_count=4)
        code, output = self.run_bench("--label", "invalid")
        self.assertEqual(code, 1, output)
        record, = self.history()
        self.assertFalse(record["QUALITY_PASS"])
        self.assertEqual([record[k] for k in ("sample_nan_count", "sample_inf_count", "time_mismatch_count",
                                              "image_nan_count", "image_inf_count", "exit_code")], [2, 1, 4, 0, 0, 3])
        self.assertEqual({k for k, passed in record["gates"].items() if not passed},
                         {"no_nan", "no_inf", "no_time_mismatch", "renderer_exit_code"})

    def test_nan_pixels_are_recorded_as_valid_json(self):
        broken = [f.copy() for f in self.golden]
        broken[2][5, 5, 0] = np.nan
        self.prepare(self.dir / "stub", broken)
        code, output = self.run_bench("--label", "nan")
        self.assertEqual(code, 1, output)
        record, = self.history()
        self.assertEqual((record["image_nan_count"], record["sample_nan_count"], record["rel_mse"]), (1, 0, None))

    def test_other_exit_codes_cannot_be_scored(self):
        self.prepare(self.dir / "stub", self.golden, exit_code=1)
        self.assertEqual(self.run_bench("--label", "crash")[0], 2)
        self.assertEqual(self.history(), [])
        self.assertEqual(list((self.bench / "runs").iterdir()), [])

    def test_history_survives_a_failing_sheet(self):
        with mock.patch.object(bench, "compare_sheet", side_effect=RuntimeError("no fonts")):
            self.assertEqual(self.run_bench("--label", "sheet")[0], 2)
        self.assertEqual(len(self.history()), 1)

    def test_old_pillow_has_no_font_size(self):
        from PIL import ImageFont
        original = ImageFont.load_default

        def old():
            return original()
        with mock.patch.object(ImageFont, "load_default", old):
            code, output = self.run_bench("--label", "font")
        self.assertEqual(code, 0, output)

    # --- labels ---

    def test_unsafe_labels_touch_nothing(self):
        self.assertEqual(self.run_bench("--label", "first")[0], 0)
        before = self.files()
        for label in ("..", ".", ".hidden", "a/b", "../x", "", "a\n"):
            with self.subTest(label=label):
                self.assertEqual(self.run_bench("--label=" + label)[0], 2)
                args = bench.parse_args(["--label", "ok", "--bench-dir", str(self.bench),
                                         "--cli", str(self.dir / "stub" / "sora-cli")])
                args.label = label  # past the argument parser, the second check still holds
                with self.assertRaisesRegex(bench.BenchError, "unsafe"):
                    bench.Bench(args).run()
        self.assertEqual(self.files(), before)

    def test_label_that_links_elsewhere(self):
        (self.bench / "runs").mkdir()
        (self.bench / "runs" / "link").symlink_to(self.bench / "golden")
        before = self.files()
        self.assertEqual(self.run_bench("--label", "link")[0], 2)
        self.assertEqual(self.files(), before)

    # --- the lock ---

    def test_changed_golden_is_refused(self):
        for name in ("scene.json", "frame_0003.bin"):
            path = self.bench / "golden" / name
            original = path.read_bytes()
            path.write_bytes(original + b"    ")
            code, output = self.run_bench("--label", "x")
            self.assertEqual(code, 2)
            self.assertIn(f"golden/{name} changed", output)
            path.write_bytes(original)
        self.assertEqual(self.history(), [])

    def test_golden_records_its_origin(self):
        manifest = json.loads((self.bench / "golden" / "manifest.json").read_text())
        self.assertEqual(manifest["sora_cli_sha256"], bench.sha256(self.dir / "stub" / "sora-cli"))
        self.assertEqual(manifest["git"], bench.git_revision())

    def assert_lock_fails(self, *args, message):
        before = self.files()
        code, output = self.run_bench("--lock", *args)
        self.assertEqual(code, 2)
        self.assertIn(message, output)
        self.assertEqual(self.files(), before)  # the old lock is untouched, and no leftovers

    def test_failed_lock_keeps_the_old_one(self):
        size = ("--width", "200", "--height", "136")
        missing = str(self.dir / "no-blender")
        self.assert_lock_fails("--force-golden", *size, "--blender", missing, message="Blender not found")
        with mock.patch.object(self, "fake_blender", side_effect=bench.BenchError("crashed")):
            self.assert_lock_fails("--force", message="crashed")
            self.assert_lock_fails("--force-golden", *size, message="crashed")
        with mock.patch.object(bench, "alignment_problems", return_value=["shifted"]):
            self.assert_lock_fails("--force", message="does not line up")
        rename = Path.rename

        def failing(source, target):
            if source.name == "blender_baseline.json" and source.parent.name.startswith(".staging-"):
                raise OSError("disk full")
            return rename(source, target)
        with mock.patch.object(Path, "rename", failing):
            self.assert_lock_fails("--force-golden", *size, message="disk full")

    def test_misaligned_cycles_cannot_be_locked(self):
        original = self.fake_blender

        def shifted(_, out_dir, scene_json, spp, denoise, frames=None):
            result = original(_, out_dir, scene_json, spp, denoise, frames)
            for path in [] if denoise else out_dir.glob("*.bin"):
                image = sora_image.load_hdr(path, Synthetic.width, Synthetic.height)
                sora_image.save_hdr(path, np.roll(image, 1, axis=1))
            return result
        with mock.patch.object(self, "fake_blender", shifted):
            self.assert_lock_fails("--force", message="shifted by [0, 1]")

    def test_busy_machine_cannot_lock_an_official_baseline(self):
        with mock.patch.object(bench, "contention", lambda: dict(BUSY)):
            self.assert_lock_fails("--force", message="refusing to lock")
            code, output = self.run_bench("--lock", "--force", "--allow-contended")
            self.assertEqual(code, 0, output)
        original = self.fake_blender

        def jittery(*args, **kwargs):
            result, wall_ms, shared = original(*args, **kwargs)
            return {**result, "frame_ms": [900.0] + [200.0] * 6 + [900.0]}, wall_ms, shared
        with mock.patch.object(self, "fake_blender", jittery):
            self.assert_lock_fails("--force", message="jitter")
            self.assertEqual(self.run_bench("--lock", "--force", "--allow-contended")[0], 0)
        self.assertFalse(json.loads((self.bench / "blender_baseline.json").read_text())["TIMING_VALID"])
        self.assertEqual(self.run_bench("--label", "after")[0], 0)  # a quiet run against an unofficial baseline
        record, = self.history()
        self.assertFalse(record["TIMING_VALID"])
        self.assertIsNone(record["speedup_vs_blender"])

    def test_baseline_of_an_older_harness_is_refused(self):
        path = self.bench / "blender_baseline.json"
        data = json.loads(path.read_text())
        del data["schema"]
        path.write_text(json.dumps(data))
        for args in (("--label", "x"), ("--lock",)):
            code, output = self.run_bench(*args)
            self.assertEqual(code, 2)
            self.assertIn("older harness", output)
        self.assertEqual(self.run_bench("--lock", "--force")[0], 0)
        self.assertEqual(self.run_bench("--label", "x")[0], 0)

    def make_old_baseline(self):
        """The baseline as an earlier harness wrote it: no schema, other metrics."""
        path = self.bench / "blender_baseline.json"
        data = json.loads(path.read_text())
        for key in ("schema", "TIMING_VALID", "timing_problems"):
            del data[key]
        for condition in data["conditions"].values():
            for key in ("tile_mse", "band_bias_max", "worst_tile_psnr_db"):
                del condition[key]
        path.write_text(json.dumps(data))
        return path.read_bytes()

    def test_saved_frames_can_be_scored_again(self):
        current = json.loads((self.bench / "blender_baseline.json").read_text())
        old = self.make_old_baseline()
        before = self.files()
        with mock.patch.object(self, "fake_blender", side_effect=AssertionError("must not render")):
            for _ in range(2):  # the second time must not replace the copy of the first baseline
                code, output = self.run_bench("--lock", "--rescore")
                self.assertEqual(code, 0, output)
        after = self.files()
        kept = "blender_baseline.before-rescore.json"
        self.assertEqual((self.bench / kept).read_bytes(), old)
        self.assertEqual({k: v for k, v in after.items() if k not in (kept, "blender_baseline.json")},
                         {k: v for k, v in before.items() if k != "blender_baseline.json"})
        new = json.loads((self.bench / "blender_baseline.json").read_text())
        self.assertEqual(new["conditions"], current["conditions"])  # the same frames, scored by the same code
        self.assertEqual((new["schema"], new["TIMING_VALID"]), (bench.BASELINE_SCHEMA, False))
        self.assertEqual(self.run_bench("--label", "after")[0], 0)
        record, = self.history()
        self.assertEqual((record["QUALITY_PASS"], record["speedup_vs_blender"]), (True, None))

    def test_scoring_again_needs_the_same_golden(self):
        self.make_old_baseline()
        path = self.bench / "blender_baseline.json"
        data = json.loads(path.read_text())
        data["golden_files"]["frame_0000.bin"] = "0" * 64
        path.write_text(json.dumps(data))
        before = self.files()
        code, output = self.run_bench("--lock", "--rescore")
        self.assertEqual(code, 2)
        self.assertIn("another golden", output)
        self.assertEqual(self.files(), before)
        self.assertEqual(self.run_bench("--rescore", "--label", "x")[0], 2)
        self.assertEqual(self.run_bench("--lock", "--rescore", "--force")[0], 2)

    def test_scoring_again_reports_the_extra_bounce_of_old_frames(self):
        result = self.bench / "blender" / "spp64_oidn" / "result.json"
        result.write_text('{"max_bounces": 8}')
        code, output = self.run_bench("--lock", "--rescore")
        self.assertEqual(code, 0, output)
        self.assertIn("8 Cycles bounces, one more", output)
        result.write_text('{"max_bounces": 8, "cycles_max_bounces": 7}')
        self.run_bench("--lock", "--rescore")
        self.assertEqual(json.loads((self.bench / "blender_baseline.json").read_text())["notes"], [])


class BlenderScript(unittest.TestCase):
    """The parts of render_blender_cycles.py that do not need Blender, with its modules mocked."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("render_blender_cycles",
                                                      ROOT / "scripts" / "render_blender_cycles.py")
        cls.module = importlib.util.module_from_spec(spec)
        cls.bpy = mock.MagicMock()
        with mock.patch.dict(sys.modules, bpy=cls.bpy, mathutils=mock.MagicMock()):
            spec.loader.exec_module(cls.module)

    def test_cycles_gets_one_bounce_fewer(self):
        device = types.SimpleNamespace(type="METAL", name="gpu", use=False)
        self.bpy.context.preferences.addons["cycles"].preferences.devices = [device]
        args = types.SimpleNamespace(spp=1, adaptive=False, seed=1, denoise=False)
        for scattering_events, bounces in ((1, 0), (8, 7)):
            scene = mock.MagicMock()
            self.module.configure_cycles(scene, {"max_bounces": scattering_events, "width": 1, "height": 1}, args)
            for name in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
                         "transparent_max_bounces"):
                self.assertEqual(getattr(scene.cycles, name), bounces)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            self.module.cycles_bounces(0)

    def test_frame_and_seed_bounds(self):
        def frames(selected, seed=1):
            return self.module.frames_to_render(types.SimpleNamespace(frames=selected, seed=seed), 8)
        self.assertEqual(frames(None), list(range(8)))
        self.assertEqual(frames([0, 7], seed=2147483640), [0, 7])
        for selected, seed in (([-1], 1), ([8], 1), ([], 1), ([0], -1), ([0], 2147483648), ([7], 2147483641)):
            with self.assertRaises(ValueError):
                frames(selected, seed)


class FrameTimes(unittest.TestCase):
    # A frame of 100 ms of rendering, 40 of denoising and 5 of tone mapping, as sora-cli reports it.
    FRAMES = [{"denoise_ms": 40.0, "post_ms": 7.0}] * 2

    def times(self, frame_ms, behind_ms):
        return bench.frame_times({"frame_ms": [frame_ms] * 2, "behind_ms": [behind_ms] * 2, "frames": self.FRAMES})

    def test_denoiser_on_the_gpu_is_in_frame_ms_already(self):
        self.assertEqual(self.times(140.0, 5.0), [145.0] * 2)

    def test_denoiser_on_the_cpu_runs_behind(self):
        self.assertEqual(self.times(100.0, 45.0), [145.0] * 2)

    def test_without_a_denoiser_or_in_one_thread_nothing_is_behind(self):
        self.assertEqual(self.times(105.0, 0.0), [105.0] * 2)

    def test_a_report_without_behind_ms_is_refused(self):
        with self.assertRaisesRegex(bench.BenchError, "rebuild"):
            bench.frame_times({"frame_ms": [100.0], "frames": self.FRAMES[:1]})


class PtGate(unittest.TestCase):
    """bench_pt_gate.py with stand-ins for sora-cli."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.golden = Synthetic.golden()
        cls.template = Path(cls.temp.name) / "template"
        cls.stub(cls.template, "new", Synthetic.rendered(cls.golden, 1))
        with mock.patch.object(bench, "contention", lambda: dict(QUIET)):
            code, output = cls.main(cls.template, "--lock", "--width", "200", "--height", "136")
        assert code == 0, output

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=self.temp.name)) / "work"
        shutil.copytree(self.template, self.dir)
        self.locked = self.dir / "bench" / "pt_gate" / "cinema_rain"
        self.sample = QUIET
        patch = mock.patch.object(bench, "contention", lambda: dict(self.sample))
        patch.start()
        self.addCleanup(patch.stop)

    @staticmethod
    def stub(directory, name, images, **config):
        stub = directory / name
        stub.mkdir(parents=True, exist_ok=True)
        (stub / "sora-cli").write_text(STUB.format(python=sys.executable, scripts=str(ROOT / "scripts"),
                                                   golden_seed=bench.GOLDEN_SEED))
        (stub / "sora-cli").chmod(0o755)
        np.save(stub / "golden.npy", np.stack(PtGate.golden))
        Harness.prepare(stub, images, **config)

    @staticmethod
    def main(directory, *args, build="new"):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                code = pt_gate.main(["--bench-dir", str(directory / "bench"),
                                     "--cli", str(directory / build / "sora-cli"), *args])
            except SystemExit as error:  # argparse
                code = error.code
        return code, output.getvalue()

    def gate(self, *args):
        return self.main(self.dir, "--label", "run", *args)

    def record(self):
        return json.loads((self.locked / "history.jsonl").read_text().splitlines()[-1])

    def failed(self):
        return {name for name, passed in self.record()["gates"].items() if not passed}

    def test_the_same_build_passes(self):
        code, output = self.gate()
        self.assertEqual(code, 0, output)
        record = self.record()
        self.assertTrue(record["QUALITY_PASS"] and record["TIMING_VALID"])
        self.assertEqual(record["speedup"], 1.0)
        self.assertTrue((self.locked / "runs" / "run" / "result.json").is_file())
        self.assertEqual(list(self.locked.rglob(".*")), [])  # no staging leftovers

    def test_other_noise_of_the_same_size_passes(self):
        self.stub(self.dir, "new", Synthetic.rendered(self.golden, 2))
        code, output = self.gate()
        self.assertEqual(code, 0, output)

    def test_more_noise_fails(self):
        rng = np.random.default_rng(3)  # one stream: the noise differs from frame to frame
        noisier = [(g * rng.normal(1.0, 0.1, g.shape)).clip(0).astype(np.float32) for g in self.golden]
        self.stub(self.dir, "new", noisier)
        code, output = self.gate()
        self.assertEqual(code, 1, output)
        self.assertLessEqual({"psnr_db", "trimmed_rel_mse", "temporal_flicker", "worst_tile_psnr_db"}, self.failed(), output)
        self.assertIsNone(self.record()["speedup"])

    def test_a_band_with_next_to_no_pixels_is_not_judged(self):
        reference = [np.full((100, 100, 3), 0.5, np.float32)]
        reference[0][0, :2] = 0.0
        shares = pt_gate.band_shares(reference)
        self.assertEqual(shares, [0.0002, 0.0, 0.9998, 0.0])
        locked = json.loads((self.locked / "baseline.json").read_text())
        metrics = {**locked, "sample_nan_count": 0, "tile_mse": locked["tile_mse"]}
        bias = locked["band_bias_max"]
        for band, passes in ((0, True), (2, False)):
            worse = [b + (0.5 if i == band else 0.0) for i, b in enumerate(bias)]
            gates = pt_gate.gates_of({**metrics, "band_bias_max": worse}, locked, shares)
            self.assertEqual(gates["band_bias_excess"][0], passes, band)

    def test_a_few_fireflies_do_not_decide_rel_mse(self):
        speckled = [g.copy() for g in Synthetic.rendered(self.golden, 1)]
        for image in speckled:
            image[100, 40:44] = 500.0  # 4 of 27200 pixels
        self.stub(self.dir, "new", speckled)
        code, output = self.gate()
        record = self.record()
        self.assertGreater(record["rel_mse"], 100 * record["trimmed_rel_mse"], output)
        self.assertEqual(self.failed() & {"trimmed_rel_mse", "worst_frame_trimmed_rel_mse"}, set(), output)
        self.assertIn("exposure_bias", self.failed(), output)  # but they do not go unseen
        self.assertEqual(code, 1, output)

    def test_locking_again_does_not_change_the_samples_under_test(self):
        code, output = self.main(self.dir, "--lock", "--force", "--spp", "8", "--width", "200", "--height", "136")
        self.assertEqual(code, 0, output)
        code, output = self.main(self.dir, "--lock", "--label", "run")
        self.assertEqual(code, 0, output)
        self.assertEqual(self.record()["spp"], 8)
        code, output = self.gate("--spp", "4")
        self.assertEqual(self.record()["spp"], 4)
        code, output = self.gate("--spp", "16")
        self.assertEqual(code, 2, output)
        self.assertIn("more than the baseline's 8", output)

    def test_another_exposure_is_refused(self):
        manifest = self.locked / "golden" / "manifest.json"
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "exposure_ev": 1.0}))
        code, output = self.gate()
        self.assertEqual(code, 2, output)
        self.assertIn("exposure_ev", output)

    def test_invalid_samples_fail(self):
        self.stub(self.dir, "new", Synthetic.rendered(self.golden, 1), exit_code=3, time_mismatch_count=1)
        code, output = self.gate()
        self.assertEqual(code, 1, output)
        self.assertEqual(self.failed(), {"no_time_mismatch", "renderer_exit_code"})

    def test_speed_in_turns_with_another_build(self):
        self.stub(self.dir, "old", Synthetic.rendered(self.golden, 1), frame_ms=[900.0] + [150.0] * 7,
                  behind_ms=[50.0] * 8)
        old = str(self.dir / "old" / "sora-cli")
        code, output = self.gate("--baseline-cli", old, "--min-speedup", "1.5", "--rounds", "2")
        self.assertEqual(code, 0, output)
        self.assertEqual(self.record()["speedup"], 2.0)
        self.assertEqual(self.record()["round_ms"], {"candidate": [100.0] * 2, "baseline": [200.0] * 2})
        code, output = self.gate("--baseline-cli", old, "--min-speedup", "2.5")
        self.assertEqual(code, 1, output)
        self.assertEqual(self.failed(), {"speedup"})

    def test_fewer_samples_keep_the_texture_filter_of_the_baseline(self):
        def cli_args(*args):
            code, output = self.gate(*args)
            self.assertIn(code, (0, 1), output)
            return self.record()["cli_args"]
        self.assertEqual(cli_args(), [])
        self.assertEqual(cli_args("--spp", "16"), [])
        self.assertEqual(cli_args("--spp", "12", "--cli-args=--sampler pcg"),
                         ["--sampler", "pcg", "--texture-filter-spp", "16"])
        self.assertEqual(cli_args("--spp", "12", "--cli-args=--texture-filter-spp 8"), ["--texture-filter-spp", "8"])
        self.assertEqual(cli_args("--spp", "12", "--cli-args=--texture-filter off"), ["--texture-filter", "off"])

    def test_busy_machine_cannot_judge_speed(self):
        self.sample = BUSY
        code, output = self.gate()  # quality alone does not depend on it
        self.assertEqual(code, 0, output)
        self.assertIsNone(self.record()["speedup"])
        code, output = self.gate("--min-speedup", "0.9")
        self.assertEqual(code, 2, output)
        code, output = self.gate("--min-speedup", "0.9", "--allow-contended")
        self.assertEqual(code, 0, output)

    def test_what_cannot_be_judged_is_an_error(self):
        for args in (["--scene", "cornell"], ["--seed", str(bench.GOLDEN_SEED - 7)], ["--cli-args=--profile on"],
                     ["--cli-args=--spp 4"], ["--baseline-cli", str(self.dir / "missing")]):
            code, output = self.gate(*args)
            self.assertEqual(code, 2, f"{args}: {output}")
        with open(self.locked / "golden" / "frame_0000.bin", "r+b") as frame:
            frame.write(b"\x00\x00\x80\x3f")
        code, output = self.gate()
        self.assertEqual(code, 2, output)
        self.assertIn("changed since", output)

    def test_a_changed_scene_file_is_refused(self):
        scene = self.dir / "scene.json"
        scene.write_text("{}")
        code, output = self.main(self.dir, "--scene-file", str(scene), "--lock", "--width", "200", "--height", "136")
        self.assertEqual(code, 0, output)
        scene.write_text('{"changed": true}')
        code, output = self.main(self.dir, "--scene-file", str(scene), "--label", "run")
        self.assertEqual(code, 2, output)
        self.assertIn("scene file differs", output)

    # --- shots of a scene file -------------------------------------------------------------------

    SHOT = "--shot-args=--shutter-angle 180 --f-stop=2.8 --focus-distance 4.6"
    SIZE = ["--width", "200", "--height", "136"]

    def scene_file(self, *parts, text="{}"):
        path = self.dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return str(path)

    def calls(self, build):
        """Options of every run of one build so far, and forgets them."""
        path = self.dir / build / "calls.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        path.unlink()
        return calls

    def shot_record(self, name):
        return json.loads((self.dir / "bench" / "pt_gate" / name / "history.jsonl").read_text().splitlines()[-1])

    def test_shot_options_reach_every_render_and_the_denoiser_all_but_the_golden(self):
        for build in ("old", "now"):
            self.stub(self.dir, build, Synthetic.rendered(self.golden, 1))
        scene = self.scene_file("shot", "scene.json")
        common = ["--scene-file", scene, "--name", "shot"]
        code, output = self.main(self.dir, *common, "--lock", self.SHOT, "--first-frame", "48", "--denoise", "oidn",
                                 "--golden-cli", str(self.dir / "now" / "sora-cli"), *self.SIZE, build="old")
        self.assertEqual(code, 0, output)
        golden, = self.calls("now")
        locked = self.calls("old")
        self.assertNotIn("--denoise", golden)
        self.assertEqual({c.get("--denoise") for c in locked}, {"oidn"})
        for call in [golden, *locked]:
            self.assertEqual((call["--shutter-angle"], call["--f-stop"], call["--focus-distance"],
                              call["--frame-range"]), ("180", "2.8", "4.6", "48:8"))
            self.assertNotIn("--frames", call)

        code, output = self.main(self.dir, *common, "--label", "run", "--spp", "8", "--rounds", "1",
                                 "--baseline-cli", str(self.dir / "old" / "sora-cli"),
                                 "--current-cli", str(self.dir / "now" / "sora-cli"), build="now")
        self.assertEqual(code, 0, output)
        for call in self.calls("old"):  # the other build is timed at the samples of the lock
            self.assertEqual((call["--spp"], call["--denoise"], call["--shutter-angle"]), ("16", "oidn", "180"))
            self.assertNotIn("--texture-filter-spp", call)
        now = self.calls("now")
        candidate = [c for c in now if c["--spp"] == "8"]
        current = [c for c in now if c["--spp"] == "16"]
        self.assertEqual((len(candidate), len(current)), (2, 2))  # each rendered and timed
        for call in candidate:
            self.assertEqual((call["--texture-filter-spp"], call["--denoise"]), ("16", "oidn"))
        for call in current:
            self.assertEqual(call["--denoise"], "oidn")
            self.assertNotIn("--texture-filter-spp", call)
        record = self.shot_record("shot")
        self.assertTrue(record["PASS_vs_locked"] and record["PASS_vs_current"] and record["QUALITY_PASS"], output)
        self.assertEqual((record["first_frame"], record["current"]["spp"], record["current"]["speedup"]), (48, 16, 1.0))
        self.assertTrue(record["current"]["passes_locked_gates"])

    def test_the_verdicts_against_the_lock_and_against_the_current_build_are_apart(self):
        # The current build is far cleaner than the one that locked: the candidate is as good as the lock only.
        self.stub(self.dir, "now", self.golden, frame_ms=[900.0] + [300.0] * 7)
        code, output = self.gate("--current-cli", str(self.dir / "now" / "sora-cli"))
        self.assertEqual(code, 1, output)
        record = self.record()
        self.assertTrue(record["PASS_vs_locked"])
        self.assertFalse(record["PASS_vs_current"] or record["QUALITY_PASS"])
        self.assertEqual(self.failed(), {"current_temporal_flicker", "current_worst_tile_psnr_db"})
        self.assertIsNone(record["current"]["speedup"])
        self.assertEqual(record["current"]["raw_speedup_unverified"], 3.0)  # 300 ms against 100 ms
        self.assertNotEqual(record["sha256"]["current"], "")
        self.assertIn("PASS_vs_current = false", output)

    def test_the_limits_against_the_current_build(self):
        current = {"temporal_flicker": 1.0, "worst_tile_psnr_db": 30.0}
        for flicker, tile, failing in ((1.15, 29.0, []), (1.16, 29.0, ["current_temporal_flicker"]),
                                       (1.0, 28.9, ["current_worst_tile_psnr_db"]),
                                       (float("nan"), float("nan"),
                                        ["current_temporal_flicker", "current_worst_tile_psnr_db"])):
            gates = pt_gate.current_gates_of({"temporal_flicker": flicker, "worst_tile_psnr_db": tile}, current)
            self.assertEqual([name for name, gate in gates.items() if not gate[0]], failing)

    def test_scene_files_of_one_name_keep_apart(self):
        scenes = [self.scene_file(episode, "shot1", "scene.json") for episode in ("a", "b")]
        for scene in scenes:
            code, output = self.main(self.dir, "--scene-file", scene, "--lock", *self.SIZE)
            self.assertEqual(code, 0, output)
        locks = sorted(p.name for p in (self.dir / "bench" / "pt_gate").glob("shot1_scene-*"))
        self.assertEqual(len(locks), 2, output)
        for scene in scenes:
            code, output = self.main(self.dir, "--scene-file", scene, "--label", "run")
            self.assertEqual(code, 0, output)

    def test_a_name_is_not_taken_over_by_another_scene_or_shot(self):
        first, second = self.scene_file("one.json"), self.scene_file("two.json", text='{"other": 1}')
        common = ["--name", "shot", "--lock", *self.SIZE]
        code, output = self.main(self.dir, "--scene-file", first, *common, self.SHOT)
        self.assertEqual(code, 0, output)
        for args, message in ((["--scene-file", second], "lock of another scene"),
                              (["--scene-file", first, "--shot-args=--f-stop 4"], "--shot-args differs"),
                              (["--scene-file", first, "--first-frame", "1"], "--first-frame differs"),
                              (["--scene-file", first, "--denoise", "oidn"], "--denoise differs")):
            code, output = self.main(self.dir, *args, *common)
            self.assertEqual(code, 2, f"{args}: {output}")
            self.assertIn(message, output)
        code, output = self.main(self.dir, "--scene-file", first, *common)  # nothing given: what was locked
        self.assertEqual(code, 0, output)
        self.assertIn("already locked", output)

    def test_locking_again_keeps_the_shot_that_is_not_given_again(self):
        scene = self.scene_file("shot.json")
        common = ["--scene-file", scene, "--name", "shot", *self.SIZE]
        code, output = self.main(self.dir, *common, "--lock", self.SHOT, "--first-frame", "4", "--denoise", "oidn")
        self.assertEqual(code, 0, output)
        self.scene_file("shot.json", text='{"changed": true}')
        self.calls("new")
        code, output = self.main(self.dir, *common, "--lock", "--force")
        self.assertEqual(code, 0, output)
        baseline = self.calls("new")[1]
        self.assertEqual((baseline["--f-stop"], baseline["--frame-range"], baseline["--denoise"]), ("2.8", "4:8", "oidn"))
        code, output = self.main(self.dir, *common, "--lock", "--force", "--shot-args=", "--first-frame", "0",
                                 "--denoise", "none")
        self.assertEqual(code, 0, output)
        for call in self.calls("new"):
            self.assertFalse({"--f-stop", "--frame-range", "--denoise"} & set(call))

    def test_a_lock_is_not_replaced_by_that_of_another_scene(self):
        first, second = self.scene_file("one.json"), self.scene_file("two.json")
        code, output = self.main(self.dir, "--scene-file", first, "--name", "shot", "--lock", *self.SIZE)
        self.assertEqual(code, 0, output)
        for args in (["--scene-file", second, "--lock"], ["--scene-file", second, "--lock", "--force"],
                     ["--scene-file", second, "--label", "run"], ["--scene", "cornell", "--lock", "--force"]):
            code, output = self.main(self.dir, *args, "--name", "shot", *self.SIZE)
            self.assertEqual(code, 2, f"{args}: {output}")
            self.assertIn("lock of another scene", output)
        code, output = self.main(self.dir, "--scene", "multilight", "--name", "cinema_rain", "--label", "run")
        self.assertIn("lock of another scene", output)

    def test_conditions_cannot_be_changed_for_the_candidate_alone(self):
        for option in ("--denoise oidn", "--fps 30", "--f-stop 2", "--shutter-angle=90"):
            code, output = self.gate(f"--cli-args={option}")
            self.assertEqual(code, 2, f"{option}: {output}")
            self.assertIn("must not contain", output)

    def test_fewer_samples_of_a_scene_file_keep_the_texture_filter(self):
        scene = self.scene_file("shot", "scene.json")
        code, output = self.main(self.dir, "--scene-file", scene, "--name", "shot", "--lock", *self.SIZE)
        self.assertEqual(code, 0, output)
        code, output = self.main(self.dir, "--scene-file", scene, "--name", "shot", "--label", "run", "--spp", "8")
        self.assertIn(code, (0, 1), output)
        self.assertEqual(self.shot_record("shot")["cli_args"], ["--texture-filter-spp", "16"])

    def test_a_lock_without_shot_options_still_loads(self):
        for path, keys in (("golden/manifest.json", ("shot_args", "first_frame")), ("baseline.json", ("denoise",))):
            data = json.loads((self.locked / path).read_text())
            for key in keys:
                del data[key]
            (self.locked / path).write_text(json.dumps(data))
        code, output = self.gate()
        self.assertEqual(code, 0, output)

    def test_shot_options_are_only_optics_and_motion(self):
        for value in ("--spp 4", "--mode fast", "--out x.png", "--f-stop", "--f-stop --sensor", "2.8",
                      "--f-stop 2.8 --seed 3", "--lens-profile lens.json"):
            code, output = self.main(self.dir, "--lock", f"--shot-args={value}")
            self.assertEqual(code, 2, f"{value}: {output}")
        for args in (["--first-frame", "-1"], ["--name", "../x"]):
            code, output = self.main(self.dir, "--lock", *args)
            self.assertEqual(code, 2, f"{args}: {output}")


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class Cli(unittest.TestCase):
    width, height = 64, 36
    gpu = "metal" if sys.platform == "darwin" else "cuda"

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def cli(self, *extra):
        command = [str(CLI), "--scene", "multilight", "--width", str(self.width), "--height", str(self.height),
                   "--spp", "4", *map(str, extra)]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout

    def test_scene_export(self):
        path = self.dir / "scene.json"
        self.assertEqual(self.cli("--export-scene-json", path), "")  # nothing rendered
        data = json.loads(path.read_text())
        self.assertEqual((data["width"], data["height"], data["max_bounces"]), (self.width, self.height, 8))
        self.assertEqual(sum(any(data["materials"][i["material"]]["emission"]) for i in data["instances"]), 64)
        cameras = data["cameras"]
        self.assertEqual(len(cameras), 8)
        x = [c["position"][0] for c in cameras]
        self.assertTrue(all(b > a for a, b in zip(x, x[1:])))
        pan = [c["position"][0] - c["target"][0] for c in cameras]
        self.assertNotAlmostEqual(pan[0], pan[-1])  # the view turns, it is not a pure dolly

    def test_sequence_and_single_frame_agree(self):
        sequence = json.loads(self.cli("--frames", 3, "--out-hdr", self.dir / "seq.bin", "--out", self.dir / "seq.png"))
        self.assertEqual(len(sequence["frame_ms"]), 3)
        self.assertEqual([f["seed"] for f in sequence["frames"]], [1, 2, 3])
        single = json.loads(self.cli("--frame", 2, "--out-hdr", self.dir / "one.bin"))
        self.assertEqual(single["seed"], 3)
        self.assertEqual((self.dir / "seq_0002.bin").read_bytes(), (self.dir / "one.bin").read_bytes())
        self.assertNotEqual((self.dir / "seq_0000.bin").read_bytes(), (self.dir / "seq_0002.bin").read_bytes())

    def test_a_range_is_a_part_of_the_sequence(self):
        self.cli("--frames", 5, "--out-hdr", self.dir / "all.bin")
        part = json.loads(self.cli("--frame-range", "3:2", "--out-hdr", self.dir / "part.bin"))
        self.assertEqual((part["first_frame"], len(part["frame_ms"])), (3, 2))
        self.assertEqual([f["seed"] for f in part["frames"]], [4, 5])
        self.assertEqual(sorted(p.name for p in self.dir.glob("part_*")), ["part_0003.bin", "part_0004.bin"])
        for k in (3, 4):
            part, whole = (self.dir / f"{name}_{k:04d}.bin" for name in ("part", "all"))
            self.assertEqual(part.read_bytes(), whole.read_bytes())

    def test_sequences_may_be_long(self):
        # Frame 9 sees what frame 5 did: the camera has turned round at frame 7. The seeds are made equal.
        self.cli("--frame", 9, "--seed", 1, "--out-hdr", self.dir / "back.bin")
        self.cli("--frame", 5, "--seed", 5, "--out-hdr", self.dir / "forth.bin")
        self.assertEqual((self.dir / "back.bin").read_bytes(), (self.dir / "forth.bin").read_bytes())
        far = json.loads(self.cli("--frame-range", "123456:2", "--out-hdr", self.dir / "far.bin"))
        self.assertEqual(far["first_frame"], 123456)
        self.assertEqual(sorted(p.name for p in self.dir.glob("far_*")), ["far_123456.bin", "far_123457.bin"])

    def test_warm_up_replaces_the_expensive_first_frame(self):
        def part(name, *extra):
            run = json.loads(self.cli("--mode", "fast", "--spp", 1, "--frame-range", "6:2", *extra,
                                      "--out-hdr", self.dir / f"{name}.bin"))
            files = sorted(self.dir.glob(f"{name}_*"))
            self.assertEqual([p.name for p in files], [f"{name}_0006.bin", f"{name}_0007.bin"])
            return run, [p.read_bytes() for p in files]

        cold, _ = part("cold")
        warm, image = part("warm", "--warmup", 6)
        self.assertGreater(cold["frames"][0]["mean_spp"], 32)
        self.assertLess(warm["frames"][0]["mean_spp"], 8)
        first, second = warm["frames"]
        self.assertGreater(first["warmup_ms"], 0)
        self.assertGreater(first["total_ms"], first["warmup_ms"] + warm["frame_ms"][0])
        self.assertEqual((second["warmup_ms"], cold["frames"][0]["warmup_ms"]), (0, 0))
        self.assertEqual(part("more", "--warmup", 100)[1], image)  # there are only six frames before frame 6

    def test_startup_work_is_charged_to_the_first_frame_only(self):
        for backend in (self.gpu, "cpu"):
            run = json.loads(self.cli("--backend", backend, "--frames", 3, "--out-hdr", self.dir / "t.bin"))
            first, *others = run["frames"]
            # The track only moves the camera: nothing is rebuilt after the first upload.
            self.assertEqual((first["tlas_builds"], first["blas_builds"]), (1, 3))
            self.assertGreater(first["vertex_upload_bytes"], 0)
            for frame, elapsed in zip(others, run["frame_ms"][1:]):
                self.assertEqual([frame[k] for k in ("tlas_builds", "blas_builds", "vertex_upload_bytes", "setup_ms")],
                                 [0, 0, 0, 0])
                self.assertAlmostEqual(frame["total_ms"], elapsed, places=2)  # no file output of earlier frames

    def test_every_frame_accounts_for_its_time(self):
        for mode in ("pt", "fast"):
            run = json.loads(self.cli("--mode", mode, "--frames", 3, "--out-hdr", self.dir / "b.bin"))
            self.assertEqual([len(run["frame_ms"]), len(run["io_ms"])], [3, 3])
            self.assertEqual(run["behind_ms"], [0, 0, 0])  # without --denoise oidn nothing of a frame is left out
            self.assertGreater(run["sequence_ms"], sum(run["frame_ms"]) * 0.99)
            for frame, elapsed, io in zip(run["frames"], run["frame_ms"], run["io_ms"]):
                self.assertEqual(frame["mode"], mode)
                self.assertGreater(io, 0)
                self.assertAlmostEqual(frame["io_ms"], io, places=2)
                parts = [frame[k] for k in ("trace_ms", "restir_ms", "denoise_ms", "post_ms")]
                self.assertTrue(all(ms >= 0 for ms in parts), frame)
                self.assertGreater(frame["trace_ms"], 0)
                self.assertEqual(frame["restir_ms"] > 0 and frame["denoise_ms"] > 0, mode == "fast")
                self.assertLessEqual(sum(parts), frame["render_ms"] * 1.01)
                self.assertAlmostEqual(frame["fixed_ms"] + frame["trace_ms"] + frame["restir_ms"],
                                       frame["sync_ms"] + frame["render_ms"], places=2)
                self.assertLessEqual(frame["sync_ms"] + frame["render_ms"], elapsed * 1.01 + 0.1)
        self.assertGreater(run["frames"][0]["mean_spp"], 32)  # a first frame has no history to rely on

    def test_behind_ms_completes_frame_ms_with_a_denoiser(self):
        command = [str(CLI), "--scene", "multilight", "--width", "640", "--height", "360",  # denoising takes long
                   "--spp", "4", "--frames", "3", "--denoise", "oidn"]
        run = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "SORA_OIDN_DEVICE": "cpu"})
        if "has no OpenImageDenoise" in run.stderr:
            self.skipTest("built without OpenImageDenoise")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        for frame, total, behind in zip(report["frames"], bench.frame_times(report), report["behind_ms"]):
            self.assertGreaterEqual(behind, frame["denoise_ms"])
            self.assertLessEqual(behind, frame["denoise_ms"] + frame["post_ms"] + 0.01)
            self.assertGreaterEqual(total, frame["render_ms"] * 0.99)
            # Counted twice, the denoiser would be in what is over.
            self.assertLess(total - frame["sync_ms"] - frame["render_ms"], 0.5 * frame["denoise_ms"])

    def test_profile_times_the_stages(self):
        stages = ("raygen", "trace", "shade", "shadow", "accumulate", "tonemap")
        plain = json.loads(self.cli("--out-hdr", self.dir / "plain.bin"))
        profiled = json.loads(self.cli("--out-hdr", self.dir / "profiled.bin", "--profile", "on"))
        self.assertEqual([k for k in stages if k in plain["stage_ms"]], [])
        self.assertTrue(all(profiled["stage_ms"][k] > 0 for k in stages), profiled["stage_ms"])
        self.assertEqual((self.dir / "plain.bin").read_bytes(), (self.dir / "profiled.bin").read_bytes())

    def test_look_never_reaches_the_linear_output(self):
        lut = self.dir / "invert.cube"
        corners = [(r, g, b) for b in (0, 1) for g in (0, 1) for r in (0, 1)]
        lut.write_text("LUT_3D_SIZE 2\n" + "".join(f"{1 - r} {1 - g} {1 - b}\n" for r, g, b in corners))
        for backend in (self.gpu, "cpu"):
            for name, extra in (("plain", ()), ("look", ("--lut", lut)), ("grain", ("--grain", 0.2))):
                files = "--out-hdr", self.dir / f"{name}.bin", "--out", self.dir / f"{name}.png"
                self.cli("--backend", backend, *files, *extra)
            plain, look, grain = (self.read_png(f"{name}.png") for name in ("plain", "look", "grain"))
            self.assertLessEqual(int(np.abs(255 - plain - look).max()), 1)
            self.assertGreater(int(np.abs(plain - grain).max()), 3)
            linear = {(self.dir / f"{name}.bin").read_bytes() for name in ("plain", "look", "grain")}
            self.assertEqual(len(linear), 1)

    def read_png(self, name):
        from PIL import Image
        return np.asarray(Image.open(self.dir / name).convert("RGB"), int)

    def test_qoi_by_name_or_by_option(self):
        self.cli("--frames", 2, "--out", self.dir / "a.png", "--out-qoi", self.dir / "a.qoi")
        self.cli("--frames", 2, "--out", self.dir / "b.qoi")
        for k in range(2):
            data = (self.dir / f"a_{k:04d}.qoi").read_bytes()
            self.assertEqual(data[:4], b"qoif")
            self.assertEqual(data, (self.dir / f"b_{k:04d}.qoi").read_bytes())
            try:
                from PIL import Image
                image = np.asarray(Image.open(self.dir / f"a_{k:04d}.qoi").convert("RGB"), int)
            except OSError:
                continue  # Pillow reads QOI since 9.5
            self.assertTrue((image == self.read_png(f"a_{k:04d}.png")).all())

    def test_usage_errors(self):
        for extra in (("--restir", "on"), ("--denoise", "off"), ("--mode", "best"),
                      ("--mode", "fast", "--restir", "maybe"), ("--grain", "-1"), ("--grain", "lots"),
                      ("--out", "x.qoi", "--out-qoi", "y.qoi"), ("--frames", "0"), ("--frame-range", "3"),
                      ("--frame-range", "3:0"), ("--frame-range", "x:2"), ("--frame-range", "3:2:1"),
                      ("--frame-range", "4294967295:2"), ("--frames", "2", "--frame-range", "0:2"),
                      ("--frame", "1", "--frames", "2"), ("--warmup", "3")):
            with self.subTest(extra=extra), self.assertRaises(subprocess.CalledProcessError) as caught:
                self.cli(*extra)
            self.assertEqual(caught.exception.returncode, 2, extra)
        for extra in (("--mode", "fast", "--spp", "0"), ("--mode", "fast", "--backend", "cpu"),
                      ("--lut", self.dir / "missing.cube"), ("--out", self.dir / "plain.bin" / "x.png")):
            (self.dir / "plain.bin").touch()
            with self.subTest(extra=extra), self.assertRaises(subprocess.CalledProcessError) as caught:
                self.cli(*extra)
            self.assertEqual(caught.exception.returncode, 1, extra)

    def test_shot_file_wins_over_the_command_line(self):
        shot = self.dir / "shot.json"
        shot.write_text('{"seed": 7, "spp": 2}')
        run = json.loads(self.cli("--seed", 5, "--shot-json", shot))
        self.assertEqual((run["seed"], run["spp"]), (7, 2))
        shot.write_text('{"spp": 2}')
        self.assertEqual(json.loads(self.cli("--seed", 5, "--shot-json", shot))["seed"], 5)

    def test_degenerate_camera_is_not_exported(self):
        shot, path = self.dir / "bad.json", self.dir / "bad_scene.json"
        shot.write_text('{"camera": {"position": [0, 1, 0], "target": [0, 1, 0]}}')
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            self.cli("--shot-json", shot, "--export-scene-json", path)
        self.assertEqual(caught.exception.returncode, 1)
        self.assertFalse(path.exists())

    def test_png_is_the_agx_of_the_hdr(self):
        from PIL import Image

        self.cli("--out-hdr", self.dir / "d.bin", "--out", self.dir / "d.png")
        hdr = sora_image.load_hdr(self.dir / "d.bin", self.width, self.height)
        expected = sora_image.to_u8(sora_image.tonemap_agx(hdr)).astype(int)
        actual = np.asarray(Image.open(self.dir / "d.png").convert("RGB"), int)
        self.assertLessEqual(int(np.abs(actual - expected).max()), 1)

        sora_image.write_png(self.dir / "again.png", sora_image.to_u8(sora_image.tonemap_agx(hdr)))
        self.assertTrue((np.asarray(Image.open(self.dir / "again.png")) == expected).all())


if __name__ == "__main__":
    unittest.main()
