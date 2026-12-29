#!/usr/bin/env python3
"""Speed + quality gate for sora-render against Blender Cycles on the identical scene.

    python3 scripts/bench_vs_blender.py --lock                      # golden + Blender baseline, once
    python3 scripts/bench_vs_blender.py --label <tag> --spp <n>     # render, score, gate
    python3 scripts/bench_vs_blender.py --label <tag> --mode fast   # the same for the fast mode, 1 spp
    python3 scripts/bench_vs_blender.py --lock --rescore            # new metrics for the saved Cycles frames

Exit codes: 0 QUALITY_PASS, 1 quality gate failed, 2 the benchmark itself could not run.
`speedup_vs_blender` is null unless QUALITY_PASS and TIMING_VALID both hold; the raw quotient is
then only in `raw_speedup_unverified`.
Everything is written under bench/ (not tracked). Needs numpy and Pillow.
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sora_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FRAMES = 8
SCENE = "multilight"
# The golden sample sequences must not overlap the ones under test, or noise would be shared.
GOLDEN_SEED = 100_000
GOLDEN_STILL_SEED = 200_000
BLENDER_SEED = 1
PRIMARY_SPP = 64  # the baseline condition the gate compares against
# The golden must be far cleaner than what it judges. On multilight at 720p two independent 256 spp
# renders only agree to SSIM 0.76 (1024 spp: 0.90), so a perfect renderer would fail the 0.92 floor.
GOLDEN_SPP = 4096
GOLDEN_STILL_SPP = 8192


LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
DEFAULT_SPP = {"pt": 64, "fast": 1}
# Options of sora-cli that the harness sets itself, and those that change the image on purpose.
RESERVED_OPTIONS = {"--scene", "--backend", "--mode", "--width", "--height", "--spp", "--max-bounces", "--seed",
                    "--frame", "--frames", "--frame-range", "--warmup", "--out", "--out-qoi", "--out-hdr",
                    "--out-exr", "--out-albedo", "--out-normal", "--out-clay", "--export-scene-json", "--diagnostics-json", "--shot-json", "--lut", "--grain",
                    "--bloom", "--bloom-threshold", "--halation", "--vignette", "--ca", "--aperture", "--f-stop",
                    "--focus-distance", "--aperture-blades", "--shutter-angle", "--shutter-steps", "--sensor",
                    "--focal-length", "--lens-profile", "--anamorphic", "--catseye", "--distortion", "--distortion-k2",
                    "--breathing", "--handheld", "--tone-map", "--film-stock", "--film-gamut"}
# Parts of a frame as sora-cli reports them. fixed_ms is what remains without trace and restir, the
# cost that fewer samples cannot reduce; io_ms runs beside the next frame and is not part of its time.
BREAKDOWN = ("sync_ms", "trace_ms", "restir_ms", "denoise_ms", "post_ms", "fixed_ms", "io_ms")
BASELINE_SCHEMA = 2  # bump when the baseline's metrics or its render settings change meaning

# Timing is trusted only on a quiet machine and with steady frame times.
MAX_OTHER_CPU = 0.25     # share of all cores used by other processes
MAX_LOAD_PER_CORE = 1.5  # one-minute load average; Blender's own threads can reach 1
ACTIVE_RENDERER_CPU = 20.0  # percent of one core: an idle Blender window does not count
MAX_FRAME_JITTER = 1.25  # slowest / median frame, without the warm-up frame

INVISIBLE_MSE = 1e-4  # display-space error of a tile (40 dB) that no gate holds against it
# White noise of that MSE has twice its variance in each of the two neighbour differences.
INVISIBLE_GRADIENT_MSE = 4 * INVISIBLE_MSE

# Linear radiance bands of the golden's luma: shadows, midtones, bright, emitters and highlights.
BANDS = (0.0, 0.02, 0.2, 1.0, math.inf)


class BenchError(Exception):
    pass


# --- quality gate ------------------------------------------------------------------------------

def at_most(value, limit):
    return value <= limit, value, limit  # False for NaN


def at_least(value, limit):
    return value >= limit, value, limit


def tile_excess_db(run, baseline, floor):
    """How much worse the worst tile is than the same tile of the baseline.

    Below `floor` an error is invisible, so it is not held against a cleaner baseline tile.
    """
    ratio = np.asarray(run, np.float64) / np.maximum(np.asarray(baseline, np.float64), floor)
    return 10.0 * float(np.log10(np.maximum(ratio.max(), 1e-12)))


def quality_gates(run, baseline):
    """`run` and `baseline` come from score(); returns {name: (passed, value, limit)}.

    The run also carries the renderer's own sample counters (see Bench.run).
    """
    band_excess = float(np.max(np.subtract(run["band_bias_max"], baseline["band_bias_max"])))  # keeps NaN
    return {
        "no_nan": at_most(run["image_nan_count"] + run["sample_nan_count"], 0),
        "no_inf": at_most(run["image_inf_count"] + run["sample_inf_count"], 0),
        "no_negative": at_most(run["negative_count"], 0),
        "no_time_mismatch": at_most(run["time_mismatch_count"], 0),
        # Display space, whole image.
        "psnr_db": at_least(run["psnr_db"], baseline["psnr_db"] - 0.5),
        "worst_frame_psnr_db": at_least(run["worst_frame_psnr_db"], baseline["worst_frame_psnr_db"] - 1.0),
        "ssim": at_least(run["ssim"], max(0.92, baseline["ssim"] - 0.015)),
        # Time.
        "temporal_flicker": at_most(run["temporal_flicker"], baseline["temporal_flicker"] * 1.15),
        "worst_transition_flicker": at_most(run["worst_transition_flicker"],
                                            baseline["worst_transition_flicker"] * 1.25),
        "rgb_flicker": at_most(run["rgb_flicker"], baseline["rgb_flicker"] * 1.15),
        "worst_transition_rgb_flicker": at_most(run["worst_transition_rgb_flicker"],
                                                baseline["worst_transition_rgb_flicker"] * 1.25),
        # Linear radiance: AgX hides clamped highlights, fireflies and lifted shadows.
        "rel_mse": at_most(run["rel_mse"], baseline["rel_mse"] * 1.25),
        "worst_frame_rel_mse": at_most(run["worst_frame_rel_mse"], baseline["worst_frame_rel_mse"] * 1.5),
        "exposure_bias": at_most(run["exposure_bias"], 0.02),
        "worst_frame_exposure_bias": at_most(run["worst_frame_exposure_bias"], 0.03),
        "band_bias_excess": at_most(band_excess, 0.02),
        # Local damage that a whole-image mean dilutes.
        "worst_tile_psnr_db": at_least(run["worst_tile_psnr_db"], baseline["worst_tile_psnr_db"] - 1.0),
        "tile_excess_db": at_most(tile_excess_db(run["tile_mse"], baseline["tile_mse"], INVISIBLE_MSE), 3.0),
        "tile_detail_excess_db": at_most(
            tile_excess_db(run["tile_gradient_mse"], baseline["tile_gradient_mse"], INVISIBLE_GRADIENT_MSE), 2.0),
    }


def score(frames, golden, exposure_ev):
    """Metrics of a linear image sequence against the golden sequence."""
    if len(frames) != len(golden):
        raise ValueError("the sequence and the golden differ in length")

    def one(pair):
        frame, reference = pair
        with np.errstate(invalid="ignore", over="ignore"):  # NaN / Inf are counted below
            display = sora_image.tonemap_agx(frame, exposure_ev)
            shown = sora_image.tonemap_agx(reference, exposure_ev)
            nan_count, inf_count = sora_image.invalid_counts(frame)
            return display, shown, {
                "mse": sora_image.mse(display, shown),
                "ssim": sora_image.ssim(display, shown),
                "rel_mse": sora_image.rel_mse(frame, reference),
                "mean_rgb_ratio": sora_image.mean_rgb_ratio(frame, reference),
                "band_bias": sora_image.band_bias(frame, reference, BANDS),
                "tile_mse": sora_image.tile_mse(display, shown),
                "tile_gradient_mse": sora_image.tile_gradient_mse(display, shown),
                "nan": nan_count, "inf": inf_count, "negative": int((frame < 0).sum()),
            }

    with ThreadPoolExecutor(min(FRAMES, os.cpu_count() or 1)) as pool:
        scored = list(pool.map(one, zip(frames, golden)))
    per_frame = [s[2] for s in scored]
    luma_change, rgb_change = sora_image.temporal_changes([s[0] for s in scored], [s[1] for s in scored])

    def stack(key):
        return np.stack([p[key] for p in per_frame])

    ratio = stack("mean_rgb_ratio")
    tile_mse = stack("tile_mse").max(axis=0)
    return {
        "psnr_db": sora_image.psnr_from_mse(float(stack("mse").mean())),
        "worst_frame_psnr_db": sora_image.psnr_from_mse(float(stack("mse").max())),
        "ssim": float(stack("ssim").mean()),
        "temporal_flicker": float(np.sqrt(np.mean(np.square(luma_change)))),
        "worst_transition_flicker": max(luma_change),
        "rgb_flicker": float(np.sqrt(np.mean(np.square(rgb_change)))),
        "worst_transition_rgb_flicker": max(rgb_change),
        "rel_mse": float(stack("rel_mse").mean()),
        "worst_frame_rel_mse": float(stack("rel_mse").max()),
        "mean_rgb_ratio": ratio.mean(axis=0).tolist(),
        "exposure_bias": float(np.abs(ratio.mean(axis=0) - 1.0).max()),
        "worst_frame_exposure_bias": float(np.abs(ratio - 1.0).max()),
        "band_bias_max": np.abs(stack("band_bias")).max(axis=(0, 2)).tolist(),
        "worst_tile_psnr_db": sora_image.psnr_from_mse(float(tile_mse.max())),
        "image_nan_count": sum(p["nan"] for p in per_frame),
        "image_inf_count": sum(p["inf"] for p in per_frame),
        "negative_count": sum(p["negative"] for p in per_frame),
        "tile_mse": tile_mse.tolist(),
        "tile_gradient_mse": stack("tile_gradient_mse").max(axis=0).tolist(),
        "per_frame": [{"psnr_db": sora_image.psnr_from_mse(p["mse"]), "ssim": p["ssim"], "rel_mse": p["rel_mse"]}
                      for p in per_frame],
    }


BULKY = ("per_frame", "tile_mse", "tile_gradient_mse")  # not repeated in history.jsonl
ALIGNMENT_FRAMES = (0, FRAMES - 1)


def alignment_problems(entry):
    """Same camera, lights and exposure? Checked on a nearly converged Cycles image."""
    problems = []
    if list(entry["shift_dy_dx"]) != [0, 0]:
        problems.append(f"shifted by {entry['shift_dy_dx']} pixels")
    if not all(0.97 <= r <= 1.03 for r in entry["mean_rgb_ratio"]):
        problems.append(f"mean RGB ratio {entry['mean_rgb_ratio']} outside [0.97, 1.03]")
    if not entry["psnr_db"] >= 39.5:
        problems.append(f"PSNR {entry['psnr_db']:.2f} dB below 39.5 dB")
    return problems


def shift_pixels(image, reference):
    """Integer (dy, dx) that best aligns two images, by phase correlation of their luma."""
    a = sora_image.luma(image)
    b = sora_image.luma(reference)
    cross = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    peak = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-12), s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(peak)), peak.shape)
    height, width = a.shape
    return [int(dy if dy <= height // 2 else dy - height), int(dx if dx <= width // 2 else dx - width)]


# --- processes ---------------------------------------------------------------------------------

def contention():
    """What else is using the machine right now."""
    listing = subprocess.run(["ps", "-axo", "pid=,pcpu=,comm="], capture_output=True, text=True, check=True,
                             env={**os.environ, "LC_ALL": "C"}).stdout
    others = []
    for line in listing.splitlines():
        pid, cpu, name = line.split(None, 2)
        if int(pid) != os.getpid():
            others.append((float(cpu), os.path.basename(name.strip()).lower()))
    return {
        "active_renderers": sum(1 for cpu, name in others
                                if name in ("blender", "sora-cli") and cpu >= ACTIVE_RENDERER_CPU),
        "other_cpu_percent": round(sum(cpu for cpu, _ in others), 1),
        "load_1m": round(os.getloadavg()[0], 2),
        "cores": os.cpu_count() or 1,
    }


def timing_problems(shared, frame_ms):
    """Reasons not to trust a timing; empty when it is valid. `frame_ms` includes the warm-up frame."""
    problems = []
    for when, sample in shared.items():
        if sample["active_renderers"]:
            problems.append(f"{when}: {sample['active_renderers']} other renderer(s) active")
        if sample["other_cpu_percent"] > MAX_OTHER_CPU * 100.0 * sample["cores"]:
            problems.append(f"{when}: other processes use {sample['other_cpu_percent']:.0f}% CPU")
        if sample["load_1m"] > MAX_LOAD_PER_CORE * sample["cores"]:
            problems.append(f"{when}: load average {sample['load_1m']} on {sample['cores']} cores")
    steady = frame_ms[1:]
    if steady:
        jitter = max(steady) / float(np.median(steady))
        if not jitter <= MAX_FRAME_JITTER:
            problems.append(f"frame times jitter: max / median = {jitter:.2f}")
    return problems


def frame_times(diagnostics):
    """Time of every frame of a sequence report of sora-cli, each part of it counted once.

    behind_ms is what the writing thread did that frame_ms leaves out: tone mapping and, unless the denoiser
    runs on the GPU, denoising. denoise_ms and post_ms of a frame also count work that frame_ms already has.
    """
    if "behind_ms" not in diagnostics:
        raise BenchError("this sora-cli reports no behind_ms and is older than the harness: rebuild it")
    return [frame + behind for frame, behind in zip(diagnostics["frame_ms"], diagnostics["behind_ms"])]


def timed(command, what, accept=(0,)):
    """Returns (wall ms, contention before and after, exit code)."""
    before = contention()
    start = time.perf_counter()
    process = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    wall_ms = (time.perf_counter() - start) * 1e3
    after = contention()
    if process.returncode not in accept:
        raise BenchError(f"{what} failed with exit code {process.returncode}\n"
                         f"{process.stdout[-3000:]}\n{process.stderr[-3000:]}")
    return wall_ms, {"before": before, "after": after}, process.returncode


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def json_value(value):
    """NaN and Inf become null: JSON has neither, and a failed metric must still be recorded."""
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_value(value), indent=1, allow_nan=False) + "\n")


@contextlib.contextmanager
def staging(parent):
    """A scratch directory next to the results; unfinished work in it disappears."""
    parent.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def publish(moves):
    """Moves finished (source, target) pairs into place, all or none: old targets return on failure."""
    done = []  # (target, backup or None)
    try:
        for source, target in moves:
            backup = None
            if target.exists():
                backup = target.with_name(f".old-{os.getpid()}-{target.name}")
                target.rename(backup)
            done.append((target, backup))
            source.rename(target)
    except BaseException:
        for target, backup in reversed(done):
            if target.exists():
                remove(target)
            if backup:
                backup.rename(target)
        raise
    for _, backup in done:
        if backup:
            remove(backup)


class Bench:
    def __init__(self, args):
        self.args = args
        self.dir = Path(args.bench_dir).resolve()
        self.cli = Path(args.cli).resolve()
        if not self.cli.is_file():
            raise BenchError("sora-cli is not built: cmake --build build -j")

    def run_dir(self):
        """bench/runs/<label>; anything that could resolve elsewhere is refused before touching files."""
        runs = (self.dir / "runs").resolve()
        target = runs / self.args.label
        if not LABEL.fullmatch(self.args.label) or target.resolve().parent != runs:
            raise BenchError(f"unsafe --label: {self.args.label!r}")
        return target

    def cli_command(self, width, height, *extra):
        return [self.cli, "--scene", SCENE, "--backend", "metal", "--width", width, "--height", height,
                "--max-bounces", 8, *extra]

    def export_scene(self, path, width, height):
        timed(self.cli_command(width, height, "--export-scene-json", path), "scene export")
        return sha256(path)

    # --- locking ---------------------------------------------------------------------------------

    def lock(self):
        """Builds what is missing or forced. The previous lock stays intact until all of it is ready."""
        golden, baseline = self.dir / "golden", self.dir / "blender_baseline.json"
        new_golden = self.args.force_golden or not (golden / "manifest.json").is_file()
        if not new_golden and not self.args.force and baseline.is_file():
            if read_json(baseline).get("schema") != BASELINE_SCHEMA:
                raise BenchError("the locked baseline is from an older harness: --lock --rescore keeps its frames, "
                                 "--lock --force measures again")
            print("golden and baseline are already locked (--force measures the baseline again)")
            return
        # Cheap reasons to give up come before hours of rendering.
        blender = self.find_blender()
        self.require_valid_timing(timing_problems({"now": contention()}, []))
        with staging(self.dir) as stage:
            if new_golden:
                self.build_golden(stage / "golden")
                if not golden.exists():  # nothing to protect: keep it even if the baseline fails
                    publish([(stage / "golden", golden)])
                    new_golden = False
            self.build_baseline(stage, stage / "golden" if new_golden else golden, blender)
            moves = [(stage / "blender", self.dir / "blender"), (stage / "blender_baseline.json", baseline)]
            publish(([(stage / "golden", golden)] if new_golden else []) + moves)

    def require_valid_timing(self, problems):
        if problems and not self.args.allow_contended:
            raise BenchError("refusing to lock timings from a busy machine (--allow-contended locks them as "
                             "unofficial):\n  " + "\n  ".join(problems))

    def build_golden(self, golden):
        args = self.args
        width, height = args.width, args.height
        golden.mkdir()
        scene_hash = self.export_scene(golden / "scene.json", width, height)
        print(f"golden: {FRAMES} frames at {args.golden_spp} spp, frame 0 at {args.golden_still_spp} spp", flush=True)
        timed(self.cli_command(width, height, "--frames", FRAMES, "--spp", args.golden_spp, "--seed", GOLDEN_SEED,
                               "--out-hdr", golden / "frame.bin", "--out", golden / "frame.png"), "golden")
        timed(self.cli_command(width, height, "--frame", 0, "--spp", args.golden_still_spp,
                               "--seed", GOLDEN_STILL_SEED, "--out-hdr", golden / "still.bin",
                               "--out", golden / "still.png"), "golden still")
        files = {p.name: sha256(p) for p in sorted(golden.glob("*.bin"))}
        write_json(golden / "manifest.json", {
            "scene": SCENE, "scene_sha256": scene_hash, "width": width, "height": height,
            "spp": args.golden_spp, "seed": GOLDEN_SEED, "still_spp": args.golden_still_spp,
            "still_seed": GOLDEN_STILL_SEED, "git": git_revision(), "sora_cli_sha256": sha256(self.cli),
            "files": files})

    def load_golden(self, golden=None):
        golden = golden or self.dir / "golden"
        if not (golden / "manifest.json").is_file():
            raise BenchError("no golden reference: run scripts/bench_vs_blender.py --lock first")
        manifest = read_json(golden / "manifest.json")
        for name, digest in {**manifest["files"], "scene.json": manifest["scene_sha256"]}.items():
            if not (golden / name).is_file() or sha256(golden / name) != digest:
                raise BenchError(f"golden/{name} changed since it was locked")
        size = manifest["width"], manifest["height"]
        frames = [sora_image.load_hdr(golden / f"frame_{k:04d}.bin", *size) for k in range(FRAMES)]
        still = sora_image.load_hdr(golden / "still.bin", *size)
        return manifest, frames, still

    # --- Blender baseline ----------------------------------------------------------------------

    def find_blender(self):
        blender = shutil.which(self.args.blender or os.environ.get("BLENDER") or "blender")
        if not blender:
            raise BenchError("Blender not found: pass --blender or set BLENDER")
        return blender

    def run_blender(self, blender, out_dir, scene_json, spp, denoise, frames=None):
        out_dir.mkdir(parents=True)
        command = [blender, "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", ROOT / "scripts" / "render_blender_cycles.py", "--",
                   "--scene-json", scene_json, "--out-dir", out_dir, "--spp", spp,
                   "--seed", BLENDER_SEED, "--denoise" if denoise else "--no-denoise"]
        if frames is not None:
            command += ["--frames", *frames]
        wall_ms, shared, _ = timed(command, f"Blender {spp} spp")
        return read_json(out_dir / "result.json"), wall_ms, shared

    def score_condition(self, directory, golden, golden_still, exposure, size):
        """Metrics of the denoised Cycles sequence saved in `directory`."""
        frames = [sora_image.load_hdr(directory / f"frame_{k:04d}.bin", *size) for k in range(FRAMES)]
        metrics = score(frames, golden, exposure)
        if metrics["image_nan_count"] or metrics["image_inf_count"] or metrics["negative_count"]:
            raise BenchError("Blender produced NaN, Inf or negative radiance")
        metrics["still_psnr_db"] = sora_image.psnr_db(sora_image.tonemap_agx(frames[0], exposure),
                                                      sora_image.tonemap_agx(golden_still, exposure))
        return metrics

    def check_alignment(self, directory, spp, golden, exposure, size):
        """How far Cycles can get from the golden at all: nearly converged, no denoiser. This is the
        residual of the differing shading models, and the proof that camera and lights line up."""
        alignment = []
        for k in ALIGNMENT_FRAMES:
            image = sora_image.load_hdr(directory / f"frame_{k:04d}.bin", *size)
            display = sora_image.tonemap_agx(image, exposure)
            reference = sora_image.tonemap_agx(golden[k], exposure)
            entry = {
                "frame": k, "spp": spp,
                "shift_dy_dx": shift_pixels(display, reference),
                "mean_rgb_ratio": sora_image.mean_rgb_ratio(image, golden[k]).tolist(),
                "psnr_db": sora_image.psnr_db(display, reference),
                "ssim": sora_image.ssim(display, reference),
                "rel_mse": sora_image.rel_mse(image, golden[k]),
            }
            misaligned = alignment_problems(entry)
            if misaligned:
                raise BenchError(f"Cycles does not line up with the golden in frame {k}: " + "; ".join(misaligned))
            alignment.append(entry)
        return alignment

    def build_baseline(self, stage, golden_dir, blender):
        manifest, golden, golden_still = self.load_golden(golden_dir)
        size = manifest["width"], manifest["height"]
        scene_json = golden_dir / "scene.json"
        exposure = read_json(scene_json)["exposure_ev"]
        blender_dir = stage / "blender"

        conditions, problems = {}, []
        for spp in sorted({PRIMARY_SPP, *self.args.blender_spp}):
            name = f"spp{spp}_oidn"
            print(f"Blender Cycles: {name}", flush=True)
            result, wall_ms, shared = self.run_blender(blender, blender_dir / name, scene_json, spp, True)
            unsteady = timing_problems(shared, result["frame_ms"])
            self.require_valid_timing(unsteady)
            problems += [f"{name} {p}" for p in unsteady]
            conditions[name] = {
                "spp": spp, "denoise": True,
                "steady_ms_per_frame": result["steady_ms_per_frame"],
                "wall_ms_per_frame": wall_ms / FRAMES,
                "warmup_frame_ms": result["warmup_frame_ms"],
                "frame_ms": result["frame_ms"],
                "contention": shared,
                "blender_version": result["blender_version"],
                "devices": result["devices"],
                **self.score_condition(blender_dir / name, golden, golden_still, exposure, size),
            }
        print(f"Blender Cycles: {self.args.alignment_spp} spp alignment reference", flush=True)
        directory = blender_dir / "alignment"
        self.run_blender(blender, directory, scene_json, self.args.alignment_spp, False, ALIGNMENT_FRAMES)
        alignment = self.check_alignment(directory, self.args.alignment_spp, golden, exposure, size)
        write_json(stage / "blender_baseline.json", self.baseline_record(manifest, conditions, alignment, problems))

    @staticmethod
    def baseline_record(manifest, conditions, alignment, problems, **extra):
        primary = f"spp{PRIMARY_SPP}_oidn"
        keys = ("steady_ms_per_frame", "wall_ms_per_frame", "psnr_db", "ssim", "rel_mse", "temporal_flicker")
        return {
            "schema": BASELINE_SCHEMA,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "scene_sha256": manifest["scene_sha256"],
            "golden_files": manifest["files"],
            "primary": primary,
            **{key: conditions[primary][key] for key in keys},
            "TIMING_VALID": not problems,  # false: locked with --allow-contended or scored again, not official
            "timing_problems": problems,
            "definitions": {
                "steady_ms_per_frame": "mean render call of frames 1..7 (sync + path trace + denoise)",
                "wall_ms_per_frame": "whole process, including startup and file output, divided by 8",
            },
            **extra,
            "conditions": conditions,
            "alignment": alignment,
        }

    def rescore(self):
        """Scores the saved Cycles frames again, after the metrics have changed. Renders nothing and
        leaves the golden and the frames as they are. Timings are carried over from the old baseline,
        whatever harness measured them, so they are never official."""
        path, kept = self.dir / "blender_baseline.json", self.dir / "blender_baseline.before-rescore.json"
        if not path.is_file():
            raise BenchError("there is no baseline to score again: --lock first")
        old = read_json(path)
        manifest, golden, golden_still = self.load_golden()
        if (old["golden_files"], old["scene_sha256"]) != (manifest["files"], manifest["scene_sha256"]):
            raise BenchError("the baseline was measured against another golden: --lock --force")
        size = manifest["width"], manifest["height"]
        exposure = read_json(self.dir / "golden" / "scene.json")["exposure_ev"]
        carried = ("spp", "denoise", "steady_ms_per_frame", "wall_ms_per_frame", "warmup_frame_ms", "frame_ms",
                   "contention", "blender_version", "devices")
        conditions, notes = {}, []
        for name, measured in old["conditions"].items():
            print(f"scoring the saved frames of {name}", flush=True)
            directory = self.dir / "blender" / name
            conditions[name] = {**{key: measured[key] for key in carried},
                                **self.score_condition(directory, golden, golden_still, exposure, size)}
            result = read_json(directory / "result.json") if (directory / "result.json").is_file() else {}
            if "max_bounces" in result and "cycles_max_bounces" not in result:
                notes.append(f"{name}: rendered with {result['max_bounces']} Cycles bounces, one more than the "
                             f"golden's {result['max_bounces']} scattering events allow")
        alignment = self.check_alignment(self.dir / "blender" / "alignment", old["alignment"][0]["spp"], golden,
                                         exposure, size)
        problems = [*old.get("timing_problems", []), "timings carried over from an earlier measurement"]
        with staging(self.dir) as stage:
            write_json(stage / "new.json", self.baseline_record(manifest, conditions, alignment, problems, notes=notes))
            moves = [(stage / "new.json", path)]
            if not kept.exists():
                shutil.copy2(path, stage / "old.json")
                moves.append((stage / "old.json", kept))
            publish(moves)
        for note in notes:
            print(f"  note: {note}")
        print(f"scored again; the first baseline is kept as {kept.name}")

    # --- one run under test ----------------------------------------------------------------------

    def run(self):
        args = self.args
        target = self.run_dir()
        if not 0 <= args.seed <= GOLDEN_SEED - FRAMES:
            raise BenchError(f"--seed must be in [0, {GOLDEN_SEED - FRAMES}] to stay apart from the golden")
        baseline_path = self.dir / "blender_baseline.json"
        if not baseline_path.is_file():
            raise BenchError("no Blender baseline: run scripts/bench_vs_blender.py --lock first")
        baseline = read_json(baseline_path)
        if baseline.get("schema") != BASELINE_SCHEMA:
            raise BenchError("the locked baseline is from an older harness: --lock --rescore keeps its frames, "
                             "--lock --force measures again")
        manifest, golden, _ = self.load_golden()
        if (baseline["golden_files"], baseline["scene_sha256"]) != (manifest["files"], manifest["scene_sha256"]):
            raise BenchError("the baseline was measured against another golden: --lock --force")

        with staging(target.parent) as stage:
            out = stage / "run"
            out.mkdir()
            record, metrics, gates, frames, exposure = self.measure(out, manifest, golden, baseline)
            publish([(out, target)])
        # The history entry comes first: nothing cosmetic may lose a measurement.
        with open(self.dir / "history.jsonl", "a") as history:
            history.write(json.dumps(json_value(record), allow_nan=False) + "\n")
        reference = baseline["conditions"][baseline["primary"]]
        report(record, reference, gates)
        sheet = self.dir / f"compare_{args.label}.jpg"
        k = int(np.argmin([f["psnr_db"] for f in metrics["per_frame"]]))  # the worst frame of the run
        cycles = sora_image.load_hdr(self.dir / "blender" / baseline["primary"] / f"frame_{k:04d}.bin",
                                     manifest["width"], manifest["height"])
        compare_sheet(sheet, k, golden[k], cycles, frames[k], exposure, reference, record, metrics["per_frame"][k])
        print(f"sheet: {os.path.relpath(sheet)}")
        return 0 if record["QUALITY_PASS"] else 1

    def measure(self, out, manifest, golden, baseline):
        """Renders and scores one run into `out`."""
        args = self.args
        width, height = manifest["width"], manifest["height"]
        if self.export_scene(out / "scene.json", width, height) != manifest["scene_sha256"]:
            raise BenchError("the exported scene differs from the golden's: --lock --force-golden")
        exposure = read_json(out / "scene.json")["exposure_ev"]

        # Exit code 3 is a finished render with invalid samples: a quality failure, not a broken run.
        wall_ms, shared, exit_code = timed(
            self.cli_command(width, height, "--frames", FRAMES, "--spp", args.spp, "--seed", args.seed,
                             "--out-hdr", out / "frame.bin", "--out", out / "frame.png",
                             "--diagnostics-json", out / "diagnostics.json", "--mode", args.mode, *args.cli_args),
            "sora-cli", accept=(0, 3))
        diagnostics = read_json(out / "diagnostics.json")
        frames = [sora_image.load_hdr(out / f"frame_{k:04d}.bin", width, height) for k in range(FRAMES)]
        self.check_display_matches(out, frames, exposure)

        metrics = score(frames, golden, exposure)
        for name, key in (("sample_nan_count", "nan_count"), ("sample_inf_count", "inf_count"),
                          ("time_mismatch_count", "time_mismatch_count")):
            metrics[name] = sum(f[key] for f in diagnostics["frames"])
        reference = baseline["conditions"][baseline["primary"]]
        gates = quality_gates(metrics, reference)
        # An exit code 3 that the counters do not explain still fails.
        gates["renderer_exit_code"] = at_most(exit_code, 0)
        passed = all(g[0] for g in gates.values())

        frame_ms = frame_times(diagnostics)
        steady = float(np.mean(frame_ms[1:]))
        problems = timing_problems(shared, frame_ms) + [f"baseline: {p}" for p in baseline["timing_problems"]]
        timing_valid = not problems and baseline["TIMING_VALID"]
        speedup = reference["steady_ms_per_frame"] / steady
        record = {
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "label": args.label,
            "git": git_revision(),
            "mode": args.mode,
            "cli_args": args.cli_args,
            "spp": args.spp,
            "seed": args.seed,
            "resolution": [width, height],
            "steady_ms_per_frame": steady,
            "fastest_frame_ms": min(frame_ms[1:]),
            "warmup_frame_ms": frame_ms[0],
            "wall_ms_per_frame": wall_ms / FRAMES,
            **steady_parts(diagnostics["frames"]),
            "speedup_vs_blender": speedup if passed and timing_valid else None,
            "raw_speedup_unverified": None if passed and timing_valid else speedup,
            "baseline": baseline["primary"],
            "contention": shared,
            "timing_problems": problems,
            "exit_code": exit_code,
            **{k: v for k, v in metrics.items() if k not in BULKY},
            "gates": {name: bool(g[0]) for name, g in gates.items()},
            "QUALITY_PASS": bool(passed),
            "TIMING_VALID": bool(timing_valid),
        }
        write_json(out / "result.json", {**record, **{k: metrics[k] for k in BULKY}, "frame_ms": frame_ms})
        return record, metrics, gates, frames, exposure

    def check_display_matches(self, out, frames, exposure):
        """The PNG a user sees and the HDR being scored must be the same image."""
        from PIL import Image

        for k, frame in enumerate(frames):
            if not np.isfinite(frame).all():
                continue  # NaN has no defined display value; the gates reject the frame
            png = np.asarray(Image.open(out / f"frame_{k:04d}.png").convert("RGB"), np.int16)
            expected = sora_image.to_u8(sora_image.tonemap_agx(frame, exposure)).astype(np.int16)
            if png.shape != expected.shape or np.abs(png - expected).max() > 1:
                raise BenchError(f"frame {k}: sora-cli's PNG is not the AgX transform of its HDR output")


def steady_parts(frames):
    """Means over the frames after the first: time per part, and samples actually taken per pixel."""
    def mean(key):
        return float(np.mean([f[key] for f in frames[1:]]))

    parts = {"breakdown_ms": {key: mean(key) for key in BREAKDOWN if all(key in f for f in frames)}}
    if all("mean_spp" in f for f in frames):
        parts.update(mean_spp=mean("mean_spp"), first_frame_spp=frames[0]["mean_spp"])
    return parts


def git_revision():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")


def heatmap(display, reference):
    """Luma error times ten: black, red, yellow, white."""
    e = np.clip(np.abs(sora_image.luma(display) - sora_image.luma(reference)) * 10.0, 0.0, 1.0)
    return np.stack([np.clip(e * 3.0, 0, 1), np.clip(e * 3.0 - 1.0, 0, 1), np.clip(e * 3.0 - 2.0, 0, 1)], axis=-1)


def compare_sheet(path, k, golden, blender, sora, exposure, baseline, record, sora_frame):
    """Frame `k` of the golden, of Cycles and of the run, and the error of the run."""
    from PIL import Image, ImageDraw, ImageFont

    shown = [sora_image.tonemap_agx(x, exposure) for x in (golden, blender, sora)]
    blender_frame = baseline["per_frame"][k]
    note = "" if record["TIMING_VALID"] else " (unverified)"
    mode = " fast mode" if record["mode"] == "fast" else ""
    panels = [
        (f"Golden reference (sora-render, frame {k}, the worst one of the run)", shown[0]),
        (f"Blender Cycles {baseline['spp']} spp + OIDN  PSNR {blender_frame['psnr_db']:.2f} dB  "
         f"{baseline['steady_ms_per_frame']:.0f} ms{note}", shown[1]),
        (f"sora-render{mode} {record['spp']} spp  PSNR {sora_frame['psnr_db']:.2f} dB  "
         f"{record['steady_ms_per_frame']:.0f} ms{note}", shown[2]),
        ("sora-render error vs golden (luma x10)", heatmap(shown[2], shown[0])),
    ]
    width, height, bar = 960, 540, 34
    sheet = Image.new("RGB", (2 * width, 2 * (height + bar)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10.1 has one fixed size
        font = ImageFont.load_default()
    for i, (title, image) in enumerate(panels):
        x, y = (i % 2) * width, (i // 2) * (height + bar)
        draw.text((x + 10, y + 5), title, fill=(255, 255, 255), font=font)
        sheet.paste(Image.fromarray(sora_image.to_u8(image)).resize((width, height), Image.LANCZOS), (x, y + bar))
    sheet.save(path, quality=92)


def report(record, baseline, gates):
    print(f"\n{'':22}{'Blender Cycles':>16}{'sora-render':>16}")
    for key, digits in (("steady_ms_per_frame", 1), ("warmup_frame_ms", 1), ("wall_ms_per_frame", 1),
                        ("psnr_db", 2), ("ssim", 4), ("rel_mse", 5), ("temporal_flicker", 5)):
        print(f"{key:22}{baseline[key]:16.{digits}f}{record[key]:16.{digits}f}")
    if record["breakdown_ms"]:
        print("\nsteady frame: " + "  ".join(f"{key} {value:.2f}" for key, value in record["breakdown_ms"].items()))
    if "mean_spp" in record:
        print(f"samples per pixel: {record['mean_spp']:.2f}, first frame {record['first_frame_spp']:.2f}")
    if record["speedup_vs_blender"] is not None:
        print(f"\nspeedup_vs_blender = {record['speedup_vs_blender']:.2f}x")
    else:
        print(f"\nspeedup_vs_blender = null (raw_speedup_unverified = {record['raw_speedup_unverified']:.2f}x)")
    for problem in record["timing_problems"]:
        print(f"  timing: {problem}")
    for name, (passed, value, limit) in gates.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {value:.5g} (limit {limit:.5g})")
    print(f"QUALITY_PASS = {str(record['QUALITY_PASS']).lower()}")
    print(f"TIMING_VALID = {str(record['TIMING_VALID']).lower()}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", action="store_true", help="build the golden and baseline if missing")
    parser.add_argument("--force", action="store_true", help="with --lock: measure the Blender baseline again")
    parser.add_argument("--force-golden", action="store_true", help="with --lock: rebuild golden and baseline")
    parser.add_argument("--rescore", action="store_true",
                        help="with --lock: keep golden and Cycles frames and only score them again")
    parser.add_argument("--allow-contended", action="store_true",
                        help="with --lock: accept a busy machine and mark the baseline as unofficial")
    parser.add_argument("--label", help="name of the run to score")
    parser.add_argument("--mode", choices=sorted(DEFAULT_SPP), default="pt", help="integrator under test, default: pt")
    parser.add_argument("--spp", type=int, help="default: 64, or 1 with --mode fast")
    parser.add_argument("--cli-args", type=shlex.split, default=[], metavar="ARGS",
                        help="more options for the run under test, as in --cli-args='--restir off'")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--bench-dir", default=ROOT / "bench")
    parser.add_argument("--cli", default=ROOT / "build" / "sora-cli")
    parser.add_argument("--blender", help="Blender executable, default: $BLENDER or PATH")
    lock = parser.add_argument_group("only used while locking")
    lock.add_argument("--width", type=int, default=1280)
    lock.add_argument("--height", type=int, default=720)
    lock.add_argument("--golden-spp", type=int, default=GOLDEN_SPP)
    lock.add_argument("--golden-still-spp", type=int, default=GOLDEN_STILL_SPP)
    lock.add_argument("--blender-spp", type=int, nargs="+", default=[64, 128])
    lock.add_argument("--alignment-spp", type=int, default=1024)
    args = parser.parse_args(argv)
    if not args.lock and args.label is None:
        parser.error("pass --lock and / or --label")
    if args.rescore and (not args.lock or args.force or args.force_golden):
        parser.error("--rescore goes with --lock, and without --force or --force-golden")
    if args.spp is None:
        args.spp = DEFAULT_SPP[args.mode]
    reserved = RESERVED_OPTIONS.intersection(a.split("=")[0] for a in args.cli_args)
    if reserved:
        parser.error(f"--cli-args must not contain {', '.join(sorted(reserved))}")
    if args.label is not None and not LABEL.fullmatch(args.label):
        parser.error("--label must start with a letter or digit and may only contain letters, digits, '.', '_' and '-'")
    if min(args.width, args.height) < sora_image.SSIM_WINDOW:
        parser.error(f"--width and --height must be at least {sora_image.SSIM_WINDOW}")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        bench = Bench(args)
        if args.rescore:
            bench.rescore()
        elif args.lock:
            bench.lock()
        return bench.run() if args.label else 0
    except BenchError as error:
        print(f"bench: {error}", file=sys.stderr)
    except Exception:  # 1 means "quality gate failed", so nothing else may exit with it
        traceback.print_exc()
    return 2


if __name__ == "__main__":
    sys.exit(main())
