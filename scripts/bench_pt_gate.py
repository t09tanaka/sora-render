#!/usr/bin/env python3
"""Quality + speed gate of the path tracer against itself, on a scene with everything in it. No Blender.

    python3 scripts/bench_pt_gate.py --lock                  # golden + baseline, once, with the build before a change
    python3 scripts/bench_pt_gate.py --label <tag>           # score the build after the change
    python3 scripts/bench_pt_gate.py --label <tag> --baseline-cli <old sora-cli> --min-speedup 1.2

The golden is a render at many samples with seeds that no run under test uses. The baseline is the build that
locked it, at the samples under test; a candidate has to be about as close to the golden as that one.
Speed is measured in separate renders that write no images, with --profile off; --baseline-cli makes the two
builds take turns, without it the candidate is compared with the time that was locked. Speed decides the exit
code only with --min-speedup.

A run with fewer samples than the baseline gets --texture-filter-spp with those of the baseline: textures are blurred
the less the more samples there are, so it would otherwise be scored on another image than the baseline was.
Options of --cli-args that begin with --texture-filter win over that: a build that does not know the option yet needs
--cli-args='--texture-filter on'.

Exit codes: 0 pass, 1 quality (or speed) gate failed, 2 the gate could not run or could not judge.
Everything is written under bench/pt_gate/<scene>/ (not tracked). Needs numpy.
"""

import argparse
import datetime
import json
import shlex
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_vs_blender as bench  # noqa: E402
import sora_image  # noqa: E402

ROOT = bench.ROOT
SCHEMA = 1  # bump when the baseline's metrics or its render settings change meaning
MAX_BOUNCES = 8
BASELINE_SEED = 1
LOCK_SPP = 16
RESERVED_OPTIONS = bench.RESERVED_OPTIONS | {"--scene-file", "--gltf", "--profile", "--batch"}
# A scene in fog at a few samples is far from the golden whatever renders it, so there is no absolute floor of
# SSIM as against Cycles, only the distance from the baseline.
SSIM_DROP = 0.015
# The bias of a band of brightness is noise when the golden has next to no pixels in it: in cinema_rain 2 of
# 230400 are darker than 0.02, and their bias goes from 0.5 to 1.8 with the seed.
MIN_BAND_SHARE = 1e-3
# A few fireflies make rel_mse of one build differ threefold between seeds (0.08 to 0.24 at 16 spp on
# cinema_rain), so its gates leave out the worst 0.1% of the pixels, which holds it within 2%. More fireflies
# that add light raise the mean, so the gates of exposure and of the bands of brightness see them; those that
# only spread the same light more unevenly are left to the loose limit on the plain value.
TRIM_SHARE = 1e-3
REL_MSE_FACTOR = 5.0  # of the baseline's plain rel_mse; seeds alone reached 2.9


def band_shares(reference):
    """Share of the golden's pixels in each of bench.BANDS."""
    luma = np.stack([sora_image.luma(frame) for frame in reference])
    return [float(((luma >= low) & (luma < high)).mean()) for low, high in zip(bench.BANDS, bench.BANDS[1:])]


def trimmed_rel_mse(images, reference):
    """rel_mse of each frame without its worst pixels."""
    values = []
    for image, truth in zip(images, reference):
        x, r = image.astype(np.float64), truth.astype(np.float64)
        errors = ((x - r) ** 2 / (r ** 2 + 1e-2)).mean(axis=-1).ravel()  # as sora_image.rel_mse
        kept = errors.size - int(errors.size * TRIM_SHARE)
        values.append(float(np.partition(errors, kept - 1)[:kept].mean()))  # NaN sorts last: the counters see it
    return values


def score(images, reference, exposure):
    trimmed = trimmed_rel_mse(images, reference)
    return {**bench.score(images, reference, exposure),
            "trimmed_rel_mse": float(np.mean(trimmed)), "worst_frame_trimmed_rel_mse": float(np.max(trimmed))}


def gates_of(metrics, baseline, shares):
    gates = bench.quality_gates(metrics, baseline)
    excess = np.subtract(metrics["band_bias_max"], baseline["band_bias_max"])
    counted = [e for e, share in zip(excess, shares) if share >= MIN_BAND_SHARE]
    gates["band_bias_excess"] = bench.at_most(float(np.max(counted)), 0.02)  # keeps NaN
    del gates["worst_frame_rel_mse"]
    gates["rel_mse"] = bench.at_most(metrics["rel_mse"], baseline["rel_mse"] * REL_MSE_FACTOR)
    gates["trimmed_rel_mse"] = bench.at_most(metrics["trimmed_rel_mse"], baseline["trimmed_rel_mse"] * 1.25)
    gates["worst_frame_trimmed_rel_mse"] = bench.at_most(metrics["worst_frame_trimmed_rel_mse"],
                                                         baseline["worst_frame_trimmed_rel_mse"] * 1.5)
    gates["ssim"] = bench.at_least(metrics["ssim"], baseline["ssim"] - SSIM_DROP)
    return gates


class Gate:
    def __init__(self, args):
        self.args = args
        self.cli = self.binary(args.cli)
        name = args.scene if args.scene_file is None else Path(args.scene_file).stem
        if not bench.LABEL.fullmatch(name):
            raise bench.BenchError(f"unsafe scene name: {name!r}")
        self.dir = Path(args.bench_dir).resolve() / "pt_gate" / name
        self.scene = ["--scene", args.scene] if args.scene_file is None else \
            ["--scene-file", Path(args.scene_file).resolve()]

    @staticmethod
    def binary(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise bench.BenchError(f"{path} is not built: cmake --build build -j")
        return path

    def command(self, cli, size, *extra):
        return [cli, *self.scene, "--backend", "metal", "--width", size[0], "--height", size[1],
                "--max-bounces", MAX_BOUNCES, *extra]

    def scene_hash(self):
        """Built-in scenes are in the binary, so only the metrics can tell that one of them changed. The files
        that a scene file refers to are not looked at."""
        return None if self.args.scene_file is None else bench.sha256(self.args.scene_file)

    def render(self, out, size, frames, spp, seed, extra=()):
        """HDR images of a sequence; returns (frames, counters of the renderer, exposure, its exit code)."""
        _, _, exit_code = bench.timed(
            self.command(self.cli, size, "--frames", frames, "--spp", spp, "--seed", seed, "--profile", "off",
                         "--out-hdr", out / "frame.bin", "--diagnostics-json", out / "diagnostics.json", *extra),
            "sora-cli", accept=(0, 3))
        diagnostics = bench.read_json(out / "diagnostics.json")
        images = [sora_image.load_hdr(out / f"frame_{k:04d}.bin", *size) for k in range(frames)]
        counters = {name: sum(f[key] for f in diagnostics["frames"]) for name, key in
                    (("sample_nan_count", "nan_count"), ("sample_inf_count", "inf_count"),
                     ("time_mismatch_count", "time_mismatch_count"))}
        return images, counters, diagnostics["frames"][0]["exposure_ev"], exit_code

    def time_once(self, scratch, cli, size, frames, spp, cli_args):
        """One timing render, no images: (frame times, reasons not to trust them)."""
        report = scratch / "timing.json"
        _, shared, _ = bench.timed(
            self.command(cli, size, "--frames", frames, "--spp", spp, "--seed", self.args.seed, "--profile", "off",
                         "--diagnostics-json", report, *cli_args), "sora-cli timing", accept=(0, 3))
        frame_ms = bench.frame_times(bench.read_json(report))
        return frame_ms, bench.timing_problems(shared, frame_ms)

    def time_rounds(self, scratch, builds, size, frames, spp):
        """`builds` is {name: (cli, cli_args)}; they take turns, in the opposite order every other round."""
        times = {name: [] for name in builds}
        problems = []
        for round_ in range(self.args.rounds):
            for name in list(builds)[::1 if round_ % 2 == 0 else -1]:
                cli, cli_args = builds[name]
                frame_ms, unsteady = self.time_once(scratch, cli, size, frames, spp, cli_args)
                times[name].append(float(np.mean(frame_ms[1:])))
                problems += [f"{name}, round {round_}: {p}" for p in unsteady]
        return times, problems

    # --- locking ---------------------------------------------------------------------------------

    def lock(self):
        args = self.args
        golden = self.dir / "golden"
        if (self.dir / "baseline.json").is_file() and not args.force:
            print(f"{self.dir} is already locked (--force locks it again)")
            return
        spp = args.spp or LOCK_SPP
        size, frames = (args.width, args.height), args.frames
        with bench.staging(self.dir) as stage:
            (stage / "golden").mkdir()
            (stage / "run").mkdir()
            print(f"golden: {frames} frames at {args.golden_spp} spp", flush=True)
            reference, counters, exposure, exit_code = self.render(
                stage / "golden", size, frames, args.golden_spp, bench.GOLDEN_SEED)
            if exit_code or any(counters.values()):
                raise bench.BenchError(f"the golden has invalid samples: {counters}")
            print(f"baseline: {spp} spp", flush=True)
            images, counters, _, exit_code = self.render(stage / "run", size, frames, spp, BASELINE_SEED)
            metrics = {**score(images, reference, exposure), **counters}
            if exit_code or any(counters.values()):
                raise bench.BenchError(f"the baseline has invalid samples: {counters}")
            times, problems = self.time_rounds(stage, {"baseline": (self.cli, [])}, size, frames, spp)
            bench.write_json(stage / "golden" / "manifest.json", {
                "schema": SCHEMA, "width": args.width, "height": args.height, "frames": frames,
                "spp": args.golden_spp, "seed": bench.GOLDEN_SEED, "scene_sha256": self.scene_hash(), "exposure_ev": exposure,
                "git": bench.git_revision(), "sora_cli_sha256": bench.sha256(self.cli),
                "files": {p.name: bench.sha256(p) for p in sorted((stage / "golden").glob("*.bin"))}})
            manifest = bench.read_json(stage / "golden" / "manifest.json")
            bench.write_json(stage / "baseline.json", {
                "schema": SCHEMA, "golden_files": manifest["files"], "spp": spp, "seed": BASELINE_SEED,
                "git": bench.git_revision(), "sora_cli_sha256": bench.sha256(self.cli),
                "steady_ms_per_frame": float(np.median(times["baseline"])), "timing_problems": problems,
                "TIMING_VALID": not problems, **metrics})
            bench.publish([(stage / "golden", golden), (stage / "baseline.json", self.dir / "baseline.json")])
        print(f"locked: {self.dir}")

    def load(self):
        golden, path = self.dir / "golden", self.dir / "baseline.json"
        if not (golden / "manifest.json").is_file() or not path.is_file():
            raise bench.BenchError("nothing is locked for this scene: run scripts/bench_pt_gate.py --lock first")
        manifest, baseline = bench.read_json(golden / "manifest.json"), bench.read_json(path)
        if (manifest["schema"], baseline["schema"]) != (SCHEMA, SCHEMA):
            raise bench.BenchError("locked by another version of the harness: --lock --force")
        if manifest["scene_sha256"] != self.scene_hash():
            raise bench.BenchError("the scene file differs from the golden's: --lock --force")
        for name, digest in manifest["files"].items():
            if not (golden / name).is_file() or bench.sha256(golden / name) != digest:
                raise bench.BenchError(f"golden/{name} changed since it was locked")
        if baseline["golden_files"] != manifest["files"]:
            raise bench.BenchError("the baseline was measured against another golden: --lock --force")
        size = manifest["width"], manifest["height"]
        reference = [sora_image.load_hdr(golden / f"frame_{k:04d}.bin", *size) for k in range(manifest["frames"])]
        return manifest, baseline, reference

    # --- a candidate -----------------------------------------------------------------------------

    def run(self):
        args = self.args
        runs = (self.dir / "runs").resolve()
        target = runs / args.label
        if target.resolve().parent != runs:
            raise bench.BenchError(f"unsafe --label: {args.label!r}")
        manifest, baseline, reference = self.load()
        size, frames = (manifest["width"], manifest["height"]), manifest["frames"]
        spp = args.spp or baseline["spp"]
        if spp > baseline["spp"]:  # more samples would hide a build that does worse with each
            raise bench.BenchError(f"--spp {spp} is more than the baseline's {baseline['spp']}: --lock --force --spp")
        if not 0 <= args.seed <= bench.GOLDEN_SEED - frames:
            raise bench.BenchError(
                f"--seed must be in [0, {bench.GOLDEN_SEED - frames}] to stay apart from the golden")
        cli_args = list(args.cli_args)
        if spp != baseline["spp"] and not any(a.startswith("--texture-filter") for a in cli_args):
            cli_args += ["--texture-filter-spp", str(baseline["spp"])]
        builds = {"candidate": (self.cli, cli_args)}
        if args.baseline_cli:
            builds["baseline"] = (self.binary(args.baseline_cli), args.baseline_cli_args)
        with bench.staging(runs) as stage:
            out = stage / "run"
            out.mkdir()
            images, counters, exposure, exit_code = self.render(out, size, frames, spp, args.seed, cli_args)
            if exposure != manifest["exposure_ev"]:
                raise bench.BenchError(f"exposure_ev is {exposure}, the golden's {manifest['exposure_ev']}: --lock --force")
            metrics = {**score(images, reference, exposure), **counters}
            gates = gates_of(metrics, baseline, band_shares(reference))
            gates["renderer_exit_code"] = bench.at_most(exit_code, 0)
            passed = all(g[0] for g in gates.values())

            times, problems = self.time_rounds(stage, builds, size, frames, spp)
            steady = float(np.median(times["candidate"]))
            if args.baseline_cli:
                against = float(np.median(times["baseline"]))
            else:
                against = baseline["steady_ms_per_frame"]
                problems += [f"locked baseline: {p}" for p in baseline["timing_problems"]]
            timing_valid = not problems
            speedup = against / steady
            judged = timing_valid or args.allow_contended
            if args.min_speedup is not None and judged:
                gates["speedup"] = bench.at_least(speedup, args.min_speedup)
            record = {
                "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "label": args.label, "git": bench.git_revision(), "cli_args": cli_args,
                "spp": spp, "seed": args.seed, "resolution": list(size), "frames": frames,
                "steady_ms_per_frame": steady, "compared_with_ms": against,
                "compared_with": "--baseline-cli, in turns" if args.baseline_cli else "locked baseline",
                "round_ms": times,
                "speedup": speedup if passed and timing_valid else None,
                "raw_speedup_unverified": None if passed and timing_valid else speedup,
                "timing_problems": problems, "exit_code": exit_code,
                **{k: v for k, v in metrics.items() if k not in bench.BULKY},
                "gates": {name: bool(g[0]) for name, g in gates.items()},
                "gate_values": {name: [g[1], g[2]] for name, g in gates.items()},
                "QUALITY_PASS": bool(passed), "TIMING_VALID": bool(timing_valid),
            }
            bench.write_json(out / "result.json", {**record, **{k: metrics[k] for k in bench.BULKY}})
            bench.publish([(out, target)])
        with open(self.dir / "history.jsonl", "a") as history:
            history.write(json.dumps(bench.json_value(record), allow_nan=False) + "\n")
        report(record, baseline, gates)
        if not all(g[0] for g in gates.values()):
            return 1
        if args.min_speedup is not None and not judged:
            raise bench.BenchError("--min-speedup cannot be judged on this timing (--allow-contended judges it)")
        return 0


def report(record, baseline, gates):
    print(f"\n{'':22}{'baseline':>16}{'candidate':>16}")
    for key, digits in (("psnr_db", 2), ("worst_frame_psnr_db", 2), ("ssim", 4), ("rel_mse", 5), ("trimmed_rel_mse", 5),
                        ("worst_tile_psnr_db", 2), ("temporal_flicker", 5)):
        print(f"{key:22}{baseline[key]:16.{digits}f}{record[key]:16.{digits}f}")
    print(f"{'ms per frame':22}{record['compared_with_ms']:16.1f}{record['steady_ms_per_frame']:16.1f}"
          f"  ({record['compared_with']})")
    if record["speedup"] is not None:
        print(f"\nspeedup = {record['speedup']:.2f}x")
    else:
        print(f"\nspeedup = null (raw_speedup_unverified = {record['raw_speedup_unverified']:.2f}x)")
    for problem in record["timing_problems"]:
        print(f"  timing: {problem}")
    for name, (passed, value, limit) in gates.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {value:.5g} (limit {limit:.5g})")
    print(f"QUALITY_PASS = {str(record['QUALITY_PASS']).lower()}")
    print(f"TIMING_VALID = {str(record['TIMING_VALID']).lower()}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", action="store_true", help="render the golden and the baseline if missing")
    parser.add_argument("--force", action="store_true", help="with --lock: render them again")
    parser.add_argument("--label", help="name of the run to score")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--scene", default="cinema_rain", help="built-in scene, default: cinema_rain")
    scene.add_argument("--scene-file", help="a scene file instead")
    parser.add_argument("--spp", type=int, help="samples under test; default: 16 when locking, then the locked ones")
    parser.add_argument("--seed", type=int, default=BASELINE_SEED)
    parser.add_argument("--cli", default=ROOT / "build" / "sora-cli", help="the build under test")
    parser.add_argument("--cli-args", type=shlex.split, default=[], metavar="ARGS",
                        help="more options for the candidate, as in --cli-args='--manifold-nee off'")
    parser.add_argument("--baseline-cli", help="another build that takes turns with the candidate when timing")
    parser.add_argument("--baseline-cli-args", type=shlex.split, default=[], metavar="ARGS")
    parser.add_argument("--rounds", type=int, default=3, help="timing renders per build, default: 3")
    parser.add_argument("--min-speedup", type=float, help="also fail when the candidate is not this much faster")
    parser.add_argument("--allow-contended", action="store_true", help="judge --min-speedup on a busy machine too")
    parser.add_argument("--bench-dir", default=ROOT / "bench")
    lock = parser.add_argument_group("only used while locking")
    lock.add_argument("--width", type=int, default=360)
    lock.add_argument("--height", type=int, default=640)
    lock.add_argument("--frames", type=int, default=8)
    lock.add_argument("--golden-spp", type=int, default=1024)
    args = parser.parse_args(argv)
    if not args.lock and args.label is None:
        parser.error("pass --lock and / or --label")
    if args.spp is not None and args.spp < 1 or args.rounds < 1:
        parser.error("--spp and --rounds must be at least 1")
    if args.frames < 2:
        parser.error("--frames must be at least 2: the first one is a warm-up and flicker needs two")
    reserved = RESERVED_OPTIONS.intersection(
        a.split("=")[0] for a in args.cli_args + args.baseline_cli_args)
    if reserved:
        parser.error(f"--cli-args must not contain {', '.join(sorted(reserved))}")
    if args.baseline_cli_args and not args.baseline_cli:
        parser.error("--baseline-cli-args needs --baseline-cli")
    if args.label is not None and not bench.LABEL.fullmatch(args.label):
        parser.error("--label must start with a letter or digit and may only contain letters, digits, '.', '_' and '-'")
    if min(args.width, args.height) < sora_image.SSIM_WINDOW:
        parser.error(f"--width and --height must be at least {sora_image.SSIM_WINDOW}")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        gate = Gate(args)
        if args.lock:
            gate.lock()
        return gate.run() if args.label else 0
    except bench.BenchError as error:
        print(f"bench: {error}", file=sys.stderr)
    except Exception:  # 1 means "gate failed", so nothing else may exit with it
        traceback.print_exc()
    return 2


if __name__ == "__main__":
    sys.exit(main())
