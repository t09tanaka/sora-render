"""What sora-cli makes of cameras and shutters: whole frames, from the command line to the image."""

import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

CLI = Path(os.environ.get("SORA_CLI", Path(__file__).resolve().parent.parent / "build" / "sora-cli"))
MACOS = sys.platform == "darwin"  # elsewhere the default backend is cuda, which can do less
EVERYTHING = () if MACOS else ("--backend", "cpu")  # a backend that has all that --mode pt can do


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class Shutter(unittest.TestCase):
    size = "--width", "48", "--height", "27", "--spp", "32", "--max-bounces", "1"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def render(self, *args):
        """The linear image, as floats."""
        out = self.dir / "image.bin"
        run = subprocess.run([CLI, *EVERYTHING, *self.size, *args, "--out-hdr", out], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return struct.unpack(f"<{48 * 27 * 3}f", out.read_bytes())

    def apart(self, a, b):
        """Mean absolute difference as a share of the mean."""
        return sum(abs(x - y) for x, y in zip(a, b)) / sum(b)

    def gltf(self, times, positions, interpolation):
        """A plate, and a camera that an animation moves."""
        chunks = [struct.pack("<9f", -1, -1, 0, 1, -1, 0, 0, 1, 0), struct.pack(f"<{len(times)}f", *times),
                  struct.pack(f"<{3 * len(times)}f", *sum(positions, ()))]
        views = [{"buffer": 0, "byteOffset": sum(map(len, chunks[:i])), "byteLength": len(c)} for i, c in enumerate(chunks)]
        path = self.dir / "scene.gltf"
        path.write_text(json.dumps({
            "asset": {"version": "2.0"}, "bufferViews": views,
            "buffers": [{"byteLength": sum(map(len, chunks)),
                         "uri": "data:;base64," + base64.b64encode(b"".join(chunks)).decode()}],
            "accessors": [{"bufferView": i, "componentType": 5126, "count": n, "type": kind}
                          for i, (n, kind) in enumerate(((3, "VEC3"), (len(times), "SCALAR"), (len(times), "VEC3")))],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.05, 0.05, 1], "metallicFactor": 0}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
            "cameras": [{"type": "perspective", "perspective": {"yfov": 0.6, "znear": 0.1}}],
            "nodes": [{"mesh": 0}, {"camera": 0, "translation": list(positions[0])}],
            "animations": [{"samplers": [{"input": 1, "output": 2, "interpolation": interpolation}],
                            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]}]}))
        return "--gltf", str(path)

    def test_cuts_between_shots(self):
        """The camera jumps, as from one shot to the next, while the shutter is closed, or while it is open."""
        far, near = (0.0, 0.0, 9.0), (0.5, 0.0, 3.0)
        still = {p: self.render(*self.gltf((0.0, 1.0), (p, p), "LINEAR"), "--frame", "0") for p in (far, near)}
        self.assertGreater(self.apart(still[far], still[near]), 0.1)
        for share in (0.5, 0.75, 1.0):  # of the frame; the shutter closes after half of it
            scene = self.gltf((0.0, share / 24), (far, near), "STEP")
            self.assertTrue(self.render(*scene, "--frame", "0", "--shutter-angle", "180") == still[far], share)
        scene = self.gltf((0.0, 1 / 24), (far, near), "STEP")
        self.assertLess(self.apart(self.render(*scene, "--frame", "1", "--shutter-angle", "180", "--seed", "0"), still[near]), 1e-6)
        scene = self.gltf((0.0, 0.25 / 24), (far, near), "STEP")
        both = [(a + b) / 2 for a, b in zip(still[far], still[near])]
        self.assertLess(self.apart(self.render(*scene, "--frame", "0", "--shutter-angle", "180", "--spp", "512"), both), 0.05)

    def test_the_camera_moves_as_far_as_the_shutter_lets_it(self):
        """Its speed changes when the shutter closes: what comes after must not show."""
        path = (0.0, 0.0, 6.0), (0.3, 0.0, 6.0), (0.3, 0.0, 1.5)
        steady = (0.0, 0.0, 6.0), (0.3, 0.0, 6.0), (0.6, 0.0, 6.0)
        args = "--frame", "0", "--shutter-angle", "180"
        images = [self.render(*self.gltf((0.0, 0.5 / 24, 1 / 24), p, "LINEAR"), *args) for p in (path, steady)]
        self.assertLess(self.apart(*images), 1e-5)

    def scene_file(self, camera):
        path = self.dir / "scene.json"
        path.write_text(json.dumps({
            "camera": {"position": [0, 0, 6], "target": [0, 0, 0], **camera}, "environment": [0.5, 0.5, 0.5],
            "materials": {"dark": {"base_color": 0.05}}, "meshes": {"box": {"primitive": "box"}},
            "instances": [{"mesh": "box", "material": "dark"}]}))
        return "--scene-file", str(path), *EVERYTHING

    def test_frames_per_second(self):
        """Frame k is seen k / fps after the start; a shot file wins over the flag."""
        moving = self.gltf((0.0, 1.0), ((0.0, 0.0, 9.0), (0.5, 0.0, 3.0)), "LINEAR")
        shot = self.dir / "shot.json"

        def at(time):
            shot.write_text(json.dumps({"time": time, "seed": 13}))  # as frame 12 has it
            return self.render(*moving, "--shot-json", shot)
        at_24, at_30 = at(12 / 24), at(12 / 30)
        self.assertGreater(self.apart(at_24, at_30), 0.01)
        self.assertLess(self.apart(self.render(*moving, "--frame", "12"), at_24), 1e-5)
        self.assertLess(self.apart(self.render(*moving, "--frame", "12", "--fps", "30"), at_30), 1e-5)
        shot.write_text('{"fps": 30}')
        self.assertLess(self.apart(self.render(*moving, "--frame", "12", "--fps", "60", "--shot-json", shot), at_30), 1e-5)
        for bad in ("0", "-24", "nan", "1001", "24x"):
            self.assertEqual(subprocess.run([CLI, *moving, "--fps", bad], capture_output=True).returncode, 2, bad)
        shot.write_text('{"fps": 0}')
        self.assertNotEqual(subprocess.run([CLI, *moving, "--shot-json", shot], capture_output=True).returncode, 0)

    def test_an_instant_within_the_frame(self):
        """A shutter that opens and closes at the same time shows where the camera is then, not where it was before."""
        end = {"position_end": [2, 0, 6], "target_end": [2, 0, 0]}
        halfway = self.render(*self.scene_file({"position": [1, 0, 6], "target": [1, 0, 0]}))
        start = self.render(*self.scene_file({}))
        self.assertGreater(self.apart(start, halfway), 0.05)
        self.assertLess(self.apart(self.render(*self.scene_file({**end, "shutter_open": 0.5, "shutter_close": 0.5})), halfway), 1e-5)
        self.assertTrue(self.render(*self.scene_file(end)) == start)

    def test_exports_follow_the_shutter_that_was_asked_for(self):
        moving = self.scene_file({"position_end": [2, 0, 6], "target_end": [2, 0, 0], "shutter_angle": 180})
        out = self.dir / "export.json"
        run = subprocess.run([CLI, *moving, "--export-scene-json", out], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("motion blur", run.stderr)
        subprocess.run([CLI, *moving, "--shutter-angle", "0", "--export-scene-json", out], check=True, capture_output=True)
        exported = json.loads(out.read_text())
        subprocess.run([CLI, *self.scene_file({}), "--export-scene-json", out], check=True)
        self.assertTrue(exported == json.loads(out.read_text()))

    def test_sensors_too_small_for_single_precision(self):
        for args in (("--sensor", "1e-30"), ("--focal-length", "1e-30")):
            run = subprocess.run([CLI, "--scene", "cornell", *self.size, *args], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn("0.001", run.stderr)


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class Preflight(unittest.TestCase):
    """--strict and --dry-run, and what a scene file makes of a glTF file, frame by frame."""
    size = "--width", "48", "--height", "27", "--spp", "1"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def run_cli(self, *args, code=0, budget="4096"):
        """The exit code is checked; returns the JSON of stdout, or None, and stderr."""
        run = subprocess.run([CLI, *self.size, *map(str, args)], capture_output=True, text=True,
                             env={**os.environ, "SORA_MAX_GPU_MIB": budget})
        self.assertEqual(run.returncode, code, run.stderr)
        return json.loads(run.stdout) if run.stdout else None, run.stderr

    def scene(self, name="scene.json", **content):
        path = self.dir / name
        path.write_text(json.dumps({"meshes": {"box": {"primitive": "box"}}, "instances": [{"mesh": "box"}],
                                    "environment": [0.5, 0.5, 0.5], **content}))
        return "--scene-file", path, *EVERYTHING

    def features(self, report):
        return {d["feature"] for d in report["dropped_features"]}

    @unittest.skipUnless(MACOS, "only the metal backend has a fast mode")
    def test_strict_stops_what_the_fast_mode_leaves_out(self):
        image, report = self.dir / "image.png", self.dir / "report.json"
        coated = self.scene(materials={"brushed": {"anisotropy": 0.8}}, instances=[{"mesh": "box", "material": "brushed"}])
        refused, _ = self.run_cli("--strict", *coated, "--mode", "fast", "--out", image, "--diagnostics-json", report, code=4)
        self.assertEqual((refused["status"], refused["problems"]), ("refused", ["dropped_features"]))
        self.assertEqual(self.features(refused), {"anisotropy"})
        self.assertTrue(all(d["detail"] for d in refused["dropped_features"]))
        self.assertEqual(json.loads(report.read_text()), refused)
        self.assertFalse(image.exists())
        # By default it renders, and says the same.
        rendered, errors = self.run_cli(*coated, "--mode", "fast", "--out", image)
        self.assertEqual(rendered["dropped_features"], refused["dropped_features"])
        self.assertIn("leaves out anisotropy", errors)
        self.assertTrue(image.exists())
        # Nothing is left out here.
        for args in ((*coated, "--mode", "pt"), (*self.scene("plain.json"), "--mode", "fast")):
            self.assertEqual(self.run_cli("--strict", *args)[0]["dropped_features"], [])

    @unittest.skipUnless(MACOS, "only the metal backend has a fast mode")
    def test_every_feature_has_its_name(self):
        lamp = {"lamp": {"emission": 1, "spot": {"beam_angle_deg": 30}}}
        lit = [{"mesh": "box", "material": "lamp"}]
        moving = {"position": [0, 0, 5], "target": [0, 0, 0], "position_end": [1, 0, 5], "shutter_angle": 180}
        for expected, content, args in (
                (None, {"materials": lamp, "instances": lit}, ()),  # spots are drawn
                (None, {"sun": {"direction": [0, 1, 0]}}, ()),  # and so is the sun
                ("sun_in_fog", {"sun": {"direction": [0, 1, 0]}, "fog": {"density": 0.1, "height_falloff": 0.5}}, ()),
                (None, {"sun": {"direction": [0, 1, 0]}, "fog": {"density": 0.1}}, ()),  # through which no sun shines
                (None, {"materials": {"lamp": {"clearcoat": 1, "sheen": 1, "subsurface": 0.5, "multiscatter": 1}}, "instances": lit}, ()),
                ("anisotropy", {"materials": {"lamp": {"clearcoat": 1, "anisotropy": 0.5}}, "instances": lit}, ()),
                ("thin_subsurface", {"materials": {"lamp": {"subsurface": 0.5, "thin": 1}}, "instances": lit}, ()),
                ("rough_glass", {"materials": {"lamp": {"transmission": 1, "transmission_roughness": 0.4}}, "instances": lit}, ()),
                ("panes", {"materials": {"lamp": {"transmission": 1, "roughness": 0, "thin": 1}}, "instances": lit}, ()),
                ("motion_blur", {"camera": moving}, ()),
                (None, {"camera": moving}, ("--shutter-angle", 0)),
                (None, {"camera": {"shutter_angle": 180}}, ()),  # nothing moves
                ("motion_blur", {"camera": {"shutter_angle": 180}}, ("--handheld", 1)),
                ("lens_distortion", {}, ("--distortion", "-0.1")),
                ("depth_of_field", {"camera": {"aperture": 0.1}}, ())):
            with self.subTest(expected=expected, args=args):
                report, _ = self.run_cli("--strict", *self.scene(**content), "--mode", "fast", *args, code=4 if expected else 0)
                self.assertEqual(self.features(report), {expected} if expected else set())

    @unittest.skipUnless(MACOS, "only the metal backend estimates its memory")
    def test_memory_is_known_before_it_is_taken(self):
        report, _ = self.run_cli("--dry-run", "--scene", "cornell")
        self.assertEqual((report["status"], report["problems"], report["warnings"]), ("dry_run", [], []))
        memory = report["memory_estimate"]
        self.assertTrue(memory["fits_budget"])
        self.assertLessEqual(memory["budget_bytes"], 4096 << 20)  # a small machine allows less
        self.assertEqual(memory["total_bytes"], sum(v for k, v in memory.items() if k not in ("total_bytes", "budget_bytes", "fits_budget")))
        huge = "--scene", "cornell", "--width", 3840, "--height", 2160, "--mode", "fast"
        report, _ = self.run_cli("--dry-run", *huge)
        self.assertEqual((report["status"], report["problems"]), ("dry_run", ["memory_budget"]))
        self.assertIn("SORA_MAX_GPU_MIB", report["warnings"][0])
        self.assertEqual(self.run_cli("--strict", *huge, code=4)[0]["status"], "refused")
        self.assertEqual(self.run_cli("--strict", "--scene", "cornell", budget="8", code=4)[0]["problems"], ["memory_budget"])
        rendered, _ = self.run_cli("--strict", "--scene", "cornell", "--frames", 2)
        self.assertEqual((len(rendered["frames"]), rendered["dropped_features"]), (2, []))
        self.assertLess(abs(rendered["memory_estimate"]["total_bytes"] / rendered["frames"][1]["peak_gpu_bytes"] - 1), 0.2)
        self.assertIsNone(self.run_cli("--dry-run", "--scene", "cornell", "--backend", "cpu")[0]["memory_estimate"])

    def test_the_look_of_a_scene_file(self):
        def pixels(*args):
            self.run_cli(*args, "--out-qoi", self.dir / "image.qoi")
            return (self.dir / "image.qoi").read_bytes()
        plain = self.scene("plain.json")
        flags = "--tone-map", "film", "--film-stock", "vision_500t", "--vignette", 0.8, "--grain", 0.3
        look = {"tone_map": "film", "film_stock": "vision_500t", "vignette": 0.8, "grain": 0.3}
        styled = self.scene(look=look)
        self.assertEqual(pixels(*styled), pixels(*plain, *flags))
        self.assertNotEqual(pixels(*styled), pixels(*plain))
        self.assertEqual(pixels(*styled, "--tone-map", "agx", "--vignette", 0, "--grain", 0), pixels(*plain))  # flags win
        for bad in ({"grain": 2}, {"film_stock": "log"}, {"tone_map": "aces"}, {"glow": 1}, {"tone_map": "film", "film_stock": "x"},
                    {"tone_map": "film", "film_gamut": "awg3"}, {"tone_map": "film", "film_stock": "log", "film_gamut": "p3"}):
            self.assertIn("look.", self.run_cli(*self.scene(look=bad), code=1)[1])

    def test_standard_is_plain_srgb(self):
        """A backdrop comes out as the sRGB values that it was made from, and clips at white."""
        def shown(colour, *args):
            path = self.scene("backdrop.json", instances=[], environment=[c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                                                                          for c in colour])
            self.run_cli(*path, "--out-qoi", self.dir / "image.qoi", *args)
            data = (self.dir / "image.qoi").read_bytes()
            self.assertEqual(data[14], 0xFE)  # the first pixel, in full
            return list(data[15:18])
        pastel = [0.98, 0.8, 0.9]
        for value, expected in zip(shown(pastel, "--tone-map", "standard"), pastel):
            self.assertAlmostEqual(value, expected * 255, delta=1.01)
        self.assertEqual(shown([1.5, 0.5, 2], "--tone-map", "standard")[::2], [255, 255])
        self.assertGreater(abs(shown(pastel)[0] - 250), 5)  # AgX greys it

    def test_the_gamut_of_log(self):
        def pixels(*args):
            self.run_cli("--scene", "cornell", *args, "--out-qoi", self.dir / "image.qoi")
            return (self.dir / "image.qoi").read_bytes()
        log = "--tone-map", "film", "--film-stock", "log"
        self.assertEqual(pixels(*log, "--film-gamut", "rec709"), pixels(*log))
        self.assertNotEqual(pixels(*log, "--film-gamut", "awg3"), pixels(*log))
        for bad in (("--film-gamut", "awg3"), ("--tone-map", "film", "--film-gamut", "awg3"), (*log, "--film-gamut", "p3")):
            self.assertIn("--film-gamut", self.run_cli("--scene", "cornell", *bad, code=2)[1])

    def plate(self, name="plate \"é\""):
        """A dark plate that slides out of view within a second, and a camera that turns away from it."""
        floats = [[-1, -1, 0, 1, -1, 0, 0, 1, 0], [0, 1], [0, 0, 0, 8, 0, 0], [0, 0, 6, 0, 0, 60]]
        data = b"".join(struct.pack(f"<{len(f)}f", *f) for f in floats)
        views = [{"buffer": 0, "byteOffset": 4 * sum(map(len, floats[:i])), "byteLength": 4 * len(f)} for i, f in enumerate(floats)]
        (self.dir / "plate.gltf").write_text(json.dumps({
            "asset": {"version": "2.0"}, "bufferViews": views,
            "buffers": [{"byteLength": len(data), "uri": "data:;base64," + base64.b64encode(data).decode()}],
            "accessors": [{"bufferView": i, "componentType": 5126, "count": n, "type": kind}
                          for i, (n, kind) in enumerate(((3, "VEC3"), (2, "SCALAR"), (2, "VEC3"), (2, "VEC3")))],
            "materials": [{"name": name, "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
            "cameras": [{"type": "perspective", "perspective": {"yfov": 0.6, "znear": 0.1}}],
            "nodes": [{"mesh": 0}, {"camera": 0, "translation": [0, 0, 6]}],
            "animations": [{"samplers": [{"input": 1, "output": 2}, {"input": 1, "output": 3}],
                            "channels": [{"sampler": i, "target": {"node": i, "path": "translation"}} for i in (0, 1)]}]}))
        return name

    def light(self, *args):
        out = self.dir / "image.bin"
        report, _ = self.run_cli(*args, "--out-hdr", out)
        self.assertEqual((report["nan_count"], report["inf_count"]), (0, 0))
        return struct.unpack(f"<{48 * 27 * 3}f", out.read_bytes())

    def test_a_gltf_file_in_a_scene_file(self):
        name = self.plate()
        look = {"environment": [0.25, 0.25, 0.25], "meshes": {}, "instances": []}
        camera = {"position": [0, 0, 6], "target": [0, 0, 0], "vfov_deg": 0.6 * 180 / 3.14159265}
        both = "--spp", 16
        # The camera of the scene file stands still while the plate leaves; that of the glTF file moves away.
        fixed = self.scene("fixed.json", **look, gltf="plate.gltf", camera=camera)
        own = self.scene("own.json", **look, gltf={"path": "plate.gltf"})
        middle = 3 * (13 * 48 + 24)
        for scene in (fixed, own):
            self.assertLess(self.light(*scene, *both, "--frame", 0)[middle], 0.2)
        away = self.light(*fixed, *both, "--frame", 24)
        self.assertTrue(all(abs(v - 0.25) < 1e-6 for v in away))
        # A shutter that is open all the time shows the plate on its way: neither here nor gone.
        fast = self.light(*fixed, "--spp", 64, "--frame", 2, "--shutter-angle", 360)
        self.assertNotEqual(fast, self.light(*fixed, "--spp", 64, "--frame", 2))
        # A change of the material holds in the last frame as in the first, and while the shutter is open.
        glowing = self.scene("glowing.json", **look, camera={**camera, "position": [8, 0, 6], "target": [8, 0, 0]},
                             gltf={"path": "plate.gltf", "material_overrides": {name: {"emission": [7, 0, 0]}}})
        for args in ((), ("--shutter-angle", 180)):
            self.assertGreater(self.light(*glowing, *both, "--frame", 24, *args)[middle], 6.9)
        # Names from files are text, whatever is in them.
        report, _ = self.run_cli("--dry-run", *self.scene("typo.json", gltf="plate.gltf", materials={name + "\n": {}}))
        self.assertIn(json.dumps(name + "\n", ensure_ascii=False)[1:-5], json.dumps(report["warnings"], ensure_ascii=False))
        self.assertIn("glTF", self.run_cli(*fixed, "--export-scene-json", self.dir / "e.json", code=1)[1])


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class Sequences(unittest.TestCase):
    """--check-temporal, which has to say what scripts/temporal_qa.py says, and --batch."""

    size = "--width", "48", "--height", "27", "--spp", "4", "--max-bounces", "1"
    QA = Path(__file__).resolve().parent.parent / "scripts" / "temporal_qa.py"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def cli(self, *args, code=0):
        run = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        return run

    def script(self, directory, *args):
        run = subprocess.run([sys.executable, "-B", self.QA, directory, "--no-ffmpeg", *args], capture_output=True,
                             text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def jumping(self):
        """A camera that looks away for one frame, then holds still."""
        positions = [(0, 0, 6), (1.5, 0, 6), (0, 0, 6)]
        return Shutter.gltf(self, [0.0, 5 / 24, 6 / 24], positions, "STEP")

    def test_check_temporal_says_what_the_script_says(self):
        for extension in ("png", "qoi"):
            out = self.dir / extension
            report = json.loads(self.cli(*self.jumping(), *EVERYTHING, *self.size, "--frame-range", "2:10",
                                         "--check-temporal", "--out", out / f"f.{extension}").stdout)
            self.assertEqual(report["temporal_qa"], self.script(out))
            self.assertEqual([f["frame"] for f in report["temporal_qa"]["flicker"]], [5])

    def test_strict_fails_after_the_frames_are_written(self):
        black = self.dir / "black.json"
        black.write_text(json.dumps({"camera": {"position": [0, 0, 6], "target": [0, 0, 0]},
                                     "environment": [0, 0, 0], "meshes": {"ball": {"primitive": "sphere"}},
                                     "instances": [{"mesh": "ball"}]}))
        scene = "--scene-file", black, *EVERYTHING
        args = (*scene, *self.size, "--frames", "4", "--check-temporal", "--freeze-frames", "3")
        out = self.dir / "seq"
        report = json.loads(self.cli(*args, "--out", out / "f.png").stdout)
        self.assertEqual(report["temporal_qa"], self.script(out, "--freeze-frames", "3"))
        self.assertEqual(report["temporal_qa"]["frozen"], [{"start": 0, "end": 3, "length": 4}])
        self.cli(*args, "--strict", "--out", out / "g.png", code=4)
        self.assertEqual(len(list(out.glob("g_*.png"))), 4)

    def test_what_check_temporal_needs(self):
        self.cli("--scene", "cornell", "--check-temporal", code=2)
        self.cli("--scene", "cornell", "--frames", "3", "--freeze-frames", "3", code=2)
        self.cli("--scene", "cornell", "--frames", "3", "--check-temporal", "--freeze-frames", "1", code=2)

    def batch(self, jobs, *args, code=0):
        path = self.dir / "jobs.json"
        path.write_text(json.dumps(jobs))
        return self.cli("--batch", path, *args, code=code)

    def test_a_sequence_writes_what_single_frames_write(self):
        """Behind the renderer, a sequence of --mode pt finishes its frames on another thread. One frame does not."""
        args = (*EVERYTHING, "--scene", "cornell", "--width", "64", "--height", "36", "--spp", "4", "--handheld", "2")
        probe = subprocess.run([CLI, *args, "--denoise", "oidn"], capture_output=True, text=True)
        for denoise in ("none", "oidn") if probe.returncode == 0 else ("none",):
            flags = (*args, "--denoise", denoise)

            def outputs(directory, stem="f"):
                return ("--out", directory / f"{stem}.png", "--out-hdr", directory / f"{stem}.bin")

            together, alone = self.dir / f"{denoise}-together", self.dir / f"{denoise}-alone"
            report = json.loads(self.cli(*flags, "--frames", "5", "--check-temporal", *outputs(together)).stdout)
            self.assertEqual(report["temporal_qa"], self.script(together))
            self.assertEqual(len(report["frames"]), 5)
            for k, frame in enumerate(report["frames"]):
                single = json.loads(self.cli(*flags, "--frame", str(k), *outputs(alone, f"f_{k:04d}")).stdout)
                for kind in ("png", "bin"):
                    name = f"f_{k:04d}.{kind}"
                    self.assertEqual((together / name).read_bytes(), (alone / name).read_bytes(), (denoise, name))
                self.assertEqual(frame["mean_luminance"], single["mean_luminance"])
                if denoise == "oidn":
                    self.assertGreater(frame["denoise_ms"], 0)
                    self.assertGreaterEqual(frame["render_ms"],
                                            frame["trace_ms"] + frame["denoise_ms"] + frame["post_ms"])

    def test_batch_renders_what_single_runs_render(self):
        # A scene with a texture, which the second job takes from the cache.
        (self.dir / "t.qoi").write_bytes(b"qoif" + struct.pack(">IIBB", 2, 2, 4, 0) + b"\xfe\xc8\x40\x20\xc2" +
                                         bytes(7) + b"\x01")
        (self.dir / "s.json").write_text(json.dumps({
            "camera": {"position": [0, 0, 4], "target": [0, 0, 0]}, "environment": [1, 1, 1],
            "textures": {"t": {"image": "t.qoi", "color_space": "srgb"}},
            "materials": {"m": {"base_color_tex": "t"}}, "meshes": {"ball": {"primitive": "sphere"}},
            "instances": [{"mesh": "ball", "material": "m"}]}))
        job = {"scene_file": "s.json", "width": 48, "height": 27, "spp": 4, "frames": 2,
               "extra_args": ["--max-bounces", "1", *EVERYTHING]}
        result = json.loads(self.batch([{**job, "out": "a/f.png"}, {**job, "out": "b/f.png"}],
                                       "--check-temporal").stdout)
        self.assertTrue(result["ok"])
        self.assertEqual([j["temporal_qa"]["frames"] for j in result["jobs"]], [2, 2])
        self.assertEqual({k: result["cache"][k] for k in ("image_hits", "image_misses", "bake_hits", "bake_misses")},
                         {"image_hits": 1, "image_misses": 1, "bake_hits": 1, "bake_misses": 1})
        self.cli("--scene-file", "s.json", *EVERYTHING, *self.size, "--frames", "2", "--out", "one/f.png")
        for name in ("f_0000.png", "f_0001.png"):
            single = (self.dir / "one" / name).read_bytes()
            self.assertEqual((self.dir / "a" / name).read_bytes(), single)
            self.assertEqual((self.dir / "b" / name).read_bytes(), single)

    def test_batch_shares_the_image_files_of_gltf(self):
        (self.dir / "t.png").write_bytes(self.png(2, 2, bytes((200, 60, 30, 40, 180, 60, 20, 40, 220, 90, 90, 90))))
        chunks = [struct.pack("<9f", -1, -1, 0, 1, -1, 0, 0, 1, 0), struct.pack("<6f", 0, 0, 1, 0, 0, 1)]
        (self.dir / "m.gltf").write_text(json.dumps({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 60, "uri": "data:;base64," + base64.b64encode(b"".join(chunks)).decode()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                            {"buffer": 0, "byteOffset": 36, "byteLength": 24}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}],
            "images": [{"uri": "t.png"}], "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
            "cameras": [{"type": "perspective", "perspective": {"yfov": 0.6, "znear": 0.1}}],
            "nodes": [{"mesh": 0}, {"camera": 0, "translation": [0, 0, 5]}]}))
        job = {"gltf": "m.gltf", "width": 48, "height": 27, "spp": 4}
        job["extra_args"] = [*EVERYTHING]
        result = json.loads(self.batch([{**job, "out": "a.png"}, {**job, "out": "b.png"}]).stdout)
        self.assertEqual((result["cache"]["image_hits"], result["cache"]["bake_hits"]), (1, 1))
        self.cli("--gltf", "m.gltf", *EVERYTHING, "--width", "48", "--height", "27", "--spp", "4", "--out", "one.png")
        single = (self.dir / "one.png").read_bytes()
        self.assertEqual((self.dir / "a.png").read_bytes(), single)
        self.assertEqual((self.dir / "b.png").read_bytes(), single)

    def test_an_unlit_gltf_file_renders(self):
        chunks = [struct.pack("<9f", -1, -1, 0, 1, -1, 0, 0, 1, 0), struct.pack("<6f", 0, 0, 1, 0, 0, 1)]
        material = {"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.4, 0.2, 1]},
                    "extensions": {"KHR_materials_unlit": {}}}
        document = {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_unlit"], "extensionsRequired": ["KHR_materials_unlit"],
            "buffers": [{"byteLength": 60, "uri": "data:;base64," + base64.b64encode(b"".join(chunks)).decode()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                            {"buffer": 0, "byteOffset": 36, "byteLength": 24}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}],
            "materials": [material],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
            "nodes": [{"mesh": 0}]}
        def render(expected):
            (self.dir / "u.gltf").write_text(json.dumps(document))
            lint = self.cli("--gltf", "u.gltf", "--lint", "--strict", *EVERYTHING, *self.size)
            self.assertNotIn("KHR_", json.dumps(json.loads(lint.stdout)["warnings"]))
            for mode in ("pt", "fast") if MACOS else ("pt",):
                self.cli("--gltf", "u.gltf", "--mode", mode, "--strict", *EVERYTHING, *self.size, "--out-hdr", "u.bin")
                image = struct.unpack(f"<{48 * 27 * 3}f", (self.dir / "u.bin").read_bytes())
                middle = image[3 * (13 * 48 + 24):][:3]  # on the triangle, lit by the uniform environment of 0.8
                for value, wanted in zip(middle, expected):
                    self.assertAlmostEqual(value, wanted, delta=2e-3, msg=f"{mode}: {middle}")

        render((0.64, 0.32, 0.16))
        (self.dir / "t.png").write_bytes(self.png(2, 2, bytes((200, 60, 30) * 4)))
        document.update(images=[{"uri": "t.png"}], textures=[{"source": 0}])
        material["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
        linear = lambda v: ((v / 255 + 0.055) / 1.055) ** 2.4
        render([0.8 * linear(v) for v in (200, 60, 30)])

    def png(self, width, height, rgb):
        chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        rows = b"".join(b"\0" + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

    def test_batch_goes_on_after_a_job_that_fails(self):
        small = {"scene": "cornell", "width": 16, "height": 9, "spp": 1, "extra_args": [*EVERYTHING]}
        jobs = [{**small, "scene": "no_such_scene"}, {**small, "out": "b.png"}]
        result = json.loads(self.batch(jobs, code=1).stdout)
        self.assertEqual([j["ok"] for j in result["jobs"]], [False, True])
        self.assertIn("no_such_scene", result["jobs"][0]["error"])
        self.assertTrue((self.dir / "b.png").is_file())

    def test_batch_reads_every_job_before_it_renders(self):
        good = {"scene": "cornell", "width": 16, "height": 9, "spp": 1, "out": "a.png"}
        for bad in ({**good, "frame": 1}, {**good, "extra_args": ["--help"]}, {**good, "extra_args": ["--batch", "x"]},
                    {**good, "width": "16"}, {**good, "width": -1}, {"out": "b.png"}, 7):
            self.batch([good, bad], code=2 if isinstance(bad, dict) and set(bad) != {*good, "frame"}
                       and bad.get("width") != "16" else 1)
            self.assertFalse((self.dir / "a.png").exists(), bad)
        for jobs in ([], {"jobs": [good]}):
            self.batch(jobs, code=1)
        self.batch([good], "--width", "8", code=2)


class Images(unittest.TestCase):
    size = "--scene", "cornell", "--width", "32", "--height", "18", "--spp", "2"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def run_cli(self, *args):
        return subprocess.run([CLI, *self.size, *args], capture_output=True, text=True)

    def test_exr_and_the_images_of_the_first_surface(self):
        names = "beauty.exr", "albedo.bin", "normal.exr"
        flags = "--out-exr", "--out-albedo", "--out-normal"
        args_clay = "--out-clay", str(self.dir / "clay.png")
        args = [x for flag, name in zip(flags, names) for x in (flag, str(self.dir / name))]
        run = self.run_cli(*EVERYTHING, *args, *args_clay, "--aov", "on", "--frames", "2")
        self.assertEqual(run.returncode, 0, run.stderr)
        for frame in ("0000", "0001"):
            self.assertEqual((self.dir / f"clay_{frame}.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            beauty = (self.dir / f"beauty_{frame}.exr").read_bytes()
            self.assertEqual(beauty[:4], b"\x76\x2f\x31\x01")
            for channel in (b"R\0", b"albedo.R\0", b"normal.Z\0"):
                self.assertIn(channel, beauty)
            self.assertEqual((self.dir / f"albedo_{frame}.bin").stat().st_size, 32 * 18 * 12)
            self.assertNotIn(b"albedo", (self.dir / f"normal_{frame}.exr").read_bytes())
        plain = self.run_cli("--out-exr", str(self.dir / "plain.exr"), "--denoise", "none")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertNotIn(b"albedo", (self.dir / "plain.exr").read_bytes())

    def test_clay_and_exposure_without_a_beauty_file(self):
        clay, report = self.dir / "clay.qoi", self.dir / "report.json"
        for frames in ((), ("--frames", "2")):
            run = self.run_cli("--out-clay", str(clay), "--diagnostics-json", str(report), *frames)
            self.assertEqual(run.returncode, 0, run.stderr)
            data = json.loads(report.read_text())
            for stats in data["frames"] if frames else [data]:
                for key in ("clipped_white_pct", "crushed_black_pct"):
                    self.assertTrue(0.0 <= stats[key] <= 100.0, key)
        for name in ("clay.qoi", "clay_0000.qoi", "clay_0001.qoi"):
            self.assertEqual((self.dir / name).read_bytes()[:4], b"qoif", name)
        # Ten stops more or less clip or crush most of the picture.
        for stops, key in (("10", "clipped_white_pct"), ("-20", "crushed_black_pct")):
            shot = self.dir / "shot.json"
            shot.write_text(json.dumps({"exposure_ev": float(stops)}))
            run = self.run_cli("--shot-json", str(shot), "--diagnostics-json", str(report))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertGreater(json.loads(report.read_text())[key], 50.0, stops)

    def test_what_the_images_need(self):
        for args, message in ((("--aov", "on"), "--out-exr"),
                              (("--mode", "fast", "--out-albedo", "a.bin"), "--mode pt"),
                              (("--mode", "fast", "--out-clay", "c.png"), "--mode pt"),
                              (("--mode", "fast", "--denoise", "oidn"), "--mode pt"),
                              (("--mode", "fast", "--denoise", "none"), "on or off"),
                              (("--mode", "fast", "--manifold-nee", "on"), "--mode pt"),
                              (("--manifold-nee", "maybe"), "--manifold-nee"),
                              (("--mode", "fast", "--light-tree", "off"), "--mode pt"),
                              (("--mode", "fast", "--texture-filter-spp", "16"), "--mode pt"),
                              (("--texture-filter", "off", "--texture-filter-spp", "16"), "--texture-filter off"),
                              (("--texture-filter-spp", "0"), "at least 1"),
                              (("--mode", "fast", "--adaptive", "on"), "--mode pt"),
                              (("--adaptive", "on", "--sampler", "blue-noise"), "blue-noise"),
                              (("--adaptive", "on", "--adaptive-min-spp", "0"), "at least 1"),
                              (("--adaptive-threshold", "0.05"), "need --adaptive on"),
                              (("--adaptive", "on", "--adaptive-threshold", "-1"), "--adaptive-threshold"),
                              (("--mode", "fast", "--temporal", "on"), "--mode pt"),
                              (("--temporal-first-spp", "8"), "need"),
                              (("--temporal", "on", "--temporal-first-spp", "0"), "at least 1"),
                              (("--temporal", "maybe"), "--temporal"),
                              (("--mode", "fast", "--sampler", "blue-noise"), "--mode pt"),
                              (("--sampler", "halton"), "expects pcg, sobol or blue-noise"),
                              (("--denoise", "on"), "--mode fast"),
                              (("--denoise", "sharpen"), "expects on, off, none or oidn")):
            run = self.run_cli(*args)
            self.assertEqual(run.returncode, 2, args)
            self.assertIn(message, run.stderr, args)

    def test_adaptive_sampling(self):
        report = self.dir / "adaptive.json"
        for args, least, most in (((), 16, 16), (("--adaptive", "on", "--adaptive-threshold", "0"), 16, 16),
                                  (("--adaptive", "on", "--adaptive-threshold", "0.03"), 4.1, 15.9),
                                  (("--adaptive", "on", "--adaptive-min-spp", "6", "--adaptive-threshold", "9"), 6, 6)):
            run = self.run_cli("--spp", "16", *args, "--diagnostics-json", str(report))
            self.assertEqual(run.returncode, 0, run.stderr)
            stats = json.loads(report.read_text())
            self.assertEqual(stats["spp"], 16)
            self.assertTrue(least <= stats["mean_spp"] <= most, (args, stats["mean_spp"]))
            self.assertEqual("adaptive_threshold" in stats, bool(args))

    def test_temporal_reuse(self):
        report = self.dir / "temporal.json"
        for args, first, others in (((), 4, 4), (("--temporal", "on"), 8, 4), (("--temporal", "off"), 4, 4),
                                    (("--temporal", "on", "--temporal-first-spp", "5"), 5, 4)):
            images = [self.dir / f"temporal_{k:04d}.bin" for k in range(3)]
            run = self.run_cli("--spp", "4", "--frames", "3", *args, "--out-hdr", str(self.dir / "temporal.bin"),
                               "--diagnostics-json", str(report))
            self.assertEqual(run.returncode, 0, run.stderr)
            frames = json.loads(report.read_text())["frames"]
            self.assertEqual([f["mean_spp"] for f in frames], [first, others, others], args)
            self.assertEqual([f.get("temporal", False) for f in frames], ["on" in args] * 3)
            pixels = [image.read_bytes() for image in images]
            if not args:
                plain = pixels
            self.assertEqual(pixels[1:] == plain[1:], "on" not in args)
        sheet = self.run_cli("--temporal", "on", "--contact-sheet", str(self.dir / "sheet.png"))
        self.assertEqual(sheet.returncode, 2, sheet.stderr)
        # The first frame is the whole image that it would be without the others.
        run = self.run_cli("--spp", "4", "--frames", "2", "--temporal", "on", "--adaptive", "on", "--adaptive-min-spp", "2",
                           "--adaptive-threshold", "9", "--diagnostics-json", str(report))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([f["mean_spp"] for f in json.loads(report.read_text())["frames"]], [4, 2])

    def test_samplers(self):
        images = {}
        for args in ((), ("--sampler", "sobol"), ("--sampler", "blue-noise"), ("--sampler", "pcg")):
            out = self.dir / "sampled.bin"
            run = self.run_cli(*args, "--out-hdr", str(out))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["sampler"], args[1] if args else "sobol")
            images[args] = out.read_bytes()
        self.assertEqual(images[()], images["--sampler", "sobol"])
        self.assertEqual(len(set(images.values())), 3)

    def test_oidn_runs_or_says_why_not(self):
        out = self.dir / "denoised.png"
        run = self.run_cli("--denoise", "oidn", "--out", str(out))
        if run.returncode == 0:
            self.assertTrue(out.is_file())
            report = json.loads(run.stdout)
            self.assertGreater(report["denoise_ms"], 0)
            self.assertGreaterEqual(report["render_ms"], report["trace_ms"] + report["denoise_ms"] + report["post_ms"])
            self.assertGreaterEqual(report["fixed_ms"], report["denoise_ms"] + report["post_ms"])
        else:
            self.assertEqual(run.returncode, 1)
            self.assertIn("SORA_ENABLE_OIDN", run.stderr)
            self.assertFalse(out.exists())


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class Director(unittest.TestCase):
    """The commands of an agent: spec, --preview, --contact-sheet, --lint and --check-framing."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def cli(self, *args, code=0):
        run = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        return run

    def check(self, *args, code=0):
        """The diagnostics of a run that renders nothing."""
        return json.loads(self.cli(*args, *EVERYTHING, "--dry-run", code=code).stdout)

    def scene(self, **change):
        scene = {"camera": {"position": [0, 0, 6], "target": [0, 0, 0]}, "environment": [1, 1, 1],
                 "meshes": {"ball": {"primitive": "sphere"}}, "instances": [{"mesh": "ball"}]}
        path = self.dir / "scene.json"
        path.write_text(json.dumps({**scene, **change}))
        return "--scene-file", path, *EVERYTHING

    def png_size(self, path):
        data = path.read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        return struct.unpack(">II", data[16:24])

    def test_spec(self):
        overview = self.cli("spec").stdout
        self.assertLess(len(overview), 2400)  # about 500 tokens of code and short words
        for topic in ("scene", "camera", "film", "lighting", "motion", "qa"):
            self.assertIn(topic, overview)
            self.assertTrue(self.cli("spec", topic).stdout)
        self.cli("spec", "nothing", code=2)
        self.cli("spec", "scene", "camera", code=2)

    def test_spec_example_renders(self):
        """What spec shows as a scene file is one."""
        text = self.cli("spec").stdout
        example = text[text.index('{"camera"'):text.index("recipes:")]
        path = self.dir / "example.json"
        path.write_text(example)
        report = self.check("--scene-file", path, "--lint", "--check-framing", *EVERYTHING)
        self.assertEqual(report["lint"], {"ok": True})

    def test_lint_and_framing_are_only_there_if_asked_for(self):
        report = self.check("--scene", "cornell")
        self.assertNotIn("lint", report)
        self.assertNotIn("framing", report)
        report = self.check("--scene", "cornell", "--lint", "--check-framing", "--strict")
        self.assertEqual(report["lint"], {"ok": True})
        self.assertTrue(report["framing"]["ok"])

    def test_framing_of_every_frame(self):
        report = self.check("--scene", "cornell", "--check-framing", "--frames", "3")
        self.assertEqual([f["frame"] for f in report["framing"]["frames"]], [0, 1, 2])
        report = self.check("--scene", "cornell", "--check-framing", "--safe", "0.45,0.45,0.55,0.55", "--strict", code=4)
        self.assertEqual(report["problems"], ["framing"])
        self.assertIn("left", report["framing"]["frames"][0]["clipped_edges"])
        self.check("--scene", "cornell", "--check-framing", "--min-fill", "0.9", "--strict", code=4)
        self.check("--scene", "cornell", "--check-framing", "--min-fill", "0.9")  # only says so without --strict
        for bad in ("0.5,0,0.4,1", "0,0,1", "0,0,1,1,1", "0,0,2,1"):
            self.cli("--scene", "cornell", "--check-framing", "--safe", bad, code=2)
        self.cli("--scene", "cornell", "--safe", "0,0,1,1", code=2)

    def street(self, hero=None, wall=None):
        """A ball in the middle and a building that reaches out of the picture."""
        return self.scene(meshes={"ball": {"primitive": "sphere"}, "block": {"primitive": "box"}}, instances=[
            {"mesh": "ball", "transform": {"scale": 1.5}, **(hero or {})},
            {"mesh": "block", "transform": {"translate": [6, 0, -2], "scale": [4, 8, 4]}, **(wall or {})}])

    def framing(self, *args):
        return self.check(*args, "--check-framing")["framing"]

    def test_framing_of_a_chosen_subject(self):
        guess = self.framing(*self.street())
        self.assertFalse(guess["ok"])  # the building counts as well
        self.assertEqual(self.framing(*self.street(hero={"name": "hero"}, wall={"subject": False})), guess)
        named = self.framing(*self.street(hero={"name": "hero"}), "--subject", "hero")
        self.assertTrue(named["ok"])
        self.assertEqual(self.framing(*self.street(hero={"subject": True})), named)
        # The flag wins over what the file marks.
        marked = self.street(hero={"name": "hero"}, wall={"name": "wall", "subject": True})
        self.assertFalse(self.framing(*marked)["ok"])
        self.assertEqual(self.framing(*marked, "--subject", "hero"), named)
        both = self.framing(*marked, "--subject", "hero,wall")
        self.assertEqual(both, self.framing(*marked, "--subject", "hero", "--subject", "wall"))
        self.assertEqual(both, guess)
        self.cli(*self.street(hero={"name": "hero"}), "--check-framing", "--subject", "hero", "--strict", "--dry-run",
                 *EVERYTHING)

    def test_contact_sheet_of_a_chosen_subject(self):
        out = self.dir / "sheet.png"
        sheets = []
        for chosen in ((), ("--subject", "hero")):
            self.cli(*self.street(hero={"name": "hero"}), "--contact-sheet", out, "--width", "64", "--height", "36",
                     "--spp", "1", *chosen)
            sheets.append(out.read_bytes())
        self.assertNotEqual(*sheets)  # fitted to the ball, not to the building as well

    def test_subject_errors(self):
        scene = self.street(hero={"name": "hero"})
        stderr = self.cli(*scene, "--check-framing", "--subject", "hero,Hero", "--dry-run", code=2).stderr
        self.assertIn("'Hero'", stderr)
        self.assertIn("there are: hero", stderr)
        stderr = self.cli("--scene", "cornell", "--check-framing", "--subject", "hero", "--dry-run", code=2).stderr
        self.assertIn("names none", stderr)
        self.cli(*scene, "--subject", "hero", "--dry-run", code=2)  # nothing would look at it
        for bad in ("", "hero,", ",hero"):
            self.cli(*scene, "--check-framing", "--subject", bad, "--dry-run", code=2)
        for bad in ({"subject": 1}, {"name": ""}, {"name": 3}):
            self.cli(*self.street(hero=bad), "--dry-run", code=1)

    def test_subject_by_gltf_names(self):
        data = struct.pack("<9f", -1, -1, 0, 1, -1, 0, 0, 1, 0)
        (self.dir / "two.gltf").write_text(json.dumps({
            "asset": {"version": "2.0"}, "scenes": [{"nodes": [0, 1]}],
            "buffers": [{"byteLength": len(data), "uri": "data:;base64," + base64.b64encode(data).decode()}],
            "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"name": "HeroMesh", "primitives": [{"attributes": {"POSITION": 0}}]},
                       {"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"name": "Hero", "mesh": 0}, {"name": "Far", "mesh": 1, "translation": [9, 0, 0]}]}))
        camera = {"position": [0, 0, 4], "target": [0, 0, 0]}
        both = self.scene(gltf="two.gltf", camera=camera, meshes={}, instances=[])
        self.assertFalse(self.framing(*both)["ok"])
        by_node = self.framing(*both, "--subject", "Hero")
        self.assertTrue(by_node["ok"])
        self.assertEqual(self.framing(*both, "--subject", "HeroMesh"), by_node)
        # A glTF file on its own frames itself, so only that the names are known there.
        gltf = "--gltf", self.dir / "two.gltf", "--check-framing", "--dry-run", *EVERYTHING
        self.cli(*gltf, "--subject", "Hero")
        self.cli(*gltf, "--subject", "Nobody", code=2)

    def test_lint_of_what_cannot_be_loaded(self):
        scene = self.scene(textures={"gone": {"image": "gone.png"}}, materials={"m": {"base_color_tex": "gone"}})
        for strict, code, status in ((("--strict",), 4, "refused"), ((), 1, "failed")):
            report = json.loads(self.cli(*scene, "--lint", "--dry-run", *strict, code=code).stdout)
            self.assertEqual(report["status"], status)
            self.assertEqual(report["lint"]["issues"][0]["code"], "missing_file")
        self.cli(*scene, "--dry-run", code=1)

    def test_lint_fatal_and_warning(self):
        flat = {"positions": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "indices": [0, 1, 2]}
        report = self.check(*self.scene(meshes={"ball": flat}), "--lint", "--strict", code=4)
        self.assertEqual(report["problems"], ["lint"])
        self.assertIn("nothing_but_degenerate_meshes", [i["code"] for i in report["lint"]["issues"]])
        tiny = [{"mesh": "ball", "transform": {"scale": 1e-6}}]
        report = self.check(*self.scene(instances=tiny), "--lint", "--strict")  # warnings are no refusal
        self.assertEqual(report["lint"]["issues"][0]["code"], "extreme_scale")

    @unittest.skipUnless(MACOS, "the quick modes need a GPU")
    def test_preview(self):
        out = self.dir / "preview.png"
        report = json.loads(self.cli("--scene", "cornell", "--preview", "--out", out).stdout)
        self.assertEqual((report["mode"], report["width"], report["height"]), ("fast", 400, 225))
        self.assertEqual(self.png_size(out), (400, 225))
        # What the fast mode would leave out makes it take the other one; flags win.
        run = self.cli("--scene", "cornell", "--preview", "--f-stop", "2", "--width", "160", "--out", out)
        report = json.loads(run.stdout)
        self.assertEqual((report["mode"], report["spp"], report["height"]), ("pt", 16, 90))
        self.assertIn("depth_of_field", run.stderr)
        report = json.loads(self.cli("--scene", "cornell", "--preview", "--shutter-angle", "180", "--frame", "1",
                                     "--width", "64", "--out", out).stdout)
        self.assertEqual(report["mode"], "pt")
        report = json.loads(self.cli("--scene", "cornell", "--preview", "--mode", "pt", "--spp", "2", "--out", out).stdout)
        self.assertEqual((report["mode"], report["spp"]), ("pt", 2))

    @unittest.skipUnless(MACOS, "the quick modes need a GPU")
    def test_contact_sheet(self):
        out = self.dir / "sheet.png"
        report = json.loads(self.cli("--scene", "cornell", "--contact-sheet", out, "--width", "96", "--lint").stdout)
        self.assertEqual((report["status"], report["mode"], report["lint"]), ("contact_sheet", "fast", {"ok": True}))
        self.assertEqual(self.png_size(out), (3 * 96, 2 * 54))
        report = json.loads(self.cli("--scene", "cornell", "--contact-sheet", out, "--width", "96", "--f-stop", "2",
                                     "--spp", "2", "--frame", "3").stdout)
        self.assertEqual(report["mode"], "pt")
        self.cli("--scene", "cornell", "--contact-sheet", out, "--out", out, code=2)
        self.cli("--scene", "cornell", "--contact-sheet", out, "--frames", "2", code=2)


if __name__ == "__main__":
    unittest.main()
