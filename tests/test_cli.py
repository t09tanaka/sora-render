"""What sora-cli makes of cameras and shutters: whole frames, from the command line to the image."""

import base64
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

CLI = Path(os.environ.get("SORA_CLI", Path(__file__).resolve().parent.parent / "build" / "sora-cli"))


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
        run = subprocess.run([CLI, *self.size, *args, "--out-hdr", out], capture_output=True, text=True)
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
        return "--scene-file", str(path)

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


if __name__ == "__main__":
    unittest.main()
