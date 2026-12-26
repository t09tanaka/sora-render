"""Tests of scripts/export_blender_to_sora.py.

The end-to-end test needs Blender ($BLENDER or on PATH) and sora-cli ($SORA_CLI, else build/sora-cli), and is
skipped without them: it builds a rigged scene, exports it and renders the result.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_blender_to_sora as exporter  # noqa: E402

CLI = Path(os.environ.get("SORA_CLI") or ROOT / "build" / "sora-cli").resolve()
BLENDER = os.environ.get("BLENDER") or shutil.which("blender")

# A two-bone arm along z that bends during half a second, a floor, an area light, a sun and two cameras, of which
# the second is active. The rig is in a collection that is not rendered, as usual. Lights and a wall in collections that
# are switched off must not appear, and neither must a lamp that is as flat as a line.
RIGGED_SCENE = """
import math, sys, bpy, bmesh
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def add(name, data):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    return obj

mesh = bpy.data.meshes.new("arm")
bm = bmesh.new()
rings = [[bm.verts.new((0.15 * math.cos(a * math.tau / 16), 0.15 * math.sin(a * math.tau / 16), r / 10))
          for a in range(16)] for r in range(21)]
for low, high in zip(rings, rings[1:]):
    for i in range(16):
        bm.faces.new((low[i], low[(i + 1) % 16], high[(i + 1) % 16], high[i]))
bm.to_mesh(mesh)
bm.free()
arm = add("arm", mesh)

armature = bpy.data.armatures.new("rig")
rig = add("rig", armature)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
lower = armature.edit_bones.new("lower")
lower.head, lower.tail = (0, 0, 0), (0, 0, 1)
upper = armature.edit_bones.new("upper")
upper.head, upper.tail, upper.parent = (0, 0, 1), (0, 0, 2), lower
bpy.ops.object.mode_set(mode="OBJECT")
for name, share in (("lower", lambda w: 1 - w), ("upper", lambda w: w)):
    group = arm.vertex_groups.new(name=name)
    for v in mesh.vertices:
        group.add([v.index], share(min(max((v.co.z - 0.8) / 0.4, 0), 1)), "REPLACE")
arm.parent = rig
arm.modifiers.new("rig", "ARMATURE").object = rig
bone = rig.pose.bones["upper"]
bone.rotation_mode = "XYZ"
scene.render.fps = 24
scene.frame_start, scene.frame_end = 1, 13
for frame, angle in ((1, 0.0), (13, math.pi / 2)):
    bone.rotation_euler = (0, 0, angle)
    bone.keyframe_insert("rotation_euler", frame=frame)

floor = bpy.data.meshes.new("floor")
floor.from_pydata([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], [], [[0, 1, 2, 3]])
add("floor", floor)
lamp = bpy.data.lights.new("lamp", "AREA")
lamp.energy, lamp.size = 80, 1.0
add("lamp", lamp).location = (0, -1, 4)
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 0.5
add("sun", sun).rotation_euler = (0.6, 0.3, 0)
line = bpy.data.lights.new("line", "AREA")
line.energy = 1000
add("line", line).scale = (0, 1, 1)
def collection(name, parent=scene.collection):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c
hidden, excluded, seen = collection("hidden"), collection("excluded"), collection("seen")
below = collection("below", hidden)
hidden.hide_render = True
for c in (below, excluded):
    bulb = bpy.data.lights.new("off", "POINT")
    bulb.energy = 1e5
    c.objects.link(bpy.data.objects.new("off", bulb))
    c.objects.link(bpy.data.objects.new("wall", floor))
for o in (rig, bpy.data.objects["lamp"]):
    scene.collection.objects.unlink(o)
hidden.objects.link(rig)
hidden.objects.link(bpy.data.objects["lamp"])
seen.objects.link(bpy.data.objects["lamp"])  # one collection that is rendered is enough
bpy.context.view_layer.layer_collection.children["excluded"].exclude = True
add("unused", bpy.data.cameras.new("unused")).location = (9, 9, 9)
camera = add("camera", bpy.data.cameras.new("camera"))
camera.location, camera.rotation_euler = (0, -6, 1), (math.pi / 2, 0, 0)
scene.camera = camera
scene.render.resolution_x, scene.render.resolution_y = 320, 180
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


class Math(unittest.TestCase):
    def test_arguments_after_the_separator(self):
        args = exporter.parse_args(["blender", "-b", "x.blend", "-P", "s.py", "--", "--out", "d", "--frame-end", "9"])
        self.assertEqual((args.out, args.frame_start, args.frame_end), (Path("d"), None, 9))

    def test_radiance_keeps_the_power(self):
        self.assertAlmostEqual(exporter.area_radiance(10, 2) * math.pi * 2, 10)
        self.assertAlmostEqual(exporter.sphere_radiance(10, 0.5) * math.pi * 4 * math.pi * 0.25, 10)
        # A disc that fills the hemisphere delivers pi times its radiance.
        self.assertAlmostEqual(exporter.sun_radiance(3, math.pi) * math.pi, 3)

    def test_area_lights_shine_towards_minus_z(self):
        for shape in ("SQUARE", "RECTANGLE", "DISK", "ELLIPSE"):
            vertices, area = exporter.area_geometry(shape, 2.0, 1.0)
            signed = 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(vertices, vertices[1:] + vertices[:1]))
            self.assertLess(signed, 0, shape)
            self.assertAlmostEqual(-signed, area, msg=shape)

    def test_collections_decide_what_is_rendered(self):
        def layer(name, *children, hide=False, exclude=False):
            objects = [SimpleNamespace(name=name)]
            return SimpleNamespace(collection=SimpleNamespace(hide_render=hide, objects=objects), exclude=exclude,
                                   children=children)
        root = layer("root", layer("a", layer("b", exclude=True), layer("c")), layer("d", layer("e"), hide=True),
                     layer("f", layer("g"), exclude=True))
        self.assertEqual(exporter.rendered_names(root), {"root", "a", "c", "g"})

    def test_y_up(self):
        self.assertEqual(exporter.to_y_up((1, 2, 3)), [1, 3, -2])


@unittest.skipUnless(BLENDER and CLI.is_file(), "needs Blender and sora-cli")
class EndToEnd(unittest.TestCase):
    def run_checked(self, *command):
        result = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        return result

    def test_rigged_scene_renders_and_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            build, blend, out = d / "build_scene.py", d / "rig.blend", d / "export"
            build.write_text(RIGGED_SCENE)
            blender = (BLENDER, "-b", "--factory-startup", "--python-exit-code", "1")
            self.run_checked(*blender, "-P", build, "--", blend)
            self.run_checked(*blender[:3], blend, *blender[3:], "-P", ROOT / "scripts" / "export_blender_to_sora.py",
                             "--", "--out", out)

            report = json.loads((out / "rig.export.json").read_text())
            self.assertEqual((report["sora_frames"], report["camera_animated"]), (13, False))
            self.assertEqual(sorted(x["type"] for x in report["lights"]), ["AREA", "SUN"])
            self.assertEqual(report["warnings"], ["line: left out, an area light without an area"])
            shot = json.loads((out / "rig.sora_shot.json").read_text())
            for value, expected in zip(shot["camera"]["position"], [0, 1, 6]):
                self.assertAlmostEqual(value, expected, places=4)

            data = (out / "rig.glb").read_bytes()
            document = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
            self.assertEqual(len(document["cameras"]), 1)
            names = {node.get("name") for node in document["nodes"]}
            self.assertLessEqual({"arm", "floor"}, names)
            self.assertFalse([n for n in names if n.startswith(("wall", "sora_light_off"))])
            # The arm and the floor have no material in Blender.
            self.assertIn("sora_default", [m["name"] for m in document["materials"]])
            self.assertEqual((len(document["skins"]), len(document["animations"])), (1, 1))

            images = []
            # --frame k samples with seed + k. Both frames get the same sum, so that only motion can tell them apart.
            for frame in (0, 12):
                raw = d / f"{frame}.bin"
                result = self.run_checked(CLI, "--gltf", out / "rig.glb", "--shot-json", out / "rig.sora_shot.json",
                                          "--frame", frame, "--seed", 13 - frame,
                                          "--width", 160, "--height", 90, "--spp", 32,
                                          "--out-hdr", raw)
                stats = json.loads(result.stdout)
                self.assertGreater(stats["mean_luminance"], 0.01)
                self.assertNotIn("uniform environment", result.stderr)
                images.append(struct.unpack(f"<{160 * 90 * 3}f", raw.read_bytes()))
            changed = sum(abs(a - b) > 0.05 for a, b in zip(*images))
            self.assertGreater(changed, 300)


if __name__ == "__main__":
    unittest.main()
