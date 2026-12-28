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
from unittest import mock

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

# Two plates that face the camera, lit by a lamp behind it. The left one takes its colour from an image with holes that
# nothing asks for, roughness and metallic from the channels of a second one and bumps from a third. The right one has no
# image. A plate that is not rendered has one, too.
TEXTURED_SCENE = """
import math, sys, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def image(name, data, pixels):
    i = bpy.data.images.new(name, 2, len(pixels) // 2, alpha=True, is_data=data)
    i.pixels = [v for p in pixels for v in p]  # from the lower left corner on
    i.pack()  # or the file does not keep them
    return i

def plate(name, x):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x - 1, 0, -1), (x + 1, 0, -1), (x + 1, 0, 1), (x - 1, 0, 1)], [], [[0, 1, 2, 3]])
    layer = mesh.uv_layers.new(name="UVMap")
    for corner, uv in zip(layer.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        corner.uv = uv
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    mesh.materials.append(material)
    return obj, material.node_tree

def texture(tree, i):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = i
    return node

_, tree = plate("left", -1.1)
shader = tree.nodes["Principled BSDF"]
red, green = (1, 0, 0, 0), (0, 0.5, 0, 0.5)
color = texture(tree, image("paint.png", False, [red] * 8 + [green] * 8))
tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
split = tree.nodes.new("ShaderNodeSeparateColor")
packed = texture(tree, image("packed", True, [(0, 0.8, 0.2, 1)] * 4))
tree.links.new(packed.outputs["Color"], split.inputs["Color"])
tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
bumps = tree.nodes.new("ShaderNodeNormalMap")
bumps.inputs["Strength"].default_value = 0.5
tree.links.new(texture(tree, image("bumps", True, [(0.5, 0.5, 1, 1)] * 4)).outputs["Color"], bumps.inputs["Color"])
tree.links.new(bumps.outputs["Normal"], shader.inputs["Normal"])
plate("right", 1.1)
hidden, tree = plate("hidden", 5)
hidden.hide_render = True
tree.links.new(texture(tree, color.image).outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])

lamp = bpy.data.lights.new("lamp", "AREA")
lamp.energy, lamp.size = 800, 2.0
light = bpy.data.objects.new("lamp", lamp)
light.location, light.rotation_euler = (0, -8, 0), (math.pi / 2, 0, 0)
scene.collection.objects.link(light)
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.location, camera.rotation_euler = (0, -6, 0), (math.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
scene.frame_start = scene.frame_end = 1
scene.render.resolution_x, scene.render.resolution_y = 160, 90
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


class Node(SimpleNamespace):
    """As much of a shader node as the exporter looks at."""
    def __init__(self, kind, inputs=(), **more):
        sockets = {name: SimpleNamespace(is_linked=False, links=[], default_value=0.0) for name in inputs}
        super().__init__(type=kind, name=kind, inputs=sockets, **more)

    def link(self, name, node, output="Color"):
        link = SimpleNamespace(from_node=node, from_socket=SimpleNamespace(name=output))
        self.inputs[name] = SimpleNamespace(is_linked=True, links=[link], default_value=0.0)
        return self


class Materials(unittest.TestCase):
    def setUp(self):
        self.shader = Node("BSDF_PRINCIPLED", ("Base Color", "Roughness", "Metallic", "Normal", "Alpha", "Emission Color"))
        output = Node("OUTPUT_MATERIAL", ("Surface",), is_active_output=True).link("Surface", self.shader, "BSDF")
        self.material = SimpleNamespace(name="paint", node_tree=SimpleNamespace(nodes=[self.shader, output]))
        self.warnings = []

    def image(self, name="image", source="FILE"):
        return Node("TEX_IMAGE", ("Vector",), image=SimpleNamespace(name=name, source=source))

    def entry(self):
        return exporter.material_images(self.material, self.warnings)

    def test_plain_material_has_no_entry(self):
        self.assertEqual((self.entry(), self.warnings), ({}, []))
        self.assertEqual(exporter.material_images(SimpleNamespace(name="old", node_tree=None), self.warnings), {})

    def test_images_replace_the_values_that_they_multiply(self):
        color, packed = self.image("color"), self.image("packed")
        self.shader.link("Base Color", color)
        split = Node("SEPARATE_COLOR").link(0, packed)
        self.shader.link("Roughness", split, "Green").link("Metallic", split, "Blue")
        bumps = Node("NORMAL_MAP", ("Strength",), space="TANGENT").link("Color", self.image("bumps"))
        bumps.inputs["Strength"].default_value = 0.7
        self.shader.link("Normal", bumps, "Normal")
        entry = self.entry()
        self.assertEqual({k: v[0].name for k, v in entry.items() if isinstance(v, tuple)},
                         {"base_color_tex": "color", "roughness_tex": "packed", "metallic_tex": "packed",
                          "normal_texture": "bumps"})
        self.assertEqual([entry[k] for k in ("base_color", "roughness", "metallic", "normal_strength")],
                         [[1, 1, 1], 1, 1, 0.7])
        self.assertEqual(self.warnings, [])

    def test_an_image_that_cannot_be_read_takes_its_value_along(self):
        for name in ("color", "bumps"):
            node = self.image(name)
            node.image.name_full, node.image.size = name, (0, 0)
            if name == "color":
                self.shader.link("Base Color", node)
            else:
                bumps = Node("NORMAL_MAP", ("Strength",), space="TANGENT").link("Color", node)
                bumps.inputs["Strength"].default_value = 0.7
                self.shader.link("Normal", bumps)
        rough = self.image("rough")
        rough.image.name_full, rough.image.size, rough.image.has_data = "rough", (2, 2), True
        self.shader.link("Roughness", Node("SEPARATE_COLOR").link(0, rough), "Green")
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(exporter, "drawn_materials", return_value={"paint": self.material}), \
                mock.patch.object(exporter, "write_image", return_value="linear"):
            _, materials = exporter.export_textures(None, Path(directory) / "images", self.warnings)
        self.assertEqual(materials, {"paint": {"roughness": 1, "roughness_tex": "rough"}})
        self.assertEqual(self.warnings, [f"paint: the image {name} cannot be read" for name in ("color", "bumps")])

    def test_alpha_counts_only_if_it_is_connected(self):
        color = self.image()
        self.shader.link("Base Color", color)
        self.assertFalse(self.entry()["base_color_tex"][1])
        self.shader.link("Alpha", color, "Alpha")
        self.assertTrue(self.entry()["base_color_tex"][1])

    def test_what_is_left_out_is_said(self):
        split = Node("SEPARATE_COLOR").link(0, self.image())
        for name, node, output in (("Base Color", Node("MIX"), "Color"), ("Roughness", split, "Red"),
                                   ("Metallic", self.image(source="TILED"), "Color"), ("Normal", Node("BUMP"), "Normal"),
                                   ("Emission Color", self.image(), "Color")):
            self.setUp()
            self.shader.link(name, node, output)
            self.assertEqual(self.entry(), {}, name)
            self.assertEqual(len(self.warnings), 1, name)
        self.setUp()
        self.shader.link("Base Color", self.image().link("Vector", Node("MAPPING"), "Vector"))
        self.assertIn("base_color_tex", self.entry())
        self.assertIn("MAPPING", self.warnings[0])

    def test_reroutes_are_followed(self):
        self.shader.link("Base Color", Node("REROUTE").link(0, self.image("far")))
        self.assertEqual(self.entry()["base_color_tex"][0].name, "far")

    def test_file_names_are_safe_and_unique(self):
        taken = set()
        names = [exporter.file_stem(n, taken) for n in ("wood.png", "Wood.jpg", "../a b", "\u6728", "wood.001")]
        self.assertEqual(names[:4], ["wood", "Wood_2", "_a_b", "_"])
        self.assertEqual(len({n.lower() for n in names}), 5)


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

    def test_images_reach_the_picture(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            build, blend, out = d / "build_scene.py", d / "plates.blend", d / "export"
            build.write_text(TEXTURED_SCENE)
            blender = (BLENDER, "-b", "--factory-startup", "--python-exit-code", "1")
            self.run_checked(*blender, "-P", build, "--", blend)
            self.run_checked(*blender[:3], blend, *blender[3:], "-P", ROOT / "scripts" / "export_blender_to_sora.py",
                             "--", "--out", out)
            report = json.loads((out / "plates.export.json").read_text())
            self.assertEqual((report["scene_file"], report["textures"], report["warnings"]), ("plates.scene.json", 3, []))
            scene = json.loads((out / "plates.scene.json").read_text())
            self.assertEqual(scene["textures"], {
                "paint": {"image": "plates_textures/paint.png", "color_space": "srgb"},
                "packed": {"image": "plates_textures/packed.png", "color_space": "linear"},
                "bumps": {"image": "plates_textures/bumps.png", "color_space": "linear"}})
            self.assertEqual(scene["materials"], {"left": {
                "base_color": [1, 1, 1], "base_color_tex": "paint", "roughness": 1, "roughness_tex": "packed",
                "metallic": 1, "metallic_tex": "packed", "normal_strength": 0.5, "normal_texture": "bumps"}})

            raw = d / "plates.bin"
            result = self.run_checked(CLI, "--scene-file", out / "plates.scene.json", "--shot-json",
                                      out / "plates.sora_shot.json", "--width", 160, "--height", 90, "--spp", 64, "--out-hdr", raw)
            self.assertNotIn("changes nothing", result.stderr)
            values = struct.unpack(f"<{160 * 90 * 3}f", raw.read_bytes())

            def mean(x0, x1, y0, y1):
                pixels = [(y * 160 + x) * 3 for y in range(y0, y1) for x in range(x0, x1)]
                return [sum(values[p + c] for p in pixels) / len(pixels) for c in range(3)]
            # The lower half of the image is red, the upper one a darker green; neither has holes.
            red, green, grey = mean(35, 65, 52, 62), mean(35, 65, 28, 38), mean(95, 125, 52, 62)
            self.assertGreater(red[0], 4 * red[1])
            self.assertGreater(green[1], 2 * green[0])
            self.assertGreater(red[0], 1.5 * green[1])
            self.assertLess(max(grey) - min(grey), 0.05 * max(grey))


if __name__ == "__main__":
    unittest.main()
