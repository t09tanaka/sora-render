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

# A studio at 30 frames per second, seen from the front, from left to right: a plate with a mirror modifier whose shape key
# lifts it, a plate on a bone with a driven shape key, a smaller one with such a key but no bone, and a plate that is
# rendered in frames 1 to 4 and from 8 on, with a child that always is. A lamp hangs in the picture, a second one shines from frame 6 on. The world is a gradient.
STUDIO_SCENE = """
import math, sys, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.frame_start, scene.frame_end = 30, 1, 11
scene.view_settings.view_transform = "Standard"

def plate(name, x, z=0.0, size=0.4):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-size, 0, -size), (size, 0, -size), (size, 0, size), (-size, 0, size)], [], [[0, 1, 2, 3]])
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, 0, z)
    scene.collection.objects.link(obj)
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"].inputs
    shader["Base Color"].default_value, shader["Roughness"].default_value = (0.02, 0.02, 0.02, 1), 1
    mesh.materials.append(material)
    return obj

def lift(obj):
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="up")
    for point in key.data:
        point.co.z += 1
    return key

mirrored = plate("mirrored", -2, size=0.2)
for v in mirrored.data.vertices:
    v.co.x -= 0.3
key = lift(mirrored)
mirrored.modifiers.new("mirror", "MIRROR")
for frame, value in ((1, 0.0), (11, 1.0)):
    key.value = value
    key.keyframe_insert("value", frame=frame)

armature = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", armature)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
bone = armature.edit_bones.new("bone")
bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
boned = plate("boned", 0)
key = lift(boned)
boned.vertex_groups.new(name="bone").add([0, 1, 2, 3], 1, "REPLACE")
boned.parent = rig
boned.modifiers.new("rig", "ARMATURE").object = rig
for driven in (key, lift(plate("driven", 1, -1, 0.2))):
    driver = driven.driver_add("value").driver
    driver.type, driver.expression = "SCRIPTED", "(frame - 1) / 10"
plain = plate("plain", 0, -5)  # not in the picture; its modifier has to be applied all the same
plain.modifiers.new("array", "ARRAY").count = 3

blinking = plate("blinking", 2)
child = plate("child", 0, 1.2, 0.2)
child.parent = blinking
for obj, keys in ((blinking, ((1, False), (5, True), (8, False))),):
    for frame, hidden in keys:
        for path in ("hide_render", "hide_viewport"):
            setattr(obj, path, hidden)
            obj.keyframe_insert(path, frame=frame)

def lamp(name, location):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size = 60, 0.5
    obj = bpy.data.objects.new(name, data)
    obj.location, obj.rotation_euler = location, (math.pi / 2, 0, 0)
    scene.collection.objects.link(obj)
    return obj
lamp("key", (0, -2, 1.2)).rotation_euler = (-math.pi / 2, 0, 0)  # faces the camera
late = lamp("late", (0, -9, 0))
late.data.energy = 2000
for frame, hidden in ((1, True), (6, False)):
    late.hide_render = hidden
    late.keyframe_insert("hide_render", frame=frame)

world = scene.world = bpy.data.worlds.new("world")
if world.node_tree is None:
    world.use_nodes = True
tree = world.node_tree
place, split, spread, ramp = (tree.nodes.new("ShaderNode" + n) for n in ("TexCoord", "SeparateXYZ", "MapRange", "ValToRGB"))
spread.inputs["From Min"].default_value, spread.inputs["From Max"].default_value = -0.5, 0.5
ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (0.1, 0.2, 0.4, 1), (0.4, 0.3, 0.2, 1)
tree.links.new(place.outputs["Generated"], split.inputs[0])
tree.links.new(split.outputs["Z"], spread.inputs[0])
tree.links.new(spread.outputs[0], ramp.inputs[0])
background = tree.nodes["Background"]
background.inputs["Strength"].default_value = 2
tree.links.new(ramp.outputs["Color"], background.inputs["Color"])

camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.location, camera.rotation_euler = (0, -8, 0), (math.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera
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


class World(unittest.TestCase):
    """The nodes of a world, as in Node but with the order of the inputs that Blender has."""
    @staticmethod
    def node(kind, *values, **more):
        inputs = [SimpleNamespace(is_linked=False, links=[], default_value=v) for v in values]
        return SimpleNamespace(type=kind, name=kind, inputs=inputs, **more)

    @staticmethod
    def feed(socket, node, output):
        socket.is_linked, socket.links = True, [SimpleNamespace(from_node=node, from_socket=SimpleNamespace(name=output))]

    def height(self, output="Z", coordinate="Generated"):
        split = self.node("SEPXYZ", None)
        self.feed(split.inputs[0], self.node("TEX_COORD"), coordinate)
        root = self.node("ROOT", None)
        self.feed(root.inputs[0], split, output)
        return root.inputs[0]

    def world(self, *color, strength=1.0):
        background = Node("BACKGROUND", ("Color", "Strength"))
        background.inputs["Color"].default_value, background.inputs["Strength"].default_value = (*color, 1), strength
        output = Node("OUTPUT_WORLD", ("Surface",), is_active_output=True).link("Surface", background, "Background")
        tree = SimpleNamespace(nodes=[background, output], animation_data=None)
        return SimpleNamespace(node_tree=tree, animation_data=None, color=(0.1, 0.2, 0.3)), background

    def test_one_colour(self):
        warnings = []
        self.assertEqual(exporter.world_light(None, warnings), {})
        self.assertEqual(exporter.world_light(self.world(0.5, 0.25, 1, strength=2)[0], warnings), {"environment": [1, 0.5, 2]})
        world, _ = self.world()
        world.node_tree = None
        self.assertEqual(exporter.world_light(world, warnings), {"environment": [0.1, 0.2, 0.3]})
        world, _ = self.world(1, 1, 1)
        world.use_nodes = False
        self.assertEqual(exporter.world_light(world, warnings), {"environment": [0.1, 0.2, 0.3]})
        self.assertEqual(warnings, [])
        world, background = self.world(1, 1, 1)
        background.link("Color", Node("TEX_ENVIRONMENT"))
        self.assertEqual(exporter.world_light(world, warnings), {})
        self.assertIn("the world is left out", warnings[0])

    def test_nodes_between_the_height_and_the_ramp(self):
        self.assertEqual(exporter.height_factor(self.height()), (1, 0))
        for wrong in (self.height("X"), self.height(coordinate="Window")):
            self.assertIsNone(exporter.height_factor(wrong))
        spread = self.node("MAP_RANGE", None, -1.0, 1.0, 0.0, 1.0, data_type="FLOAT", interpolation_type="LINEAR")
        spread.inputs[0] = self.height()
        root = self.node("ROOT", None)
        self.feed(root.inputs[0], spread, "Result")
        self.assertEqual(exporter.height_factor(root.inputs[0]), (0.5, 0.5))
        half = self.node("MATH", 0.5, None, operation="MULTIPLY", use_clamp=False)
        half.inputs[1] = self.height()
        self.feed(root.inputs[0], half, "Value")
        self.assertEqual(exporter.height_factor(root.inputs[0]), (0.5, 0))

    def test_ramps(self):
        dark, light = [0, 0, 0], [1, 1, 1]
        whole = exporter.ramp_gradient([(0, dark), (1, light)], (0.5, 0.5))
        self.assertEqual((whole["bottom"], whole["top"]), (dark, light))
        self.assertAlmostEqual(whole["from_deg"], -90)
        self.assertAlmostEqual(whole["to_deg"], 90)
        # Upside down, and with ends beyond the zenith and the nadir.
        turned = exporter.ramp_gradient([(0, dark), (1, light)], (-0.5, 0.5))
        self.assertEqual((turned["bottom"], turned["top"]), (light, dark))
        steep = exporter.ramp_gradient([(0, dark), (1, light)], (0.25, 0.5))
        self.assertEqual((steep["bottom"], steep["top"]), ([0.25] * 3, [0.75] * 3))
        self.assertIsNone(exporter.ramp_gradient([(0, dark), (1, light)], (1, 5)))


class Visibility(unittest.TestCase):
    def test_changes(self):
        self.assertEqual(exporter.changes([True, True, False, False, True], 2), [(0, True), (1, False), (2, True)])

    def test_the_file_stays_sound(self):
        document = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 3}], "bufferViews": [], "accessors": [],
                    "nodes": [{"name": "a", "mesh": 0, "children": [1]}, {"name": "b", "mesh": 1}],
                    "animations": [{"samplers": [{}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]},
                                   {"samplers": [{}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}},
                                                                   {"sampler": 0, "target": {"node": 0, "path": "weights"}}]}]}
        text = json.dumps(document).encode()
        text += b" " * (-len(text) % 4)
        warnings = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.glb"
            path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 32 + len(text), len(text), 0x4E4F534A) + text +
                             struct.pack("<II", 4, 0x004E4942) + b"abc\0")
            exporter.finish_glb(path, {"a": [(0, True), (0.5, False)], "c": [(0, False), (1, True)]}, warnings)
            data = path.read_bytes()
        self.assertEqual(warnings, ["c: comes and goes, but the .glb has no mesh of that name"])
        size = struct.unpack_from("<I", data, 12)[0]
        self.assertEqual((struct.unpack_from("<I", data, 8)[0], len(data) % 4), (len(data), 0))
        after, binary = json.loads(data[20:20 + size]), data[28 + size:]
        self.assertEqual((after["buffers"][0]["byteLength"], binary[:3]), (len(binary), b"abc"))
        # The mesh and its weights have moved to a node of their own, so that the child stays.
        self.assertEqual(after["nodes"][0], {"name": "a", "children": [1, 2]})
        self.assertEqual(after["nodes"][2], {"mesh": 0, "name": "a", "extensions": {"KHR_node_visibility": {"visible": True}}})
        self.assertEqual(len(after["animations"]), 1)
        channels = after["animations"][0]["channels"]
        self.assertEqual([c["sampler"] for c in channels], [0, 1, 2])
        self.assertEqual([c["target"].get("node") for c in channels], [2, 0, None])
        self.assertEqual(channels[2]["target"]["extensions"]["KHR_animation_pointer"]["pointer"],
                         "/nodes/2/extensions/KHR_node_visibility/visible")
        times, values = (after["bufferViews"][a["bufferView"]] for a in after["accessors"])
        self.assertEqual(struct.unpack_from("<2f", binary, times["byteOffset"]), (0, 0.5))
        self.assertEqual(struct.unpack_from("<2B", binary, values["byteOffset"]), (1, 0))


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

    def test_studio_shot(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            build, blend, out = d / "build_scene.py", d / "studio.blend", d / "export"
            build.write_text(STUDIO_SCENE)
            blender = (BLENDER, "-b", "--factory-startup", "--python-exit-code", "1")
            self.run_checked(*blender, "-P", build, "--", blend)
            self.run_checked(*blender[:3], blend, *blender[3:], "-P", ROOT / "scripts" / "export_blender_to_sora.py",
                             "--", "--out", out)
            report = json.loads((out / "studio.export.json").read_text())
            self.assertEqual((report["fps"], report["sora_frames"], report["warnings"]), (30, 11, []))
            self.assertEqual(json.loads((out / "studio.sora_shot.json").read_text())["fps"], 30)
            scene = json.loads((out / "studio.scene.json").read_text())
            self.assertEqual(scene["look"], {"tone_map": "standard"})
            self.assertEqual(scene["materials"], {f"sora_light_{n}": {"camera_visible": False} for n in ("key", "late")})
            gradient = scene["environment_map"]["gradient"]
            for value, expected in zip(gradient["bottom"] + gradient["top"] + [gradient["from_deg"], gradient["to_deg"]],
                                       [0.2, 0.4, 0.8, 0.8, 0.6, 0.4, -30, 30]):
                self.assertAlmostEqual(value, expected, places=4)

            result = self.run_checked(CLI, "--scene-file", out / "studio.scene.json", "--shot-json", out / "studio.sora_shot.json",
                                      "--width", 160, "--height", 90, "--spp", 32, "--frames", 11, "--out-hdr", d / "f.bin")
            self.assertNotIn("not supported", result.stderr)
            frames = [struct.unpack(f"<{160 * 90 * 3}f", (d / f"f_{k:04d}.bin").read_bytes()) for k in range(11)]
            # The camera is 8 away and sees 2 * 8 * 18 / 50 across.
            scale = 160 / (2 * 8 * 18 / 50)

            def blue(frame, x, z):
                column, row = int(80 + x * scale), int(45 - z * scale)
                return frames[frame][(row * 160 + column) * 3 + 2]
            # What is drawn is nearly black, the sky is not. Heights that the shape keys pass through, frame by frame.
            for k in range(11):
                even = k / 10
                eased = even * even * (3 - 2 * even)  # as Blender goes from one key to the next
                for x, rest, half, value in ((-2.3, 0, 0.2, eased), (-1.7, 0, 0.2, eased),  # with its mirror image
                                             (0.0, 0, 0.4, even), (1.0, -1, 0.2, even)):
                    for z in (0.0, 0.5, 1.0):
                        away = abs(z - value) - half
                        if abs(away) > 0.06:  # not on the edge
                            self.assertEqual(blue(k, x, z + rest) < 0.2, away < 0, (k, x, z))
                self.assertGreater(blue(k, -2.0, 0.0), 0.3)  # between the plate and its mirror image
                self.assertEqual(blue(k, 2.0, 0.0) < 0.2, k < 4 or k >= 7, k)
                self.assertLess(blue(k, 2.0, 1.2), 0.2, k)
            # The lamp in front of the camera is not seen, only the gradient; the second lamp lights the plates later on.
            self.assertLess(max(max(f) for f in frames), 1.0)
            self.assertGreater(blue(5, 0.0, 0.45), 1.3 * blue(4, 0.0, 0.45))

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
            self.assertEqual(scene["materials"].pop("sora_light_lamp"), {"camera_visible": False})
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
