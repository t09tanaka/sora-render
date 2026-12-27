#!/usr/bin/env python3
"""Writes night_drive.glb, an animated scene that shows every kind of motion blur: a camera that tracks a pickup at 28 m/s,
wheels that turn by 84 degrees while a 180 degree shutter is open, and a skinned flag in the wind.

    python3 examples/make_night_drive.py out/night_drive.glb
    ./build/sora-cli --gltf out/night_drive.glb --frame 24 --shutter-angle 180 --spp 512 --out out/night_drive.png

evening_drive.json next to this script turns the same file into an evening with a low sun, fog and a searchlight.
"""
import json
import math
import random
import struct
import sys
from pathlib import Path

SECONDS, SPEED, WHEEL = 2.0, 28.0, 0.4  # length, m/s, wheel radius in metres
FLAG_JOINTS = 6
blob, views, accessors = bytearray(), [], []
nodes, meshes, materials, channels, samplers = [], [], [], [], []


def accessor(values, kind="VEC3", code="f"):
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[kind]
    while len(blob) % 4:
        blob.append(0)
    data = struct.pack(f"<{len(values)}{code}", *values)
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
    blob.extend(data)
    accessors.append({"bufferView": len(views) - 1, "componentType": {"f": 5126, "H": 5123, "B": 5121}[code],
                      "count": len(values) // width, "type": kind})
    return len(accessors) - 1


def shape(points, triangles):
    return {"POSITION": accessor([c for p in points for c in p])}, accessor([i for t in triangles for i in t], "SCALAR", "H")


def material(name, color=(0, 0, 0), roughness=0.5, metallic=0.0, light=None):
    m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*color, 1], "roughnessFactor": roughness, "metallicFactor": metallic}}
    if light:
        peak = max(light)
        m["emissiveFactor"] = [c / peak for c in light]
        m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": peak}}
    materials.append(m)
    return len(materials) - 1


def node(parent=None, **fields):
    nodes.append(fields)
    if parent is not None:
        nodes[parent].setdefault("children", []).append(len(nodes) - 1)
    return len(nodes) - 1


known_meshes = {}


def put(geometry, paint, at, size=(1, 1, 1), parent=None, **fields):
    key = (geometry[1], paint)
    if key not in known_meshes:
        meshes.append({"primitives": [{"attributes": geometry[0], "indices": geometry[1], "material": paint}]})
        known_meshes[key] = len(meshes) - 1
    return node(parent, mesh=known_meshes[key], translation=list(at), scale=list(size), **fields)


def animate(target, path, times, values):
    samplers.append({"input": accessor(times, "SCALAR"), "output": accessor(values, "VEC4" if path == "rotation" else "VEC3")})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": target, "path": path}})


box = shape([(x - 0.5, y - 0.5, z - 0.5) for z in (0, 1) for y in (0, 1) for x in (0, 1)],
            [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 4, 6), (0, 6, 2),
             (1, 3, 7), (1, 7, 5), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3)])
SIDES = 48
ring = [(math.cos(2 * math.pi * i / SIDES), math.sin(2 * math.pi * i / SIDES)) for i in range(SIDES)]
disc = shape([(0, 0, -0.5), (0, 0, 0.5)] + [(x, y, z) for z in (-0.5, 0.5) for x, y in ring],
             [t for i in range(SIDES) for j in [(i + 1) % SIDES] for t in
              [(0, 2 + j, 2 + i), (1, 2 + SIDES + i, 2 + SIDES + j),
               (2 + i, 2 + j, 2 + SIDES + j), (2 + i, 2 + SIDES + j, 2 + SIDES + i)]])

asphalt = material("asphalt", (0.035, 0.037, 0.042), 0.32)
wall = material("wall", (0.07, 0.065, 0.075), 0.9)
steel = material("steel", (0.10, 0.10, 0.11), 0.4, 1.0)
paint = material("paint", (0.55, 0.05, 0.03), 0.22)
trim = material("trim", (0.03, 0.03, 0.035), 0.3)
rubber = material("rubber", (0.02, 0.02, 0.02), 0.8)
alloy = material("alloy", (0.85, 0.85, 0.88), 0.25, 1.0)
cloth = material("cloth", (0.9, 0.55, 0.08), 0.8)
sodium = material("sodium", light=(140, 66, 20))
headlamp = material("headlamp", light=(60, 56, 48))
brake = material("brake", light=(26, 1.2, 0.8))
sky_panel = material("sky panel", light=(4.5, 5.6, 7.5))
windows = [material("window", light=c) for c in ((9, 5.2, 2.2), (3.2, 5.0, 7.5), (8, 6.6, 4.4))]
signs = [material("sign", light=c) for c in ((2, 14, 12), (16, 2.4, 8))]

dice = random.Random(6)
put(box, asphalt, (0, -0.5, 0), (240, 1, 80))
put(box, sky_panel, (0, 9, 11), (160, 0.1, 3))
for k in range(-12, 13):  # houses, their windows and signs, and the lamps along the street
    height = dice.uniform(7, 14)
    put(box, wall, (k * 7.0, height / 2, -13), (6.7, height, 6))
    for floor in range(int(height / 2.6)):
        for column in range(4):
            if dice.random() < 0.45:
                put(box, dice.choice(windows), (k * 7.0 - 2.4 + 1.6 * column, 1.9 + 2.6 * floor, -9.98), (0.8, 1.3, 0.05))
    if dice.random() < 0.5:
        put(box, dice.choice(signs), (k * 7.0 + dice.uniform(-1, 1), 3.35, -9.8), (2.6, 0.35, 0.1))
    put(box, steel, (k * 7.0 + 3.5, 2.6, -5.5), (0.12, 5.2, 0.12))
    put(box, sodium, (k * 7.0 + 3.5, 5.2, -5.1), (0.25, 0.12, 0.7))

bulbs = [material("bulb", light=c) for c in ((70, 34, 10), (60, 10, 8), (12, 46, 60), (56, 50, 40))]
for k in range(-150, 151):  # strings of bulbs that sag between the lamps
    sag = 0.5 * math.cos(math.pi * ((k * 0.55 - 3.5) % 7.0 - 3.5) / 7.0)
    put(box, bulbs[k % 4], (k * 0.55, 3.3 - sag, -5.5), (0.06, 0.06, 0.06))

pickup = node(translation=[0, 0, 0])
for geometry, look, at, size in (
        (box, paint, (0, 0.72, 0), (4.6, 0.5, 1.8)), (box, trim, (0, 0.44, 0), (4.3, 0.16, 1.7)),
        (box, trim, (0.35, 1.27, 0), (1.5, 0.6, 1.5)), (box, paint, (0.3, 1.6, 0), (1.35, 0.07, 1.45)),
        (box, paint, (-1.45, 1.07, 0.86), (1.7, 0.2, 0.08)), (box, paint, (-1.45, 1.07, -0.86), (1.7, 0.2, 0.08)),
        (box, headlamp, (2.31, 0.8, 0.62), (0.04, 0.16, 0.36)), (box, headlamp, (2.31, 0.8, -0.62), (0.04, 0.16, 0.36)),
        (box, brake, (-2.31, 0.8, 0.7), (0.04, 0.2, 0.24)), (box, brake, (-2.31, 0.8, -0.7), (0.04, 0.2, 0.24)),
        (box, headlamp, (2.1, 0.8, 0.91), (0.2, 0.08, 0.02)), (box, brake, (-2.2, 0.8, 0.91), (0.16, 0.12, 0.02)),
        (box, steel, (-2.2, 1.7, 0.7), (0.035, 1.5, 0.035))):
    put(geometry, look, at, size, pickup)

times = [k / 48 for k in range(int(SECONDS * 48) + 1)]
for x in (-1.45, 1.45):
    for z in (-0.84, 0.84):
        axle = node(pickup, translation=[x, WHEEL, z])
        put(disc, rubber, (0, 0, 0), (WHEEL, WHEEL, 0.24), axle)
        put(disc, trim, (0, 0, math.copysign(0.012, z)), (0.29, 0.29, 0.24), axle)
        for spoke in range(5):
            a = 2 * math.pi * spoke / 5
            put(box, alloy, (0.14 * math.cos(a), 0.14 * math.sin(a), math.copysign(0.14, z)), (0.27, 0.06, 0.03), axle,
                rotation=[0, 0, math.sin(a / 2), math.cos(a / 2)])
        turn = [-SPEED / WHEEL * t for t in times]
        animate(axle, "rotation", times, [c for a in turn for c in (0, 0, math.sin(a / 2), math.cos(a / 2))])
animate(pickup, "translation", [0, SECONDS], [-SPEED, 0, 0, SPEED, 0, 0])

# The flag hangs from the pole at the back and streams behind it: a chain of joints that swing one after the other.
LENGTH, COLUMNS, ROWS = 1.3, 30, 8
joints, parent = [], node(pickup, translation=[-2.22, 2.15, 0.7])
for j in range(FLAG_JOINTS):
    parent = node(parent, translation=[-LENGTH / FLAG_JOINTS if j else 0, 0, 0])
    joints.append(parent)
    swing = [(0.10 + 0.05 * j) * math.sin(2 * math.pi * 5 * t - 1.1 * j) for t in times]
    lift = [0.05 * math.sin(2 * math.pi * 3 * t - 0.9 * j) + (0.12 if j == 0 else 0) for t in times]
    animate(joints[-1], "rotation", times,
            [c for y, z in zip(swing, lift) for c in (0, math.sin(y / 2), math.sin(z / 2),
                                                      math.sqrt(1 - math.sin(y / 2) ** 2 - math.sin(z / 2) ** 2))])
points, bones, weights = [], [], []
for c in range(COLUMNS + 1):
    along = c / COLUMNS * FLAG_JOINTS
    first = min(max(int(along - 0.5), 0), FLAG_JOINTS - 2)
    share = min(max(along - 0.5 - first, 0), 1)
    for r in range(ROWS + 1):
        points.append((-LENGTH * c / COLUMNS, 0.5 * (r / ROWS - 0.5), 0))
        bones += [first, first + 1, 0, 0]
        weights += [1 - share, share, 0, 0]
at = lambda c, r: c * (ROWS + 1) + r
attributes, index = shape(points, [t for c in range(COLUMNS) for r in range(ROWS) for t in
                                   [(at(c, r), at(c, r + 1), at(c + 1, r + 1)), (at(c, r), at(c + 1, r + 1), at(c + 1, r))]])
attributes.update(JOINTS_0=accessor(bones, "VEC4", "B"), WEIGHTS_0=accessor(weights, "VEC4"))
meshes.append({"primitives": [{"attributes": attributes, "indices": index, "material": cloth}]})
bind = [v for j in range(FLAG_JOINTS) for v in (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, LENGTH / FLAG_JOINTS * j, 0, 0, 1)]
skin = {"joints": joints, "inverseBindMatrices": accessor(bind, "MAT4")}
node(mesh=len(meshes) - 1, skin=0)

tilt = math.radians(-1.5)
camera = node(camera=0, translation=[-0.35, 1.45, 8], rotation=[math.sin(tilt / 2), 0, 0, math.cos(tilt / 2)])
animate(camera, "translation", [0, SECONDS], [-0.35 - SPEED, 1.45, 8, -0.35 + SPEED, 1.45, 8])

inner = {c for n in nodes for c in n.get("children", ())}
document = {
    "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in inner]}],
    "extensionsUsed": ["KHR_materials_emissive_strength"], "nodes": nodes, "meshes": meshes, "materials": materials,
    "skins": [skin], "cameras": [{"type": "perspective", "perspective": {"yfov": math.radians(27), "znear": 0.1}}],
    "animations": [{"samplers": samplers, "channels": channels}], "accessors": accessors, "bufferViews": views,
    "buffers": [{"byteLength": len(blob)}]}
text = json.dumps(document, separators=(",", ":")).encode()
text += b" " * (-len(text) % 4)
blob += b"\0" * (-len(blob) % 4)
path = Path(sys.argv[1] if len(sys.argv) > 1 else "night_drive.glb")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) +
                 struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
print(f"wrote {path}")
