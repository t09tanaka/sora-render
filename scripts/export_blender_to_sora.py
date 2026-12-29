#!/usr/bin/env python3
"""Exports a .blend scene for `sora-cli --gltf`.

    blender -b scene.blend --python-exit-code 1 -P scripts/export_blender_to_sora.py -- --out <dir>

Writes <name>.glb (meshes, skins, shape keys, animation, camera, PBR factors), <name>.sora_shot.json (for --shot-json:
exposure, frame rate and a camera that stands still), <name>.scene.json (for --scene-file: what the .glb has no place for)
and <name>.export.json (frame range, fps, converted lights and everything that was left out). The scene file has

  - the images that are connected to the base colour, roughness, metallic or normal of a Principled BSDF; they go to
    <name>_textures/,
  - the world, if its background is one colour or a colour ramp over the height (Texture Coordinate, Generated, through
    Separate XYZ, Z),
  - "camera_visible": false for the lights, and the "standard" tone map if the view transform of the scene is Standard.

Every light becomes an emissive mesh of the same power, which the camera does not see. Objects whose "disable in renders"
is animated come and go in the .glb by KHR_node_visibility. Images elsewhere and other nodes in between are not carried
over.

Keyframes (or drivers) of the Alpha and Emission Strength inputs of a Principled BSDF, if nothing is connected to them, go
to the .glb by KHR_animation_pointer.

    ... -- --out <dir> --bake-procedural [--bake-res 1024]

bakes with Cycles what else feeds Base Color, Roughness or Normal (noise, ramps, mixes, bumps and so on) into images of
--bake-res pixels square, which then go the way of all images; procedural Metallic is baked along with them. A mesh
without UVs within [0, 1] gets new ones by Smart UV Project. A material is baked once per mesh; objects that share a mesh,
without modifiers or materials of their own, share the images, too, and with them whatever differs between objects
(Object Info, object and world coordinates).
The .blend file stays as it is; the scene in memory does not, so do not save it after running this within Blender.
"""
import argparse
import contextlib
import json
import math
import re
import struct
import sys
from pathlib import Path

MIN_RADIUS = 0.05  # of the sphere that stands for a point or spot light
MIN_AREA = 1e-12  # of an area light
MIN_SUN_ANGLE = 0.05  # radians; a smaller sun would be found by next to no ray


def parse_args(argv):
    """The arguments after `--`; everything before it belongs to Blender."""
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(prog="export_blender_to_sora.py")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--name", help="base name of the files; default: that of the .blend file")
    parser.add_argument("--frame-start", type=int, help="default: that of the scene")
    parser.add_argument("--frame-end", type=int, help="default: that of the scene")
    parser.add_argument("--bake-procedural", action="store_true",
                        help="bake procedural base colour, roughness and normal into images")
    parser.add_argument("--bake-res", type=int, default=1024, help="side of those images, 16 to 16384; default: 1024")
    args = parser.parse_args(argv)
    if not 16 <= args.bake_res <= 16384:
        parser.error("--bake-res has to be from 16 to 16384")
    return args


def area_radiance(power, area):
    """Radiance of a one-sided Lambertian surface that emits `power` watts."""
    return power / (math.pi * area)


def sphere_radiance(power, radius):
    return area_radiance(power, 4.0 * math.pi * radius * radius)


def sun_radiance(irradiance, angle):
    """Radiance of a disc of angular diameter `angle` that lights a surface facing it with `irradiance`."""
    return irradiance / (math.pi * math.sin(angle / 2.0) ** 2)


def ring(rx, ry, count):
    """Corners of a flat light in its xy plane, counter-clockwise seen from -z, where it shines."""
    return [(rx * math.cos(-2 * math.pi * i / count), ry * math.sin(-2 * math.pi * i / count), 0.0)
            for i in range(count)]


def area_geometry(shape, size_x, size_y):
    """Vertices, one face and its area for a Blender area light."""
    if shape in ("SQUARE", "RECTANGLE"):
        height = size_x if shape == "SQUARE" else size_y
        x, y = size_x / 2, height / 2
        return [(-x, -y, 0.0), (-x, y, 0.0), (x, y, 0.0), (x, -y, 0.0)], size_x * height
    height = size_x if shape == "DISK" else size_y
    count = 24
    area = 0.5 * count * (size_x / 2) * (height / 2) * math.sin(2 * math.pi / count)
    return ring(size_x / 2, height / 2, count), area


def to_y_up(v):
    """Blender's z-up coordinates in those of glTF."""
    return [v[0], v[2], -v[1]]


def emitter(bpy, name, vertices, faces, color, radiance):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    material = bpy.data.materials.new(name)
    if material.node_tree is None:  # before Blender 5, materials start without nodes
        material.use_nodes = True
    inputs = material.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (0, 0, 0, 1)
    inputs["Emission Color"].default_value = (*color, 1)
    inputs["Emission Strength"].default_value = radiance
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def icosphere(bpy, radius):
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    vertices = [tuple(v.co) for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return vertices, faces


def rendered_names(layer):
    """Names of the objects in a layer collection that reach the image, as far as collections decide about it."""
    if layer.collection.hide_render:  # which counts for everything below, too
        return set()
    names = set() if layer.exclude else {obj.name for obj in layer.collection.objects}
    return names.union(*(rendered_names(child) for child in layer.children))


def hide_unrendered(bpy):
    """Switches off, one by one, the objects that are only hidden by their collections, and then the collections on.
    Nothing after this has to know about collections, of which the glTF exporter only looks at the innermost. Rigs and
    empties are switched on: they move what is drawn, even if they are hidden themselves."""
    names = rendered_names(bpy.context.view_layer.layer_collection)
    for obj in bpy.context.scene.objects:
        if obj.type in ("ARMATURE", "EMPTY", "CAMERA"):
            obj.hide_render = False
        elif obj.name not in names:
            obj.hide_render = True
    for collection in bpy.data.collections:
        collection.hide_render = False


def scene_bounds(bpy):
    from mathutils import Vector

    points = [obj.matrix_world @ Vector(corner) for obj in bpy.context.scene.objects
              if obj.type == "MESH" and not obj.hide_render for corner in obj.bound_box]
    if not points:
        return Vector((0, 0, 0)), 1.0
    low = Vector(min(p[i] for p in points) for i in range(3))
    high = Vector(max(p[i] for p in points) for i in range(3))
    return (low + high) / 2, max((high - low).length / 2, 1.0)


def curves(data):
    """The animation curves and drivers of a data-block, in all actions that it uses."""
    animation = data.animation_data
    if animation is None:
        return []
    actions = [animation.action] + [strip.action for track in animation.nla_tracks for strip in track.strips]
    found = list(animation.drivers)
    for action in filter(None, actions):
        if hasattr(action, "layers"):
            found += [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]
        else:  # before Blender 4.4
            found += action.fcurves
    return found


def changes(samples, fps):
    """The first of a list of values, one per frame, and all that differ from the one before, with their times."""
    return [(k / fps, v) for k, v in enumerate(samples) if k == 0 or v != samples[k - 1]]


def take_visibility(bpy, start, end, fps):
    """When objects are rendered whose hide_render is animated: name -> [(seconds, visible)]. From then on those that are
    ever rendered are there all the time, because the glTF exporter looks at one frame only."""
    switches = ("hide_render", "hide_viewport")
    objects = [o for o in bpy.context.scene.objects
               if o.type not in ("ARMATURE", "EMPTY", "CAMERA") and any(c.data_path == "hide_render" for c in curves(o))]
    if not objects:
        return {}
    samples = {o.name: [] for o in objects}
    for frame in range(start, end + 1):
        bpy.context.scene.frame_set(frame)
        for obj in objects:
            samples[obj.name].append(not obj.hide_render)
    for obj in objects:
        for curve in curves(obj):
            if curve.data_path in switches:
                curve.mute = True
        obj.hide_render = not any(samples[obj.name])
        obj.hide_viewport = obj.hide_viewport and obj.hide_render
    return {name: changes(s, fps) for name, s in samples.items() if any(s) and not all(s)}


def thinned(samples, fps):
    """The values, one per frame, that linear interpolation needs, with their times: the first, the last and all that
    differ from a neighbour. So a value that rests does not start to move before its last frame."""
    last = len(samples) - 1
    return [(k / fps, v) for k, v in enumerate(samples)
            if k == 0 or k == last or v != samples[k - 1] or v != samples[k + 1]]


def take_material_tracks(bpy, start, end, fps, warnings):
    """The animated Alpha and Emission Strength of the Principled BSDFs that are drawn:
    name -> {"alpha": [(seconds, alpha)], "emission": (colour, [(seconds, strength)])}, for finish_glb()."""
    moving = []  # (material, input)
    materials = drawn_materials(bpy, [])  # its warnings are export_textures()' to give
    for obj in bpy.context.scene.objects:  # text and curves become meshes in the .glb
        if obj.type != "MESH" and not obj.hide_render:
            materials.update((m.name, m) for m in used_materials(obj))
    for material in materials.values():
        shader = principled(material)
        if shader is None:
            continue
        paths = {curve.data_path for curve in curves(material.node_tree)}
        for socket in shader.inputs:
            if socket.is_linked or socket.path_from_id("default_value") not in paths:
                continue
            if socket.name not in ("Alpha", "Emission Strength"):
                warnings.append(f"{material.name}: the animation of its {socket.name} is lost, "
                                "it stays as in the first frame")
            elif socket.name == "Emission Strength" and shader.inputs["Emission Color"].is_linked:
                warnings.append(f"{material.name}: the animation of its Emission Strength is lost, "
                                "an Emission Color that is connected is not supported")
            else:
                moving.append((material, socket))
    if not moving:
        return {}
    # Blender animates only what is shown, so something that certainly is holds all of these materials for a while.
    mesh = bpy.data.meshes.new("sora_sampled")
    for material in {m.name: m for m, _ in moving}.values():
        mesh.materials.append(material)
    holder = bpy.data.objects.new("sora_sampled", mesh)
    bpy.context.scene.collection.objects.link(holder)
    samples = [[] for _ in moving]
    for frame in range(start, end + 1):
        bpy.context.scene.frame_set(frame)
        for values, (_, socket) in zip(samples, moving):
            values.append(socket.default_value)
    bpy.context.scene.frame_set(start)
    tracks = {}
    for values, (material, socket) in zip(samples, moving):
        if socket.name == "Alpha":
            values = [min(max(v, 0.0), 1.0) for v in values]
        else:
            color = list(principled(material).inputs["Emission Color"].default_value[:3])
            peak = max(color)
            if peak <= 0:
                continue
            scale = max(peak, 1.0)  # an emissiveFactor ends at 1, the strength takes the rest
            color = [max(c, 0.0) / scale for c in color]
            values = [max(v, 0.0) * scale for v in values]
        if all(v == values[0] for v in values):
            continue
        track = tracks.setdefault(material.name, {})
        if socket.name == "Alpha":
            track["alpha"] = thinned(values, fps)
        else:
            track["emission"] = (color, thinned(values, fps))
    bpy.data.objects.remove(holder)
    bpy.data.meshes.remove(mesh)
    return tracks


def finish_glb(path, tracks, warnings, materials=None):
    """Makes one animation of all those in a .glb, since a scene has one timeline and sora-cli plays one animation, and
    adds to it the tracks of take_visibility(), for KHR_node_visibility, and those of take_material_tracks()."""
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20:20 + size])
    if not tracks and not materials and len(document.get("animations", [])) < 2:
        return
    binary = bytearray(data[28 + size:28 + size + struct.unpack_from("<I", data, 20 + size)[0]])
    nodes = document.get("nodes", [])
    channels, samplers, moved = [], [], set()
    for animation in document.pop("animations", []):
        for channel in animation["channels"]:
            what = (channel["target"].get("node"), channel["target"]["path"])
            if what not in moved:
                moved.add(what)
                channels.append({**channel, "sampler": channel["sampler"] + len(samplers)})
        samplers += animation["samplers"]

    def accessor(values, code, component_type, kind="SCALAR", **more):
        binary.extend(b"\0" * (-len(binary) % 4))
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": struct.calcsize(f"<{len(values)}{code}")}
        binary.extend(struct.pack(f"<{len(values)}{code}", *values))
        document["bufferViews"].append(view)
        document["accessors"].append({"bufferView": len(document["bufferViews"]) - 1, "componentType": component_type,
                                      "count": len(values) // {"SCALAR": 1, "VEC4": 4}[kind], "type": kind, **more})
        return len(document["accessors"]) - 1

    def use(*extensions):
        used = document.setdefault("extensionsUsed", [])
        used += [e for e in extensions if e not in used]

    def animate(times, pointer, interpolation, *output):
        """A channel of an extension; `output` are the arguments of the accessor() of its values."""
        limits = [struct.unpack("<f", struct.pack("<f", t))[0] for t in (times[0], times[-1])]
        samplers.append({"input": accessor(times, "f", 5126, min=limits[:1], max=limits[1:]),
                         "output": accessor(*output), "interpolation": interpolation})
        channels.append({"sampler": len(samplers) - 1,
                         "target": {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}}})
        use("KHR_animation_pointer")

    for name, track in tracks.items():
        index = next((i for i, n in enumerate(nodes) if n.get("name") == name and "mesh" in n), None)
        if index is None:
            warnings.append(f"{name}: comes and goes, but the .glb has no mesh of that name")
            continue
        node = nodes[index]
        if node.get("children"):  # which Blender goes on to draw, while glTF hides them, too
            nodes.append({key: node.pop(key) for key in ("mesh", "skin", "weights") if key in node})
            nodes[-1]["name"] = name
            node["children"].append(len(nodes) - 1)
            for channel in channels:
                if channel["target"].get("node") == index and channel["target"]["path"] == "weights":
                    channel["target"]["node"] = len(nodes) - 1
            index, node = len(nodes) - 1, nodes[-1]
        node.setdefault("extensions", {})["KHR_node_visibility"] = {"visible": track[0][1]}
        use("KHR_node_visibility")
        animate([t for t, _ in track], f"/nodes/{index}/extensions/KHR_node_visibility/visible", "STEP",
                [int(v) for _, v in track], "B", 5121)

    for name, track in (materials or {}).items():
        found = [i for i, m in enumerate(document.get("materials", [])) if m.get("name") == name]
        if not found:
            warnings.append(f"{name}: its animation is lost, the .glb has no material of that name")
        for index in found:
            material = document["materials"][index]
            if "alpha" in track:
                keys = track["alpha"]
                surface = material.setdefault("pbrMetallicRoughness", {})
                rgb = surface.get("baseColorFactor", [1, 1, 1, 1])[:3]
                # Both hold at the first frame; Blender writes an opaque material if it is opaque there.
                surface["baseColorFactor"] = [*rgb, keys[0][1]]
                if material.get("alphaMode") != "MASK":
                    material["alphaMode"] = "BLEND"
                animate([t for t, _ in keys], f"/materials/{index}/pbrMetallicRoughness/baseColorFactor", "LINEAR",
                        [x for _, a in keys for x in (*rgb, a)], "f", 5126, "VEC4")
            if "emission" in track:
                color, keys = track["emission"]
                material["emissiveFactor"] = color  # which Blender leaves out if the first strength is 0
                material.setdefault("extensions", {})["KHR_materials_emissive_strength"] = \
                    {"emissiveStrength": keys[0][1]}
                use("KHR_materials_emissive_strength")
                pointer = f"/materials/{index}/extensions/KHR_materials_emissive_strength/emissiveStrength"
                animate([t for t, _ in keys], pointer, "LINEAR", [v for _, v in keys], "f", 5126)
    if channels:
        document["animations"] = [{"name": "scene", "channels": channels, "samplers": samplers}]
    binary.extend(b"\0" * (-len(binary) % 4))
    document["buffers"][0]["byteLength"] = len(binary)
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(binary), len(text), 0x4E4F534A) + text +
                     struct.pack("<II", len(binary), 0x004E4942) + binary)


class ArmaturesOff:
    """Without the armatures of an object, whose bones the .glb has instead."""
    def __init__(self, obj):
        self.shown = [(m, m.show_viewport) for m in obj.modifiers if m.type == "ARMATURE"]

    def __enter__(self):
        for modifier, _ in self.shown:
            modifier.show_viewport = False

    def __exit__(self, *_):
        for modifier, shown in self.shown:
            modifier.show_viewport = shown


def evaluated_mesh(bpy, obj):
    """A new mesh with the modifiers of an object applied."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)


def replace_mesh(obj, mesh):
    """Gives an object a mesh that has the effect of all its modifiers but the armatures."""
    obj.data = mesh
    for modifier in [m for m in obj.modifiers if m.type != "ARMATURE"]:
        obj.modifiers.remove(modifier)


def coordinates(points):
    values = [0.0] * (3 * len(points))
    points.foreach_get("co", values)
    return values


def key_values(bpy, objects, start, end):
    """The values of the shape keys of objects in all frames: name -> key -> [value]."""
    values = {o.name: {k.name: [] for k in o.data.shape_keys.key_blocks} for o in objects}
    for frame in range(start, end + 1):
        bpy.context.scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in objects:
            for key in obj.data.shape_keys.evaluated_get(depsgraph).key_blocks:
                values[obj.name][key.name].append(key.value)
    bpy.context.scene.frame_set(start)
    return values


def apply_to_shape_keys(bpy, obj, values, start, warnings):
    """Applies the modifiers of an object to each of its shape keys on its own, and sets keyframes for `values`."""
    old = obj.data.shape_keys.key_blocks
    kept = [k for k in old if k == old[0] or not k.mute]
    names, limits = [k.name for k in kept], {k.name: (k.slider_min, k.slider_max) for k in kept}
    base = {k.name: k.relative_key.name for k in kept}
    needed = [k.name for k in old if k in kept or k.name in base.values()]
    pinned, index, meshes = obj.show_only_shape_key, obj.active_shape_key_index, {}
    muted = {k.name: k.mute for k in old}
    with ArmaturesOff(obj):
        obj.show_only_shape_key = True
        for name in needed:
            old[name].mute = False
            obj.active_shape_key_index = old.find(name)
            meshes[name] = evaluated_mesh(bpy, obj)
        obj.show_only_shape_key, obj.active_shape_key_index = pinned, index
        for key in old:
            key.mute = muted[key.name]
    basis = meshes[names[0]]
    if len({len(m.vertices) for m in meshes.values()}) > 1:
        warnings.append(f"{obj.name}: its modifiers are lost, they make another mesh of every shape key")
        for modifier in [m for m in obj.modifiers if m.type != "ARMATURE"]:
            obj.modifiers.remove(modifier)
        for mesh in meshes.values():
            bpy.data.meshes.remove(mesh)
        return
    shapes = {name: coordinates(mesh.vertices) for name, mesh in meshes.items()}
    replace_mesh(obj, basis)
    for mesh in (m for m in meshes.values() if m != basis):
        bpy.data.meshes.remove(mesh)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        if name == names[0]:
            continue
        # Relative to the first one, whatever it was relative to.
        key.data.foreach_set("co", [r + a - b for r, a, b in zip(shapes[names[0]], shapes[name], shapes[base[name]])])
        key.slider_min, key.slider_max = limits[name]
        key.value = values[name][0]
        if any(v != values[name][0] for v in values[name]):
            for k, v in enumerate(values[name]):
                key.value = v
                key.keyframe_insert("value", frame=start + k)


def prepare_shape_keys(bpy, start, end, warnings):
    """Sees to it that shape keys survive the export, which drops those of objects with modifiers when it applies them.
    Returns whether it may still do that, for all other objects."""
    drawn = [o for o in bpy.context.scene.objects if not o.hide_render]
    shaped = [o for o in drawn if o.type == "MESH" and o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 1]
    for obj in shaped:
        if not obj.data.shape_keys.use_relative:
            warnings.append(f"{obj.name}: shape keys with absolute times are taken for relative ones")
        if obj.show_only_shape_key:
            warnings.append(f"{obj.name}: a single shape key is pinned, the export plays all of them")
    modified = [o for o in shaped if any(m.type != "ARMATURE" for m in o.modifiers)]
    values = key_values(bpy, modified, start, end) if modified else {}
    for obj in modified:
        apply_to_shape_keys(bpy, obj, values[obj.name], start, warnings)
    if not any(o.modifiers for o in shaped):
        return True
    # An armature is left on one of them. Then nothing may be applied by the exporter, so the rest is done here.
    for obj in drawn:
        if obj in shaped or not any(m.type != "ARMATURE" for m in obj.modifiers):
            continue
        if obj.type == "MESH":
            with ArmaturesOff(obj):
                mesh = evaluated_mesh(bpy, obj)
            replace_mesh(obj, mesh)
        else:
            warnings.append(f"{obj.name}: its modifiers are lost, as another object has shape keys and an armature")
    return False


def convert_lights(bpy, warnings, visibility):
    """Adds an emissive mesh for every visible light, which takes over its track in `visibility`; returns what was made."""
    from mathutils import Vector

    lights = [o for o in bpy.context.scene.objects if o.type == "LIGHT" and not o.hide_render]
    center, radius = scene_bounds(bpy)
    made = []
    for obj in lights:
        light = obj.data
        power = light.energy * 2.0 ** getattr(light, "exposure", 0.0)
        color = tuple(light.color)
        if getattr(light, "use_temperature", False):
            color = tuple(c * t for c, t in zip(color, light.temperature_color))
        if power <= 0:
            continue
        for moving, what in ((light, "brightness, colour or size"),
                             (obj if light.type == "SUN" else None, "direction of the sun")):
            if moving is not None and moving.animation_data and moving.animation_data.action:
                warnings.append(f"{obj.name}: the animation of its {what} is lost, it stays as in the first frame")
        follow = True
        if light.type == "AREA":
            scale = obj.matrix_world.to_scale()
            size_y = light.size_y if light.shape in ("RECTANGLE", "ELLIPSE") else light.size
            vertices, area = area_geometry(light.shape, light.size, size_y)
            faces = [list(range(len(vertices)))]
            area *= abs(scale.x * scale.y)
            if area <= MIN_AREA:
                warnings.append(f"{obj.name}: left out, an area light without an area")
                continue
            radiance = area_radiance(power, area)
        elif light.type in ("POINT", "SPOT"):
            r = max(light.shadow_soft_size, MIN_RADIUS)
            vertices, faces = icosphere(bpy, r)
            radiance = sphere_radiance(power, r)
            if light.type == "SPOT":
                warnings.append(f"{obj.name}: the cone of a spot light is lost, it shines all around")
        else:  # SUN: a distant disc, placed for the first frame
            angle = max(light.angle, MIN_SUN_ANGLE)
            distance = 10.0 * radius
            vertices = ring(*(2 * [distance * math.tan(angle / 2)]), 24)
            faces = [list(range(24))]
            radiance = sun_radiance(power, angle)
            follow = False
        mesh = emitter(bpy, f"sora_light_{obj.name}", vertices, faces, color, radiance)
        if obj.name in visibility:
            visibility[mesh.name] = visibility.pop(obj.name)
        if follow:
            mesh.parent = obj
            if light.type != "AREA":  # the size of a point light does not scale with the object
                s = obj.matrix_world.to_scale()
                mesh.scale = tuple(1.0 / a if a else 1.0 for a in s)
        else:
            rotation = obj.matrix_world.to_quaternion()
            mesh.location = center + rotation @ Vector((0, 0, distance))
            mesh.rotation_mode = "QUATERNION"
            mesh.rotation_quaternion = rotation
        made.append({"name": obj.name, "type": light.type, "power": power, "radiance": radiance,
                     "material": mesh.data.materials[0].name})
    return made


def fill_materials(bpy):
    """Without a material Blender draws a grey diffuse surface, but glTF means a rough white metal."""
    default = None
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render or all(slot.material for slot in obj.material_slots) \
                and obj.material_slots:
            continue
        if default is None:
            default = bpy.data.materials.new("sora_default")
            if default.node_tree is None:
                default.use_nodes = True
            inputs = default.node_tree.nodes["Principled BSDF"].inputs
            inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
            inputs["Roughness"].default_value = 0.5
        if not obj.material_slots:
            obj.data.materials.append(default)
        for slot in obj.material_slots:
            if slot.material is None:
                slot.material = default


# What a scene file calls the inputs of a Principled BSDF: the value that a texture multiplies, the texture, and the
# channel of it that counts.
IMAGE_INPUTS = {
    "Base Color": ("base_color", [1, 1, 1], "base_color_tex", None),
    "Roughness": ("roughness", 1, "roughness_tex", "Green"),
    "Metallic": ("metallic", 1, "metallic_tex", "Blue"),
}


def source(socket):
    """The node and output socket that feed an input, past reroutes; (None, None) if nothing does."""
    while socket is not None and socket.is_linked:
        link = socket.links[0]
        if link.from_node.type != "REROUTE":
            return link.from_node, link.from_socket
        socket = link.from_node.inputs[0]
    return None, None


def surface_output(material):
    """The Material Output that counts, or None."""
    nodes = material.node_tree.nodes if material.node_tree else []
    outputs = [n for n in nodes if n.type == "OUTPUT_MATERIAL"]
    return min(outputs, key=lambda n: not n.is_active_output, default=None)


def principled(material):
    """The Principled BSDF that the surface of a material comes from, or None."""
    output = surface_output(material)
    node, _ = source(output.inputs["Surface"]) if output is not None else (None, None)
    return node if node is not None and node.type == "BSDF_PRINCIPLED" else None


def height_factor(socket):
    """(scale, offset) if what feeds a socket is scale * z + offset for the direction z of the world's height, else None."""
    node, output = source(socket)
    if node is None:
        return None
    if node.type == "SEPXYZ":
        coordinates_, vector = source(node.inputs[0])
        return (1.0, 0.0) if output.name == "Z" and coordinates_ is not None and coordinates_.type == "TEX_COORD" \
            and vector.name == "Generated" else None
    if node.type == "MAP_RANGE" and node.data_type == "FLOAT" and node.interpolation_type == "LINEAR":
        inner, limits = height_factor(node.inputs[0]), node.inputs[1:5]
        if inner is None or any(s.is_linked for s in limits):
            return None
        from_min, from_max, to_min, to_max = (s.default_value for s in limits)
        if from_min == from_max:
            return None
        slope = (to_max - to_min) / (from_max - from_min)
        return slope * inner[0], to_min + slope * (inner[1] - from_min)
    if node.type == "MATH" and node.operation in ("ADD", "MULTIPLY") and not node.use_clamp:
        for moving, fixed in ((0, 1), (1, 0)):
            inner = height_factor(node.inputs[moving])
            if inner is not None and not node.inputs[fixed].is_linked:
                value = node.inputs[fixed].default_value
                return (inner[0], inner[1] + value) if node.operation == "ADD" else (inner[0] * value, inner[1] * value)
    return None


def ramp_gradient(stops, factor):
    """The gradient of a scene file for a colour ramp, as [(position, colour)], over scale * z + offset."""
    (low, bottom), (high, top) = stops[0], stops[-1]
    scale, offset = factor
    ends = sorted([((low - offset) / scale, bottom), ((high - offset) / scale, top)], key=lambda e: e[0])
    (z0, bottom), (z1, top) = ends

    def at(z):
        t = min(max((z - z0) / (z1 - z0), 0.0), 1.0)
        return [a + (b - a) * t for a, b in zip(bottom, top)]
    # There is nothing above the zenith and below the nadir.
    from_z, to_z = min(max(z0, -1.0), 1.0), min(max(z1, -1.0), 1.0)
    if from_z >= to_z:
        return None
    return {"top": at(to_z), "bottom": at(from_z), "from_deg": math.degrees(math.asin(from_z)),
            "to_deg": math.degrees(math.asin(to_z))}


def world_light(world, warnings):
    """What a scene file says about the light of a world: a uniform one, a gradient or nothing."""
    if world is None:
        return {}
    for data in (world, world.node_tree):
        if data is not None and data.animation_data and data.animation_data.action:
            warnings.append("the animation of the world is lost, it stays as in the first frame")
    if world.node_tree is None or not getattr(world, "use_nodes", True):
        return {"environment": list(world.color)}
    outputs = sorted((n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD"), key=lambda n: not n.is_active_output)
    node, _ = source(outputs[0].inputs["Surface"]) if outputs else (None, None)
    if node is None:
        return {"environment": [0.0, 0.0, 0.0]}
    if node.type != "BACKGROUND" or node.inputs["Strength"].is_linked:
        warnings.append("the world is left out, only a plain Background node is supported")
        return {}
    strength = node.inputs["Strength"].default_value
    ramp, _ = source(node.inputs["Color"])
    if ramp is None:
        return {"environment": [c * strength for c in node.inputs["Color"].default_value[:3]]}
    factor = height_factor(ramp.inputs[0]) if ramp.type == "VALTORGB" else None
    gradient = None
    if factor is not None and factor[0] != 0:
        stops = [(e.position, [c * strength for c in e.color[:3]]) for e in ramp.color_ramp.elements]
        if len(stops) > 1 and stops[0][0] < stops[-1][0]:
            gradient = ramp_gradient(stops, factor)
        if gradient and (len(stops) > 2 or ramp.color_ramp.interpolation != "LINEAR"):
            warnings.append("the world is a gradient between the first and the last colour of its ramp only")
    if gradient is None:
        warnings.append("the world is left out, only one colour or a colour ramp over the height (Generated, Z) is supported")
        return {}
    return {"environment_map": {"gradient": gradient}}


def usable_image(node, what, warnings):
    """Whether the image of a texture node can be written; says what is lost."""
    if node.image is None:
        return False
    if node.image.source not in ("FILE", "GENERATED"):
        warnings.append(f"{what}: the image is left out, only single images are supported")
        return False
    mapping, _ = source(node.inputs["Vector"])
    if mapping is not None and mapping.type not in ("UVMAP", "TEX_COORD"):
        warnings.append(f"{what}: the image follows the plain texture coordinates, the {mapping.name} node is lost")
    return True


def material_images(material, warnings):
    """The entry of a material for a scene file, with (image, keep_alpha) in place of the names of textures."""
    shader = principled(material)
    if shader is None:
        return {}
    entry = {}
    alpha_node, _ = source(shader.inputs.get("Alpha"))
    for name, (factor, one, key, channel) in IMAGE_INPUTS.items():
        what = f"{material.name}, {name}"
        node, output = source(shader.inputs[name])
        if node is None:
            continue
        if node.type in ("SEPARATE_COLOR", "SEPRGB") and channel is not None:
            if output.name not in (channel, channel[0]):
                warnings.append(f"{what}: the image is left out, it has to be the {channel.lower()} channel")
                continue
            node, output = source(node.inputs[0])
        if node is None or node.type != "TEX_IMAGE" or output.name != "Color":
            warnings.append(f"{what}: left out, only an image that is connected directly is supported")
            continue
        if usable_image(node, what, warnings):
            entry[factor] = one
            entry[key] = (node.image, channel is None and alpha_node is node)
    what = f"{material.name}, Normal"
    node, _ = source(shader.inputs["Normal"])
    if node is not None:
        image, _ = source(node.inputs["Color"]) if node.type == "NORMAL_MAP" else (None, None)
        if image is None or image.type != "TEX_IMAGE" or node.space != "TANGENT":
            warnings.append(f"{what}: left out, only an image behind a Normal Map node in tangent space is supported")
        elif usable_image(image, what, warnings):
            entry["normal_strength"] = node.inputs["Strength"].default_value
            entry["normal_texture"] = (image.image, False)
    for name in ("Emission Color", "Transmission Weight", "Coat Weight"):
        if source(shader.inputs.get(name))[0] is not None:
            warnings.append(f"{material.name}, {name}: what is connected there is left out")
    return entry


def file_stem(name, taken):
    """A file name for an image that no other one has, whatever the case of its letters."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", re.sub(r"\.[A-Za-z0-9]{2,4}$", "", name)) or "image"
    candidate, count = stem, 1
    while candidate.lower() in taken:
        count += 1
        candidate = f"{stem}_{count}"
    taken.add(candidate.lower())
    return candidate


def write_image(bpy, image, keep_alpha, path):
    """Writes an image as PNG and returns its colour space as a scene file calls it."""
    import numpy as np

    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)  # of byte images as in the file, of others linear
    image.pixels.foreach_get(pixels)
    data = image.colorspace_settings.is_data
    linear = data or image.colorspace_settings.name.startswith("Linear")
    if image.is_float and not data:
        color = np.clip(pixels.reshape(-1, 4)[:, :3], 0, 1)
        pixels.reshape(-1, 4)[:, :3] = np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)
        linear = False
    if not keep_alpha:  # which would punch holes that Blender does not show
        pixels[3::4] = 1
    copy = bpy.data.images.new("sora_export", width, height, alpha=True)
    copy.alpha_mode = "CHANNEL_PACKED"  # colours stay what they are where nothing is opaque
    copy.pixels.foreach_set(np.clip(pixels, 0, 1))
    copy.file_format = "PNG"
    copy.filepath_raw = str(path)
    copy.save()
    bpy.data.images.remove(copy)
    return "linear" if linear else "srgb"


def drawn_materials(bpy, warnings):
    """The materials of everything that is rendered, by name."""
    found = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        used = {p.material_index for p in obj.data.polygons}
        materials = [slot.material for i, slot in enumerate(obj.material_slots) if i in used and slot.material]
        found.update((m.name, m) for m in materials)
        layers = obj.data.uv_layers
        if len(layers) > 1 and not layers[0].active_render:
            warnings.append(f"{obj.name}: images follow its first UV map, not the one that is active for rendering")
    return dict(sorted(found.items()))


def export_textures(bpy, folder, warnings):
    """Writes the images of all materials; returns the `textures` and `materials` of a scene file."""
    textures, materials, names, taken = {}, {}, {}, set()
    for material in drawn_materials(bpy, warnings).values():
        entry = material_images(material, warnings)
        for key, value in list(entry.items()):
            if not isinstance(value, tuple):
                continue
            image, keep_alpha = value
            identity = (image.name_full, keep_alpha)
            if identity not in names:
                if 0 in image.size or not image.has_data and not len(image.pixels):
                    warnings.append(f"{material.name}: the image {image.name} cannot be read")
                    names[identity] = None
                else:
                    folder.mkdir(exist_ok=True)
                    stem = names[identity] = file_stem(image.name, taken)
                    space = write_image(bpy, image, keep_alpha, folder / f"{stem}.png")
                    textures[stem] = {"image": f"{folder.name}/{stem}.png", "color_space": space}
            if names[identity] is None:
                entry.pop(key)
                entry.pop("normal_strength" if key == "normal_texture" else key.removesuffix("_tex"), None)
            else:
                entry[key] = names[identity]
        if any(key.endswith(("_tex", "_texture")) for key in entry):
            materials[material.name] = entry
    return textures, materials


# What --bake-procedural makes images of. The first three make it bake; an image on any of the four is baked again if
# its mesh gets other UVs.
PROCEDURAL_INPUTS = ("Base Color", "Roughness", "Normal")
BAKED_INPUTS = ("Base Color", "Roughness", "Metallic", "Normal")


def plain_image(node):
    """Whether an image can be written and lies on the mesh by its UVs alone."""
    if node is None or node.type != "TEX_IMAGE" or not usable_image(node, "", []):
        return False
    mapping, output = source(node.inputs["Vector"])
    return mapping is None or mapping.type == "UVMAP" or (mapping.type == "TEX_COORD" and output.name == "UV")


def writable_image(shader, name):
    """Whether material_images() writes what is connected to an input of a Principled BSDF."""
    node, output = source(shader.inputs[name])
    if node is None:
        return False
    if name == "Normal":
        if node.type != "NORMAL_MAP" or node.space != "TANGENT":
            return False
        node, _ = source(node.inputs["Color"])
        return plain_image(node)
    channel = IMAGE_INPUTS[name][3]
    if node.type in ("SEPARATE_COLOR", "SEPRGB") and channel is not None:
        if output.name not in (channel, channel[0]):
            return False
        node, output = source(node.inputs[0])
    return plain_image(node) and output.name == "Color"


def procedural_inputs(material):
    """The inputs of a material that only baking carries over."""
    shader = principled(material)
    if shader is None:
        return []
    return [name for name in PROCEDURAL_INPUTS
            if source(shader.inputs[name])[0] is not None and not writable_image(shader, name)]


def used_materials(obj):
    """The materials of an object that something of it is drawn with."""
    used = {p.material_index for p in obj.data.polygons} if obj.type == "MESH" else range(len(obj.material_slots))
    return list({slot.material.name: slot.material for i, slot in enumerate(obj.material_slots)
                 if i in used and slot.material}.values())


def uvs_fit(mesh):
    """Whether a mesh has UVs, and its first ones stay within the image."""
    if not mesh.uv_layers:
        return False
    values = [0.0] * (2 * len(mesh.loops))
    mesh.uv_layers[0].uv.foreach_get("vector", values)
    return all(-1e-4 <= v <= 1 + 1e-4 for v in values)


@contextlib.contextmanager
def ready_to_bake(bpy, obj):
    """Makes an object the only one that is selected and rendered, shown wherever it was hidden, with Cycles as the
    engine. Puts everything back afterwards."""
    scene, layer = bpy.context.scene, bpy.context.view_layer
    active = layer.objects.active
    selected = [o for o in layer.objects if o.select_get()]
    rendered = [(o, o.hide_render) for o in scene.objects]
    settings = [(owner, name, getattr(owner, name)) for owner, name in (
        (scene.render, "engine"), (scene.cycles, "samples"), (scene.cycles, "use_denoising"),
        (scene.render.bake, "use_multires"))]
    linked = False

    def link():
        nonlocal linked
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
            linked = True
        layer.update()

    if obj.name not in layer.objects:
        link()
    flags = obj.hide_viewport, obj.hide_get(), obj.hide_select
    try:
        obj.hide_viewport = obj.hide_select = False
        obj.hide_set(False)
        if not obj.visible_get():  # by a collection
            link()
        for other, _ in rendered:
            other.hide_render = other != obj
        for other in selected:
            other.select_set(False)
        obj.select_set(True)
        layer.objects.active = obj
        scene.render.engine = "CYCLES"
        scene.cycles.samples, scene.cycles.use_denoising, scene.render.bake.use_multires = 8, False, False
        yield
    finally:
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for owner, name, value in settings:
            setattr(owner, name, value)
        for other, hidden in rendered:
            other.hide_render = hidden
        obj.select_set(False)
        obj.hide_set(flags[1])
        obj.hide_viewport, obj.hide_select = flags[0], flags[2]
        if linked:
            scene.collection.objects.unlink(obj)
        layer.update()
        for other in selected:
            other.select_set(True)
        layer.objects.active = active


def bake_channel(bpy, materials, images, channel, spare):
    """One bake of all materials of the active object: `images` (material name -> image) get `channel`, an input of
    their Principled BSDF, the others bake into `spare`, as Cycles wants an image in every material."""
    added, surfaces = [], []  # (tree, node, node that was active), (surface input, socket that fed it)
    try:
        for material in materials:
            tree = material.node_tree
            before = tree.nodes.active
            target = tree.nodes.new("ShaderNodeTexImage")
            added.append((tree, target, before))
            target.image = images.get(material.name, spare)
            tree.nodes.active = target
            if material.name in images and channel != "Normal":
                # As the emission of the surface, the value comes out as it is, whatever the material is made of.
                value = principled(material).inputs[channel].links[0].from_socket
                surface = surface_output(material).inputs["Surface"]
                emission = tree.nodes.new("ShaderNodeEmission")
                added.append((tree, emission, before))
                surfaces.append((tree, surface, surface.links[0].from_socket))
                tree.links.new(value, emission.inputs["Color"])
                tree.links.new(emission.outputs["Emission"], surface)
        result = bpy.ops.object.bake(
            type="NORMAL" if channel == "Normal" else "EMIT", target="IMAGE_TEXTURES", save_mode="INTERNAL", margin=16,
            margin_type="EXTEND", use_clear=True, use_selected_to_active=False, use_split_materials=False,
            use_automatic_name=False, uv_layer="", normal_space="TANGENT", normal_r="POS_X", normal_g="POS_Y",
            normal_b="POS_Z")
        if "FINISHED" not in result:
            raise RuntimeError("Cycles did not finish")
    finally:
        for tree, surface, original in surfaces:
            tree.links.new(original, surface)
        for tree, node, before in reversed(added):
            tree.nodes.remove(node)
            tree.nodes.active = before


def connect_image(material, name, image, carries_alpha):
    """Puts an image in the place of what was connected to an input."""
    tree, shader = material.node_tree, principled(material)
    socket = shader.inputs[name]
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    for link in list(socket.links):
        tree.links.remove(link)
    if name == "Normal":
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.space = "TANGENT"
        normal.inputs["Strength"].default_value = 1
        tree.links.new(node.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], socket)
    else:
        tree.links.new(node.outputs["Color"], socket)
    if carries_alpha:
        tree.links.new(node.outputs["Alpha"], shader.inputs["Alpha"])


def bake_mesh(bpy, obj, wanted, resolution, unwrap, warnings):
    """Bakes `wanted` (material name -> inputs) of an object and connects the images; returns the names of the
    materials. With `unwrap` the mesh gets new UVs, which replace all others. If that fails, the nodes and UVs
    stay as they are, though another UV map may be active and hidden faces may be shown."""
    import numpy as np

    mesh = obj.data
    materials = list({s.material.name: s.material for s in obj.material_slots if s.material}.values())
    layers = [layer.name for layer in mesh.uv_layers]
    rendered = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    # What is to bake: channel -> material name -> image. "Alpha" goes into the alpha channel of the base colour.
    channels, made, new = {}, [], None
    for material in materials:
        shader = principled(material)
        inputs = wanted.get(material.name, [])
        alpha = source(shader.inputs["Alpha"])[0] if "Base Color" in inputs else None
        carried = alpha is not None and alpha == source(shader.inputs["Base Color"])[0] and alpha.type == "TEX_IMAGE"
        for name in inputs + (["Alpha"] if carried else []):
            color = name == "Base Color"
            image = bpy.data.images.new(f"{material.name}_{name.lower().replace(' ', '_')}", resolution, resolution,
                                        alpha=True, is_data=not color)
            image.alpha_mode = "CHANNEL_PACKED"
            channels.setdefault(name, {})[material.name] = image
            made.append(image)
    spare = bpy.data.images.new("sora_spare", 4, 4, is_data=True)
    try:
        with ready_to_bake(bpy, obj):
            if unwrap:
                if len(layers) >= 8:
                    raise RuntimeError("the mesh has no room for another UV map")
                new = mesh.uv_layers.new(name="sora_bake").name
                mesh.uv_layers.active = mesh.uv_layers[new]  # to bake into, while the nodes still follow `rendered`
                if rendered:
                    mesh.uv_layers[rendered].active_render = True
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.reveal()
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.01)
                bpy.ops.object.mode_set(mode="OBJECT")
            else:
                mesh.uv_layers.active_index = 0
            for channel, images in channels.items():
                bake_channel(bpy, materials, images, channel, spare)
    except Exception as error:  # whatever Blender raises, the export goes on with the nodes as they are
        for name in wanted:
            warnings.append(f"{name}: not baked, {str(error).strip()}")
        for image in made:
            bpy.data.images.remove(image)
        if new in mesh.uv_layers.keys():
            mesh.uv_layers.remove(mesh.uv_layers[new])
        return []
    finally:
        bpy.data.images.remove(spare)
    for name, alpha in channels.pop("Alpha", {}).items():
        color = channels["Base Color"][name]
        pixels, values = (np.empty(4 * resolution ** 2, dtype=np.float32) for _ in range(2))
        color.pixels.foreach_get(pixels)
        alpha.pixels.foreach_get(values)
        pixels[3::4] = values[0::4]
        color.pixels.foreach_set(pixels)
        bpy.data.images.remove(alpha)
        channels.setdefault("carried", {})[name] = color
    carried = channels.pop("carried", {})
    for channel, images in channels.items():
        for material in materials:
            if material.name in images:
                images[material.name].pack()  # or Blender may drop the pixels of an image that has no file
                alpha = channel == "Base Color" and material.name in carried
                connect_image(material, channel, images[material.name], alpha)
    if unwrap:
        for name in layers:
            mesh.uv_layers.remove(mesh.uv_layers[name])
    # The export writes the first UV map, so the images are to follow that one in Blender, too.
    mesh.uv_layers[0].active_render = True
    mesh.uv_layers.active_index = 0
    return list(wanted)


@contextlib.contextmanager
def object_mode(bpy):
    """Leaves edit and other modes, in which the data of an object cannot be changed, for a while."""
    active = bpy.context.view_layer.objects.active
    mode = active.mode if active else "OBJECT"
    if mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        yield
    finally:
        if mode != "OBJECT":
            bpy.context.view_layer.objects.active = active
            bpy.ops.object.mode_set(mode=mode)


def bake_procedural(bpy, resolution, warnings):
    """Replaces what is procedural in the materials of the drawn meshes by baked images; returns the materials."""
    drawn = [o for o in bpy.context.scene.objects if not o.hide_render and hasattr(o, "material_slots")]
    meshes = [o for o in drawn if o.type == "MESH"]
    for obj in drawn:
        if obj.type != "MESH" and any(procedural_inputs(m) for m in used_materials(obj)):
            warnings.append(f"{obj.name}: not baked, only meshes are")
    for name in sorted({m.name for o in meshes for m in used_materials(o) if principled(m) is None}):
        warnings.append(f"{name}: not baked, its surface is not a Principled BSDF")
    needing = [o for o in meshes if any(procedural_inputs(m) for m in used_materials(o))]
    # Only objects that look alike may keep sharing a mesh, which gets UVs and materials for their images.
    shared = {o.data for o in needing}
    for obj in meshes:
        own = obj.modifiers or any(s.link != "DATA" for s in obj.material_slots)
        if own and obj.data in shared and obj.data.users > 1:
            obj.data = obj.data.copy()
    groups = {}  # mesh, or another object -> the objects that show it
    for obj in drawn:
        groups.setdefault(obj.data if obj.type == "MESH" else obj, []).append(obj)
    users = {}
    for key, objects in groups.items():
        for material in (m for o in objects for m in used_materials(o)):
            users.setdefault(material.name, set()).add(key)
    jobs = []  # (object, material name -> inputs, unwrap)
    for mesh in dict.fromkeys(o.data for o in needing):
        obj = groups[mesh][0]
        unwrap = not uvs_fit(mesh)
        # Also where the images so far follow another UV map than the one that is exported.
        redo = unwrap or not mesh.uv_layers[0].active_render
        wanted = {}
        for material in used_materials(obj):
            shader = principled(material)
            if shader is None:
                continue
            procedural = procedural_inputs(material)
            if procedural and source(shader.inputs["Metallic"])[0] is not None \
                    and not writable_image(shader, "Metallic"):
                procedural.append("Metallic")  # along with the others; on its own it does not make a material bake
            inputs = [n for n in BAKED_INPUTS if n in procedural or redo and writable_image(shader, n)]
            if inputs:
                wanted[material] = inputs
        jobs.append((obj, wanted, unwrap))
    # All copies are made before the first bake changes a material.
    for i, (obj, wanted, unwrap) in enumerate(jobs):
        named = {}
        for material, inputs in wanted.items():
            if any(curve for curve in curves(material.node_tree)
                   if not curve.data_path.startswith(f'nodes["{principled(material).name}"]')):
                warnings.append(f"{material.name}: the animation of its nodes is lost, it is baked as in the first frame")
            if len(groups[obj.data]) > 1 and any(n.type == "OBJECT_INFO" for n in material.node_tree.nodes):
                warnings.append(f"{material.name}: objects that share a mesh share what is baked of Object Info, too")
            own = material
            if len(users[material.name]) > 1:  # the last one that is left keeps the original
                users[material.name].discard(obj.data)
                own = material.copy()
                for slot in obj.material_slots:
                    if slot.material == material:
                        slot.material = own
            named[own.name] = inputs
        jobs[i] = (obj, named, unwrap)
    baked = []
    for obj, wanted, unwrap in jobs:
        baked += bake_mesh(bpy, obj, wanted, resolution, unwrap, warnings)
    return baked


def camera_shot(bpy, frame_start, frame_end):
    """The camera at the first frame and whether it ever changes."""
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None:
        return None, False
    states = []
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        m = camera.matrix_world
        position = m.translation
        forward = -m.col[2].to_3d().normalized()
        up = m.col[1].to_3d().normalized()
        corners = camera.data.view_frame(scene=scene)
        # With a shifted lens the frame lies beside the axis, but it is as high as before.
        tan_half = (max(c.y for c in corners) - min(c.y for c in corners)) / 2 / abs(corners[0].z)
        states.append({"position": to_y_up(position), "target": to_y_up(position + forward), "up": to_y_up(up),
                       "vfov_deg": math.degrees(2 * math.atan(tan_half))})
    scene.frame_set(frame_start)
    flat = [[x for v in s.values() for x in (v if isinstance(v, list) else [v])] for s in states]
    moving = any(abs(a - b) > 1e-5 for other in flat[1:] for a, b in zip(flat[0], other))
    return states[0], moving


def export(args):
    import bpy

    scene = bpy.context.scene
    if args.frame_start is not None:
        scene.frame_start = args.frame_start
    if args.frame_end is not None:
        scene.frame_end = args.frame_end
    start, end = scene.frame_start, scene.frame_end
    if end < start:
        raise SystemExit("export_blender_to_sora.py: the frame range is empty")
    fps = scene.render.fps / scene.render.fps_base
    name = args.name or Path(bpy.data.filepath).stem or "scene"
    args.out.mkdir(parents=True, exist_ok=True)
    warnings = []
    if scene.camera is None:
        warnings.append("no active camera")
    elif scene.camera.data.type != "PERSP":
        warnings.append("only perspective cameras are supported")
    elif scene.camera.data.shift_x or scene.camera.data.shift_y:
        warnings.append("the shift of the camera's lens is lost")
    visibility = take_visibility(bpy, start, end, fps)
    hide_unrendered(bpy)
    # sora-cli takes the first camera of the file, so the others must not be in it.
    for obj in [o for o in scene.objects if o.type == "CAMERA" and o != scene.camera]:
        obj.hide_render = True
    scene.frame_set(start)
    camera, camera_moves = camera_shot(bpy, start, end)
    fill_materials(bpy)
    # Before modifiers are applied, which changes what procedural textures see, and before the tracks are taken, since
    # baking copies materials that are shared.
    baked = []
    if args.bake_procedural:
        with object_mode(bpy):
            baked = bake_procedural(bpy, args.bake_res, warnings)
    material_tracks = take_material_tracks(bpy, start, end, fps, warnings)
    apply = prepare_shape_keys(bpy, start, end, warnings)
    scene.frame_set(start)
    lights = convert_lights(bpy, warnings, visibility)
    light = world_light(scene.world, warnings)
    if not lights and not light:
        warnings.append("no light; emissive materials, or else a uniform environment, light the scene")

    textures, materials = export_textures(bpy, args.out / f"{name}_textures", warnings)
    materials.update((lamp["material"], {"camera_visible": False}) for lamp in lights)

    glb = args.out / f"{name}.glb"
    options = {
        "filepath": str(glb), "export_format": "GLB", "use_renderable": True, "export_cameras": True,
        "export_lights": False, "export_yup": True, "export_apply": apply, "export_skins": True,
        "export_morph": True, "export_morph_normal": True, "export_morph_animation": True,
        "export_animations": True, "export_animation_mode": "SCENE",
        "export_frame_range": True, "export_force_sampling": True, "export_anim_slide_to_zero": True,
        "export_image_format": "NONE",
    }
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in options.items() if k in known})
    drawn = {o.name for o in scene.objects if not o.hide_render}
    finish_glb(glb, {thing: track for thing, track in visibility.items() if thing in drawn}, warnings, material_tracks)

    # Values in a shot file win on every frame, so a moving camera stays out of it.
    shot = {"exposure_ev": scene.view_settings.exposure, "fps": fps}
    if camera and not camera_moves:
        shot["camera"] = camera
    (args.out / f"{name}.sora_shot.json").write_text(json.dumps(shot, indent=2) + "\n")
    scene_file = args.out / f"{name}.scene.json"
    look = {"look": {"tone_map": "standard"}} if scene.view_settings.view_transform == "Standard" else {}
    document = {"gltf": glb.name, **light, **look, "textures": textures, "materials": materials}
    document = {key: value for key, value in document.items() if value}
    if len(document) > 1:
        scene_file.write_text(json.dumps(document, indent=2) + "\n")
    else:
        scene_file.unlink(missing_ok=True)  # of an export before
    report = {
        "glb": glb.name, "scene_file": scene_file.name if len(document) > 1 else None, "textures": len(textures),
        "fps": fps, "frame_start": start, "frame_end": end, "sora_frames": end - start + 1,
        "width": scene.render.resolution_x * scene.render.resolution_percentage // 100,
        "height": scene.render.resolution_y * scene.render.resolution_percentage // 100,
        "camera_animated": camera_moves, "lights": lights, "warnings": warnings,
    }
    if args.bake_procedural:
        report["baked"] = baked
    (args.out / f"{name}.export.json").write_text(json.dumps(report, indent=2) + "\n")
    for warning in warnings:
        print(f"export_blender_to_sora.py: {warning}", file=sys.stderr)
    scene_option = f"--scene-file {scene_file}" if len(document) > 1 else f"--gltf {glb}"
    print(f"render with: sora-cli {scene_option} --shot-json {args.out / f'{name}.sora_shot.json'} "
          f"--frames {report['sora_frames']} --width {report['width']} --height {report['height']} "
          f"--out <dir>/{name}.png")


if __name__ == "__main__":
    export(parse_args(sys.argv))
