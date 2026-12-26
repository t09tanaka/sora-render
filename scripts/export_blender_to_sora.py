#!/usr/bin/env python3
"""Exports a .blend scene for `sora-cli --gltf`.

    blender -b scene.blend --python-exit-code 1 -P scripts/export_blender_to_sora.py -- --out <dir>

Writes <name>.glb (meshes, skins, animation, camera, PBR factors), <name>.sora_shot.json (for --shot-json)
and <name>.export.json (frame range, fps, converted lights and everything that was left out).

sora-render knows only emissive surfaces, so every light becomes an emissive mesh of the same power, which,
unlike a Blender light, the camera can see. Textures, morph targets and the world are not carried over.
"""
import argparse
import json
import math
import sys
from pathlib import Path

SORA_FPS = 24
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
    return parser.parse_args(argv)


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


def convert_lights(bpy, warnings):
    """Adds an emissive mesh for every visible light; returns what was made."""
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
        made.append({"name": obj.name, "type": light.type, "power": power, "radiance": radiance})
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
    if abs(fps - SORA_FPS) > 1e-3:
        warnings.append(f"the scene runs at {fps:g} fps; sora-cli shows time k / {SORA_FPS} s for frame k")
    if scene.camera is None:
        warnings.append("no active camera")
    elif scene.camera.data.type != "PERSP":
        warnings.append("only perspective cameras are supported")
    elif scene.camera.data.shift_x or scene.camera.data.shift_y:
        warnings.append("the shift of the camera's lens is lost")
    hide_unrendered(bpy)
    # sora-cli takes the first camera of the file, so the others must not be in it.
    for obj in [o for o in scene.objects if o.type == "CAMERA" and o != scene.camera]:
        obj.hide_render = True
    scene.frame_set(start)
    camera, camera_moves = camera_shot(bpy, start, end)
    fill_materials(bpy)
    lights = convert_lights(bpy, warnings)
    if not lights:
        warnings.append("no light; emissive materials, or else a uniform environment, light the scene")

    glb = args.out / f"{name}.glb"
    options = {
        "filepath": str(glb), "export_format": "GLB", "use_renderable": True, "export_cameras": True,
        "export_lights": False, "export_yup": True, "export_apply": True, "export_skins": True,
        "export_morph": False, "export_animations": True, "export_animation_mode": "SCENE",
        "export_frame_range": True, "export_force_sampling": True, "export_anim_slide_to_zero": True,
        "export_image_format": "NONE",
    }
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in options.items() if k in known})

    # Values in a shot file win on every frame, so a moving camera stays out of it.
    shot = {"exposure_ev": scene.view_settings.exposure}
    if camera and not camera_moves:
        shot["camera"] = camera
    (args.out / f"{name}.sora_shot.json").write_text(json.dumps(shot, indent=2) + "\n")
    report = {
        "glb": glb.name, "fps": fps, "frame_start": start, "frame_end": end,
        "sora_frames": int(math.floor((end - start) / fps * SORA_FPS + 1e-6)) + 1,
        "width": scene.render.resolution_x * scene.render.resolution_percentage // 100,
        "height": scene.render.resolution_y * scene.render.resolution_percentage // 100,
        "camera_animated": camera_moves, "lights": lights, "warnings": warnings,
    }
    (args.out / f"{name}.export.json").write_text(json.dumps(report, indent=2) + "\n")
    for warning in warnings:
        print(f"export_blender_to_sora.py: {warning}", file=sys.stderr)
    print(f"render with: sora-cli --gltf {glb} --shot-json {args.out / f'{name}.sora_shot.json'} "
          f"--frames {report['sora_frames']} --width {report['width']} --height {report['height']} "
          f"--out <dir>/{name}.png")


if __name__ == "__main__":
    export(parse_args(sys.argv))
