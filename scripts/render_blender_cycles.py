"""Renders a scene exported by `sora-cli --export-scene-json` with Blender Cycles on Metal.

    blender --background --factory-startup --python-exit-code 1 \\
        --python scripts/render_blender_cycles.py -- --scene-json scene.json --out-dir out

Writes frame_NNNN.bin (linear float32 RGB, same layout as sora-cli --out-hdr),
frame_NNNN.png (sora's AgX) and result.json. `frame_ms` covers scene sync, path tracing and
denoising only; startup, scene setup and file output are outside it, but inside the process wall
time that bench_vs_blender.py reports as `wall_ms_per_frame`.

Image definition follows docs/RENDERING_CONTRACT.md as far as Cycles nodes allow: box filter,
no clamping, no adaptive sampling, one-sided emitters, single-scatter GGX. A small difference
from sora's dielectric BRDF remains (see new_material); the harness measures that residual.
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sora_image  # noqa: E402

MAX_SEED = 2147483647  # Cycles stores the seed as a signed 32-bit integer

# sora is right-handed Y-up, Blender right-handed Z-up: (x, y, z) -> (x, -z, y).
TO_BLENDER = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--frames", type=int, nargs="+", help="track frames to render, default: all")
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def cycles_bounces(max_bounces):
    """sora counts scattering events; Cycles counts bounces after the first hit, so one fewer."""
    if max_bounces < 1:
        raise ValueError("max_bounces must be at least 1: Cycles always lights the first hit")
    return max_bounces - 1


def frames_to_render(args, track_length):
    frames = args.frames if args.frames is not None else list(range(track_length))
    if not frames or min(frames) < 0 or max(frames) >= track_length:
        raise ValueError(f"--frames must be in [0, {track_length - 1}]")
    if args.seed < 0 or args.seed + max(frames) > MAX_SEED:
        raise ValueError(f"--seed plus the frame number must be in [0, {MAX_SEED}]")
    return frames


def principled(nodes, data, base_color, metallic):
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.distribution = "GGX"
    shader.inputs["Base Color"].default_value = (*base_color, 1.0)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = data["roughness"]
    shader.inputs["IOR"].default_value = data["ior"]
    shader.inputs["Specular IOR Level"].default_value = 0.5 * data["specular"]  # 0.5 = the IOR's own F0
    return shader


def new_material(name, data):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    nodes, links = tree.nodes, tree.links
    output = nodes.new("ShaderNodeOutputMaterial")

    emission = data["emission"]
    if any(v > 0 for v in emission):
        # Front side only: the back of an emitter is black.
        strength = max(emission)
        shader = nodes.new("ShaderNodeEmission")
        shader.inputs["Color"].default_value = (*[v / strength for v in emission], 1.0)
        geometry = nodes.new("ShaderNodeNewGeometry")
        front = nodes.new("ShaderNodeMath")
        front.operation = "SUBTRACT"
        front.inputs[0].default_value = 1.0
        links.new(geometry.outputs["Backfacing"], front.inputs[1])
        scale = nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = strength
        links.new(front.outputs[0], scale.inputs[0])
        links.new(scale.outputs[0], shader.inputs["Strength"])
        material.cycles.emission_sampling = "FRONT"
        links.new(shader.outputs[0], output.inputs["Surface"])
    elif data["specular"] == 0 and data["metallic"] == 0:
        shader = nodes.new("ShaderNodeBsdfDiffuse")  # exactly Lambert
        shader.inputs["Color"].default_value = (*data["base_color"], 1.0)
        shader.inputs["Roughness"].default_value = 0.0
        links.new(shader.outputs[0], output.inputs["Surface"])
    elif data["metallic"] == 1:
        # F82 with a white tint is plain Schlick towards white: sora's conductor Fresnel.
        shader = principled(nodes, data, data["base_color"], metallic=1.0)
        links.new(shader.outputs[0], output.inputs["Surface"])
    elif data["metallic"] == 0:
        # Principled scales its diffuse by the specular albedo once; sora multiplies by
        # (1 - Fd(cos_i)) (1 - Fd(cos_o)). Build the two lobes apart: specular is Principled over a
        # black base, diffuse is Lambert with sora's factor. cos_o is exact; a shader cannot see
        # cos_i, so that term is its cosine-weighted hemisphere mean.
        r0 = ((data["ior"] - 1) / (data["ior"] + 1)) ** 2
        specular = data["specular"]
        mean_in = 1 - specular * (r0 + (1 - r0) / 21)

        def math_node(operation, a, b):
            node = nodes.new("ShaderNodeMath")
            node.operation = operation
            for socket, value in zip(node.inputs, (a, b)):
                if isinstance(value, (int, float)):
                    socket.default_value = value
                else:
                    links.new(value, socket)
            return node.outputs[0]

        geometry = nodes.new("ShaderNodeNewGeometry")
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        links.new(geometry.outputs["Normal"], dot.inputs[0])
        links.new(geometry.outputs["Incoming"], dot.inputs[1])
        cosine = math_node("MINIMUM", math_node("MAXIMUM", dot.outputs["Value"], 0.0), 1.0)
        weight = math_node("POWER", math_node("SUBTRACT", 1.0, cosine), 5.0)
        fresnel = math_node("MULTIPLY", math_node("ADD", math_node("MULTIPLY", weight, 1 - r0), r0), specular)
        factor = math_node("MULTIPLY", math_node("SUBTRACT", 1.0, fresnel), mean_in)

        color = nodes.new("ShaderNodeVectorMath")
        color.operation = "SCALE"
        color.inputs[0].default_value = data["base_color"]
        links.new(factor, color.inputs["Scale"])
        diffuse = nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Roughness"].default_value = 0.0
        links.new(color.outputs[0], diffuse.inputs["Color"])

        add = nodes.new("ShaderNodeAddShader")
        links.new(diffuse.outputs[0], add.inputs[0])
        links.new(principled(nodes, data, (0, 0, 0), metallic=0.0).outputs[0], add.inputs[1])
        links.new(add.outputs[0], output.inputs["Surface"])
    else:
        raise RuntimeError("partially metallic materials are not mapped")
    return material


def new_mesh(name, data, material):
    positions = data["positions"]
    indices = data["indices"]
    faces = [indices[i:i + 3] for i in range(0, len(indices), 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions, [], faces)
    mesh.update()
    if data["normals"]:
        mesh.shade_smooth()
        mesh.normals_split_custom_set_from_vertices(data["normals"])
    else:
        mesh.shade_flat()
    mesh.materials.append(material)
    return mesh


def build_scene(data):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    materials = [None if m is None else new_material(f"mat{i}", m) for i, m in enumerate(data["materials"])]
    meshes = {}  # (mesh, material) -> datablock shared by instances
    for index, instance in enumerate(data["instances"]):
        key = (instance["mesh"], instance["material"])
        if key not in meshes:
            meshes[key] = new_mesh(f"mesh{key[0]}_{key[1]}", data["meshes"][key[0]], materials[key[1]])
        c0, c1, c2, t = instance["columns"]
        world = Matrix(((c0[0], c1[0], c2[0], t[0]), (c0[1], c1[1], c2[1], t[1]),
                        (c0[2], c1[2], c2[2], t[2]), (0, 0, 0, 1)))
        obj = bpy.data.objects.new(f"inst{index}", meshes[key])
        obj.matrix_world = TO_BLENDER @ world
        scene.collection.objects.link(obj)

    # matrix_world is stored as location / rotation / scale: refuse anything that does not survive that.
    bpy.context.view_layer.update()
    for index, instance in enumerate(data["instances"]):
        c0, c1, c2, t = instance["columns"]
        obj = scene.collection.objects[f"inst{index}"]
        for local, expected in ((Vector((1, 0, 0)), c0), (Vector((0, 1, 0)), c1), (Vector((0, 0, 1)), c2)):
            want = TO_BLENDER @ Vector((expected[0] + t[0], expected[1] + t[1], expected[2] + t[2]))
            if (obj.matrix_world @ local - want).length > 1e-4:
                raise RuntimeError(f"instance {index}: transform is not representable (shear)")

    world = bpy.data.worlds.new("environment")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = (*data["environment"], 1.0)
    background.inputs["Strength"].default_value = 1.0

    camera = bpy.data.cameras.new("camera")
    camera.sensor_fit = "VERTICAL"
    camera.clip_start = 1e-3
    camera.clip_end = 1e4
    camera_object = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    return scene, camera_object


def place_camera(camera_object, view):
    position, target, up = (Vector(view[k]) for k in ("position", "target", "up"))
    forward = (target - position).normalized()
    right = forward.cross(up).normalized()
    true_up = right.cross(forward)
    # A Blender camera looks along -Z with +Y up.
    basis = Matrix((right, true_up, -forward)).transposed().to_4x4()
    basis.translation = position
    camera_object.matrix_world = TO_BLENDER @ basis
    camera_object.data.angle_y = math.radians(view["vfov_deg"])


def configure_cycles(scene, data, args):
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "METAL"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "METAL"
    used = [d.name for d in preferences.devices if d.use]
    if not used:
        raise RuntimeError("no Metal GPU device: refusing to measure a CPU render")

    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    cycles.device = "GPU"
    cycles.samples = args.spp
    cycles.use_adaptive_sampling = args.adaptive
    cycles.seed = args.seed
    cycles.use_animated_seed = False  # the seed is set per frame below
    bounces = cycles_bounces(data["max_bounces"])
    for name in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
                 "transparent_max_bounces"):
        setattr(cycles, name, bounces)
    cycles.sample_clamp_direct = 0.0
    cycles.sample_clamp_indirect = 0.0
    cycles.blur_glossy = 0.0
    cycles.light_sampling_threshold = 0.0
    cycles.caustics_reflective = True
    cycles.pixel_filter_type = "BOX"
    cycles.filter_width = 1.0
    cycles.use_denoising = args.denoise
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.denoising_use_gpu = True
    cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cycles.denoising_prefilter = "ACCURATE"

    render = scene.render
    render.resolution_x = data["width"]
    render.resolution_y = data["height"]
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.use_persistent_data = True
    render.film_transparent = False
    render.use_motion_blur = False
    render.use_compositing = False
    render.use_sequencer = False
    render.dither_intensity = 0.0
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return used


def read_linear(exr_path, width, height):
    image = bpy.data.images.load(exr_path)
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1, :, :3].copy()  # Blender rows are bottom-up


def main():
    args = parse_args()
    with open(args.scene_json) as f:
        data = json.load(f)
    frames = frames_to_render(args, len(data["cameras"]))
    cycles_bounces(data["max_bounces"])  # refuse before any work
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    width, height = data["width"], data["height"]

    started = time.perf_counter()
    scene, camera_object = build_scene(data)
    devices = configure_cycles(scene, data, args)
    setup_ms = (time.perf_counter() - started) * 1e3

    frame_ms, outputs = [], []
    exr_path = os.path.join(out_dir, "frame.exr")
    for k in frames:
        start = time.perf_counter()
        place_camera(camera_object, data["cameras"][k])
        cycles = scene.cycles
        cycles.seed = args.seed + k
        bpy.ops.render.render(write_still=False)
        frame_ms.append((time.perf_counter() - start) * 1e3)

        # File output is outside the timed region.
        bpy.data.images["Render Result"].save_render(exr_path, scene=scene)
        linear = read_linear(exr_path, width, height)
        name = f"frame_{k:04d}"
        sora_image.save_hdr(os.path.join(out_dir, name + ".bin"), linear)
        sora_image.write_png(os.path.join(out_dir, name + ".png"),
                             sora_image.to_u8(sora_image.tonemap_agx(linear, data["exposure_ev"])))
        outputs.append(name)
    os.remove(exr_path)

    result = {
        "blender_version": bpy.app.version_string,
        "devices": devices,
        "spp": args.spp,
        "denoise": args.denoise,
        "adaptive": args.adaptive,
        "seed": args.seed,
        "max_bounces": data["max_bounces"],
        "cycles_max_bounces": scene.cycles.max_bounces,
        "width": width,
        "height": height,
        "frames": frames,
        "outputs": outputs,
        "setup_ms": setup_ms,
        "frame_ms": frame_ms,
        "warmup_frame_ms": frame_ms[0],
        "steady_ms_per_frame": float(np.mean(frame_ms[1:])) if len(frame_ms) > 1 else None,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("RESULT", json.dumps({k: result[k] for k in ("spp", "denoise", "steady_ms_per_frame", "warmup_frame_ms")}))


if __name__ == "__main__":
    main()
