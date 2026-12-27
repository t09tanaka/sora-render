#!/usr/bin/env python3
"""Denoises EXR files of sora-cli with the OpenImageDenoise that comes with Blender (5.0 or later).

    sora-cli --scene cornell --spp 64 --out-exr beauty.exr --aov on
    python3 scripts/denoise_exr_blender.py beauty.exr denoised.exr [in2.exr out2.exr ...]

The inputs are linear images with the layers albedo.R/G/B and normal.X/Y/Z, the outputs R, G and B in
16-bit half. For builds without SORA_ENABLE_OIDN, where --denoise oidn does not exist.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

MAC_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", metavar="in.exr out.exr")
    parser.add_argument("--blender", default=os.environ.get("BLENDER") or shutil.which("blender") or MAC_BLENDER,
                        help="Blender to run, default: $BLENDER, blender on PATH, or the macOS application")
    parser.add_argument("--prefilter", choices=("accurate", "fast", "none"), default="accurate",
                        help="of the two guide images: accurate (default) denoises them first, fast takes them "
                             "as noisy, as --denoise oidn does, none takes them as free of noise")
    parser.add_argument("--color-only", action="store_true", help="ignore the layers, or do without them")
    args = parser.parse_args(argv)
    if len(args.files) % 2:
        parser.error("every input needs an output")
    return args


def denoise(args):
    """Runs inside Blender."""
    import bpy
    import numpy as np
    import OpenImageIO as oiio

    def read(path):
        source = oiio.ImageInput.open(path)
        if source is None:
            raise SystemExit(f"cannot read {path}: {oiio.geterror()}")
        names = list(source.spec().channelnames)
        pixels = source.read_image(oiio.FLOAT)
        source.close()

        def layer(*channels):
            if any(c not in names for c in channels):
                raise SystemExit(f"{path} has no channels {', '.join(channels)}; render it with --aov on")
            return pixels[:, :, [names.index(c) for c in channels]]

        color = layer("R", "G", "B")
        if args.color_only:
            return color, None, None
        return color, layer("albedo.R", "albedo.G", "albedo.B"), layer("normal.X", "normal.Y", "normal.Z")

    scene = bpy.context.scene
    tree = bpy.data.node_groups.new("Denoise", "CompositorNodeTree")
    scene.compositing_node_group = tree
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    node = tree.nodes.new("CompositorNodeDenoise")
    node.inputs["HDR"].default_value = True
    node.inputs["Prefilter"].default_value = args.prefilter.title()
    node.inputs["Quality"].default_value = "High"
    tree.links.new(node.outputs["Image"], tree.nodes.new("NodeGroupOutput").inputs["Image"])
    scene.render.resolution_percentage = 100
    output = scene.render.image_settings
    output.media_type = "IMAGE"
    output.file_format = "OPEN_EXR"
    output.color_mode = "RGB"
    output.color_depth = "32"

    def feed(socket, pixels):
        height, width, _ = pixels.shape
        image = bpy.data.images.new(socket, width=width, height=height, alpha=True, float_buffer=True)
        rgba = np.ones((height, width, 4), dtype=np.float32)
        rgba[:, :, :3] = pixels[::-1]  # Blender's rows run upwards
        image.pixels.foreach_set(rgba.ravel())
        source = tree.nodes.new("CompositorNodeImage")
        source.image = image
        tree.links.new(source.outputs["Image"], node.inputs[socket])
        return source, image

    with tempfile.TemporaryDirectory() as temp:
        for source_path, target_path in zip(args.files[::2], args.files[1::2]):
            color, albedo, normal = read(source_path)
            fed = [feed("Image", color)]
            if albedo is not None:
                fed += [feed("Albedo", albedo), feed("Normal", normal)]
            height, width, _ = color.shape
            scene.render.resolution_x, scene.render.resolution_y = width, height
            scene.render.filepath = os.path.join(temp, "denoised.exr")
            bpy.ops.render.render(write_still=True)
            for source, image in fed:
                tree.nodes.remove(source)
                bpy.data.images.remove(image)

            result = oiio.ImageInput.open(scene.render.filepath)
            pixels = np.clip(result.read_image(oiio.FLOAT)[:, :, :3], -65504.0, 65504.0)
            result.close()
            os.remove(scene.render.filepath)
            os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
            target = oiio.ImageOutput.create(target_path)
            if not (target and target.open(target_path, oiio.ImageSpec(width, height, 3, oiio.HALF))
                    and target.write_image(pixels) and target.close()):
                raise SystemExit(f"cannot write {target_path}: {oiio.geterror()}")
            print(f"denoised {source_path} -> {target_path}", flush=True)


def main():
    try:
        import bpy  # noqa: F401
    except ImportError:
        args = arguments(sys.argv[1:])  # reports mistakes before Blender starts
        if not shutil.which(args.blender):
            raise SystemExit(f"Blender not found at {args.blender}; give --blender")
        run = subprocess.run([args.blender, "--background", "--factory-startup", "--python-exit-code", "1",
                              "--python", os.path.abspath(__file__), "--", *sys.argv[1:]],
                             capture_output=True, text=True)
        done = [line for line in run.stdout.splitlines() if line.startswith("denoised ")]
        print("\n".join(done))
        if run.returncode != 0 or len(done) != len(args.files) // 2:
            sys.stderr.write(run.stdout + run.stderr)
            raise SystemExit(1)
        return
    denoise(arguments(sys.argv[sys.argv.index("--") + 1:]))


if __name__ == "__main__":
    main()
