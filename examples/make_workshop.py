#!/usr/bin/env python3
"""Writes workshop.json and its images: steel, paint and concrete with bevelled edges on a tiled floor that runs into the
distance. The maps are laid out like those of scanned materials: colour, a normal map (green is up), and one image with
occlusion, roughness and metallic in red, green and blue.

    python3 examples/make_workshop.py out/workshop
    ./build/sora-cli --scene-file out/workshop/workshop.json --spp 512 --out out/workshop.png

With --sharp, the same scene without bevels.
"""
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path

SIDE = 512


def write_png(path, pixel):
    """An RGB image of pixel(x, y), three values from 0 to 1 that are written as they are."""
    rows = bytearray()
    for y in range(SIDE):
        rows.append(0)
        for x in range(SIDE):
            rows.extend(round(255 * min(max(v, 0.0), 1.0)) for v in pixel(x, y))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", SIDE, SIDE, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


def noise(cells, seed):
    """Smooth random values from 0 to 1 that repeat with the image, as a table of rows."""
    rng = random.Random(seed)
    grid = [[rng.random() for _ in range(cells)] for _ in range(cells)]
    table = []
    for y in range(SIDE):
        v = y * cells / SIDE
        j, fy = int(v), v - int(v)
        fy = fy * fy * (3 - 2 * fy)
        row = []
        for x in range(SIDE):
            u = x * cells / SIDE
            i, fx = int(u), u - int(u)
            fx = fx * fx * (3 - 2 * fx)
            a = grid[j][i] + (grid[j][(i + 1) % cells] - grid[j][i]) * fx
            b = grid[(j + 1) % cells][i] + (grid[(j + 1) % cells][(i + 1) % cells] - grid[(j + 1) % cells][i]) * fx
            row.append(a + (b - a) * fy)
        table.append(row)
    return table


def normals(height, scale):
    """The normal map of a table of heights; one stands for `scale` pixels."""
    def pixel(x, y):
        dx = (height[y][(x + 1) % SIDE] - height[y][x - 1]) * 0.5 * scale
        dy = (height[y - 1][x] - height[(y + 1) % SIDE][x]) * 0.5 * scale
        size = math.sqrt(dx * dx + dy * dy + 1)
        return 0.5 - 0.5 * dx / size, 0.5 - 0.5 * dy / size, 0.5 + 0.5 / size
    return pixel


def main():
    arguments = [a for a in sys.argv[1:] if a != "--sharp"]
    sharp = len(arguments) + 1 < len(sys.argv)
    out = Path(arguments[0] if arguments else "out/workshop")
    out.mkdir(parents=True, exist_ok=True)
    coarse, middle, fine = noise(7, 1), noise(31, 2), noise(170, 3)

    # A floor of 4 x 4 tiles with worn faces and dark joints.
    tile = SIDE // 4
    shade = [[random.Random(i * 7 + j * 31).random() for i in range(4)] for j in range(4)]

    def face(x, y):  # zero in the joints, one on the tiles
        edge = min(x % tile, tile - 1 - x % tile, y % tile, tile - 1 - y % tile)
        return min(max((edge - 1.0) / 3.0, 0.0), 1.0)

    def floor_color(x, y):
        light = 0.40 + 0.16 * shade[y // tile][x // tile] + 0.16 * (coarse[y][x] - 0.5) + 0.10 * (fine[y][x] - 0.5)
        k = 0.22 + (light - 0.22) * face(x, y)
        return k * 1.02, k, k * 0.95

    write_png(out / "floor_color.png", floor_color)
    write_png(out / "floor_arm.png", lambda x, y: (
        1.0, 0.85 + (0.26 + 0.30 * middle[y][x] + 0.12 * coarse[y][x] - 0.85) * face(x, y), 0.0))
    height = [[2.2 * face(x, y) + 0.5 * fine[y][x] for x in range(SIDE)] for y in range(SIDE)]
    write_png(out / "floor_normal.png", normals(height, 1.0))

    # Steel, painted in part: where the paint has gone, the metal shows.
    def paint(x, y):
        return min(max((0.55 * coarse[y][x] + 0.45 * middle[y][x] - 0.33) * 14, 0.0), 1.0)

    def paint_color(x, y):
        p, k = paint(x, y), 0.9 + 0.2 * (fine[y][x] - 0.5)
        return (0.62 + (0.80 - 0.62) * p) * k, (0.60 + (0.33 - 0.60) * p) * k, (0.58 + (0.13 - 0.58) * p) * k

    write_png(out / "paint_color.png", paint_color)
    write_png(out / "paint_arm.png", lambda x, y: (1.0, 0.36 + 0.14 * fine[y][x] + 0.06 * paint(x, y), 1.0 - paint(x, y)))
    write_png(out / "steel_arm.png", lambda x, y: (1.0, 0.20 + 0.07 * middle[y][x] + 0.05 * fine[y][x], 1.0))
    write_png(out / "grain_normal.png", normals(fine, 0.8))

    def bevel(width):
        return {} if sharp else {"bevel_width": width}

    def box(size, width):
        return {"primitive": "box", "size": size, **bevel(width)}

    def put(mesh, material, at, turn=0):
        return {"mesh": mesh, "material": material, "transform": {"translate": at, "rotate_deg": [0, turn, 0]}}

    data = "linear"
    scene = {
        "camera": {"position": [0.2, 1.05, 4.6], "target": [0.05, 0.62, 0], "vfov_deg": 34, "f_stop": 5.6, "focus_distance": 4.3},
        "environment_map": {"sky": {"zenith": [0.02, 0.035, 0.08], "horizon": [0.13, 0.10, 0.10], "ground": [0.03, 0.03, 0.03],
                                    "sun_direction": [-0.6, 0.12, -1], "sun_glow": [1.2, 0.55, 0.22]}},
        "textures": {"floor_color": {"image": "floor_color.png"}, "floor_arm": {"image": "floor_arm.png", "color_space": data},
                     "floor_normal": {"image": "floor_normal.png", "color_space": data},
                     "paint_color": {"image": "paint_color.png"}, "paint_arm": {"image": "paint_arm.png", "color_space": data},
                     "steel_arm": {"image": "steel_arm.png", "color_space": data},
                     "grain": {"image": "grain_normal.png", "color_space": data}},
        "materials": {
            "floor": {"base_color": 1, "roughness": 1, "base_color_tex": "floor_color", "roughness_tex": "floor_arm",
                      "normal_texture": "floor_normal"},
            "paint": {"base_color": 1, "roughness": 1, "metallic": 1, "base_color_tex": "paint_color",
                      "roughness_tex": "paint_arm", "metallic_tex": "paint_arm", "normal_texture": "grain", "normal_strength": 0.15},
            "steel": {"base_color": [0.62, 0.62, 0.64], "roughness": 1, "metallic": 1, "roughness_tex": "steel_arm",
                      "metallic_tex": "steel_arm", "normal_texture": "grain", "normal_strength": 0.06},
            "concrete": {"base_color": [0.42, 0.41, 0.39], "roughness": 0.85, "normal_texture": "grain"},
            "dark": {"base_color": [0.03, 0.035, 0.04], "roughness": 0.3, "normal_texture": "grain", "normal_strength": 0.08},
            "key": {"base_color": 0, "emission": [52, 36, 22]}, "rim": {"base_color": 0, "emission": [16, 26, 46]}},
        "meshes": {
            "floor": {"primitive": "quad", "size": [120, 1, 120]}, "lamp": {"primitive": "quad"},
            "cabinet": box([0.95, 1.25, 0.6], 0.012), "drawer": box([0.83, 0.33, 0.04], 0.006), "handle": box([0.34, 0.03, 0.035], 0.006),
            "block": box([0.62, 0.36, 0.5], 0.012), "plate": box([0.9, 0.05, 0.62], 0.006), "beam": box([0.14, 0.14, 2.4], 0.008),
            "plinth": box([1.05, 0.42, 0.8], 0.02), "post": box([0.5, 4.5, 0.5], 0.03)},
        "instances": [
            put("floor", "floor", [0, 0, 0]),
            put("cabinet", "paint", [-0.92, 0.625, -0.25], 24),
            *(put("drawer", "paint", [-0.92 + 0.31 * math.sin(math.radians(24)), y, -0.25 + 0.31 * math.cos(math.radians(24))], 24)
              for y in (0.24, 0.62, 1.0)),
            *(put("handle", "steel", [-0.92 + 0.345 * math.sin(math.radians(24)), y, -0.25 + 0.345 * math.cos(math.radians(24))], 24)
              for y in (0.29, 0.67, 1.05)),
            put("plinth", "concrete", [0.72, 0.21, -0.1], -18), put("plate", "dark", [0.70, 0.445, -0.08], -14),
            put("block", "steel", [0.70, 0.65, -0.1], -32), put("block", "dark", [0.2, 0.18, 0.75], 38),
            put("beam", "steel", [1.62, 0.07, 0.15], -9), put("beam", "steel", [1.80, 0.07, 0.10], -6),
            put("beam", "steel", [1.70, 0.21, 0.12], -8),
            *(put("post", "concrete", [x, 2.25, z]) for x in (-3.4, 3.8) for z in (-5, -11, -17, -23)),
            {"mesh": "lamp", "material": "key", "transform": {"translate": [-2.4, 3.0, 2.0], "rotate_deg": [212, 0, -38], "scale": [1.1, 1, 1.1]}},
            {"mesh": "lamp", "material": "rim", "transform": {"translate": [1.2, 4.6, -3.4], "rotate_deg": [138, 0, 8], "scale": [3.2, 1, 0.9]}}]}
    (out / "workshop.json").write_text(json.dumps(scene, indent=1))
    print(out / "workshop.json")


if __name__ == "__main__":
    main()
