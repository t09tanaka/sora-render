"""Tests of scripts/polyhaven.py. Nothing goes over the network: the API and the downloads are stand-ins.

    python3 -m unittest discover -s tests -p "test_*.py"

The last test loads the printed JSON with $SORA_CLI, else build/sora-cli, on macOS and is skipped without one.
"""

import base64
import contextlib
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import polyhaven  # noqa: E402

CLI = Path(os.environ.get("SORA_CLI") or ROOT / "build" / "sora-cli").resolve()
DL = "https://dl.polyhaven.org/file/ph-assets"


def png(rgb=(128, 128, 255)):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\x00" + bytes(rgb) * 2) * 2)) + chunk(b"IEND", b""))


HDR = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n" + bytes((128, 128, 128, 129)) * 8

# One triangle with a textured material, a .bin and an image next to it.
TRIANGLE = struct.pack("<9f6f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1)
GLTF = json.dumps({
    "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
    "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    "textures": [{"source": 0}], "images": [{"uri": "textures/chair_diff_1k.png"}],
    "buffers": [{"uri": "Chair_01.bin", "byteLength": len(TRIANGLE)}],
    "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 24}],
    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                   "min": [0, 0, 0], "max": [1, 1, 0]},
                  {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}],
}).encode()


class Server:
    """The API and the download host, with the shape of the real answers."""

    def __init__(self):
        self.bodies, self.requests = {}, []
        api = polyhaven.API
        self.json(f"{api}/files/sky_01", {
            "hdri": {"1k": {"exr": self.file("HDRIs/exr/1k/sky_01_1k.exr", b"exr"),
                            "hdr": self.file("HDRIs/hdr/1k/sky_01_1k.hdr", HDR)}},
            "tonemapped": self.file("HDRIs/extra/sky_01.jpg", b"jpg")})

        def maps(folder, asset, *names):
            return {name: {"1k": {extension: self.file(f"{folder}/{extension}/1k/{asset}/{asset}_{short}_1k.{extension}",
                                                       png()) for extension in ("jpg", "png", "exr")}}
                    for name, short in names}

        wall = maps("Textures", "wall_01", ("Diffuse", "diff"), ("nor_dx", "nor_dx"), ("nor_gl", "nor_gl"),
                    ("Rough", "rough"), ("arm", "arm"), ("AO", "ao"), ("Displacement", "disp"))
        wall["gltf"] = {"1k": {"gltf": {**self.file("Textures/gltf/1k/wall_01/wall_01_1k.gltf", b"{}"),
                                        "include": {}}}}
        self.json(f"{api}/files/wall_01", wall)
        self.json(f"{api}/files/cloth_01", maps("Textures", "cloth_01", ("col_1", "col_1"), ("col_2", "col_2"),
                                                ("Rough", "rough")))
        chair = maps("Models", "Chair_01", ("Diffuse", "diff"), ("arm", "arm"))
        chair["gltf"] = {"1k": {"gltf": {
            **self.file("Models/gltf/1k/Chair_01/Chair_01_1k.gltf", GLTF),
            "include": {"textures/chair_diff_1k.png": self.file("Models/png/1k/Chair_01/chair_diff_1k.png", png()),
                        "Chair_01.bin": self.file("Models/gltf/4k/Chair_01/Chair_01.bin", TRIANGLE)}}}}
        self.json(f"{api}/files/Chair_01", chair)
        self.json(f"{api}/assets?t=models", {"Chair_01": {"name": "Chair 01", "type": 2, "download_count": 5,
                                                         "tags": ["wood"], "categories": ["furniture"],
                                                         "max_resolution": [4096, 4096]}})
        self.json(f"{api}/assets?t=textures", {
            name: {"name": name, "type": 1, "download_count": count, "tags": tags, "categories": ["wall"]}
            for name, count, tags in (("wall_01", 3, ["brick"]), ("wall_02", 9, ["brick"]), ("sand", 99, []))})

    def json(self, url, value):
        self.bodies[url] = json.dumps(value).encode()

    def file(self, path, body):
        url = f"{DL}/{path}"
        self.bodies[url] = body
        return {"url": url, "size": len(body), "md5": hashlib.md5(body).hexdigest()}

    def open(self, url):
        polyhaven.check_url(url)
        self.requests.append(url)
        if url not in self.bodies:
            raise OSError("HTTP Error 404: Not Found")
        return io.BytesIO(self.bodies[url])

    def downloads(self):
        return [url for url in self.requests if url.startswith(DL)]


class PolyHaven(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.out = self.base / "out"
        self.server = Server()
        patcher = mock.patch.object(polyhaven, "open_url", self.server.open)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_tool(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = polyhaven.main(list(argv))
        return status, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def fetch(self, asset):
        status, snippet, err = self.run_tool("fetch", asset, "--res", "1k", "--out", str(self.out))
        self.assertEqual(status, 0, err)
        return snippet

    def written(self):
        return sorted(str(p.relative_to(self.base)) for p in self.base.rglob("*") if p.is_file())

    def test_search(self):
        status, result, _ = self.run_tool("search", "Brick wall", "--type", "textures")
        self.assertEqual(status, 0)
        self.assertEqual([r["id"] for r in result["results"]], ["wall_02", "wall_01"])  # most downloaded first
        _, result, _ = self.run_tool("search", "brick", "--type", "textures", "--limit", "1")
        self.assertEqual([r["id"] for r in result["results"]], ["wall_02"])

    def test_hdri(self):
        snippet = self.fetch("sky_01")
        self.assertEqual(snippet, {"environment_map": {"image": "sky_01/sky_01_1k.hdr"}})
        self.assertEqual(self.written(), ["out/sky_01/sky_01_1k.hdr"])

    def test_model_with_its_files(self):
        self.assertEqual(self.fetch("Chair_01"), {"gltf": "Chair_01/Chair_01_1k.gltf"})
        self.assertEqual(self.written(), ["out/Chair_01/Chair_01.bin", "out/Chair_01/Chair_01_1k.gltf",
                                          "out/Chair_01/textures/chair_diff_1k.png"])

    def test_texture(self):
        snippet = self.fetch("wall_01")
        self.assertEqual(snippet["textures"], {
            "wall_01_diff": {"image": "wall_01/wall_01_diff_1k.jpg"},
            "wall_01_nor_gl": {"image": "wall_01/wall_01_nor_gl_1k.jpg", "color_space": "linear"},
            "wall_01_arm": {"image": "wall_01/wall_01_arm_1k.jpg", "color_space": "linear"}})
        self.assertEqual(snippet["materials"], {"wall_01": {
            "base_color": 1, "base_color_tex": "wall_01_diff", "normal_texture": "wall_01_nor_gl",
            "roughness": 1, "roughness_tex": "wall_01_arm", "metallic": 1, "metallic_tex": "wall_01_arm"}})
        self.assertEqual(len(self.written()), 3)

    def test_texture_without_packed_map(self):
        material = self.fetch("cloth_01")["materials"]["cloth_01"]
        self.assertEqual(material, {"base_color": 1, "base_color_tex": "cloth_01_diff", "roughness": 1,
                                    "roughness_tex": "cloth_01_rough"})

    def test_cache(self):
        self.fetch("Chair_01")
        self.assertEqual(len(self.server.downloads()), 3)
        self.server.requests.clear()
        self.fetch("Chair_01")
        self.assertEqual(self.server.downloads(), [])
        (self.out / "Chair_01" / "Chair_01.bin").write_bytes(bytes(len(TRIANGLE)))  # same size, other content
        self.fetch("Chair_01")
        self.assertEqual([u.rsplit("/", 1)[1] for u in self.server.downloads()], ["Chair_01.bin"])
        self.assertEqual((self.out / "Chair_01" / "Chair_01.bin").read_bytes(), TRIANGLE)

    def test_wrong_content_is_not_kept(self):
        url = f"{DL}/HDRIs/hdr/1k/sky_01_1k.hdr"
        for body in (HDR[:-1], HDR + b"x", bytes(len(HDR))):
            self.server.bodies[url] = body
            status, snippet, err = self.run_tool("fetch", "sky_01", "--out", str(self.out))
            self.assertEqual((status, snippet), (1, None))
            self.assertIn("does not match", err)
            self.assertEqual(self.written(), [])

    def test_missing_asset_and_resolution(self):
        self.assertEqual(self.run_tool("fetch", "nothing", "--out", str(self.out))[0], 1)
        status, _, err = self.run_tool("fetch", "sky_01", "--res", "4k", "--out", str(self.out))
        self.assertEqual(status, 1)
        self.assertIn("1k", err)

    def test_asset_id_cannot_be_a_path(self):
        for asset in ("../x", "a/b", "..", "a?t=1", "a\\b", "", "x\n"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                polyhaven.main(["fetch", asset, "--out", str(self.out)])
            with self.assertRaises(polyhaven.Failure):
                polyhaven.fetch(asset, "1k", self.out)
        self.assertEqual(self.server.requests, [])

    def test_dependency_paths_cannot_leave_the_directory(self):
        url = f"{polyhaven.API}/files/Chair_01"
        good = json.loads(self.server.bodies[url])
        for path in ("../evil", "textures/../../evil", "/tmp/evil", "a\\..\\evil", "C:/evil", "a//b", "./a", "a/.."):
            bad = json.loads(json.dumps(good))
            bad["gltf"]["1k"]["gltf"]["include"][path] = self.server.file("Models/x", b"evil")
            self.server.json(url, bad)
            status, _, err = self.run_tool("fetch", "Chair_01", "--out", str(self.out))
            self.assertEqual(status, 1, path)
            self.assertIn("unsafe file name", err)
        self.assertEqual((self.server.downloads(), self.written()), ([], []))

    def test_symbolic_links_are_not_followed(self):
        outside = self.base / "outside"
        outside.mkdir()
        (self.out / "Chair_01").mkdir(parents=True)
        try:
            (self.out / "Chair_01" / "textures").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("no symbolic links here")
        status, _, err = self.run_tool("fetch", "Chair_01", "--out", str(self.out))
        self.assertEqual(status, 1)
        self.assertIn("symbolic link", err)
        (self.out / "sky_01").mkdir()
        (self.out / "sky_01" / "sky_01_1k.hdr").symlink_to(outside / "sky")
        self.assertEqual(self.run_tool("fetch", "sky_01", "--out", str(self.out))[0], 1)
        self.assertEqual(list(outside.iterdir()), [])

    def test_only_https_of_poly_haven(self):
        for url in ("http://dl.polyhaven.org/a", "https://example.com/a", "https://polyhaven.org.example.com/a",
                    "https://evilpolyhaven.org/a", "file:///etc/hosts", "https://dl.polyhaven.org@example.com/a"):
            with self.assertRaises(polyhaven.Failure):
                polyhaven.check_url(url)
            with self.assertRaises(polyhaven.Failure):
                polyhaven.CheckedRedirects().redirect_request(None, None, 302, "", {}, url)
        url = f"{polyhaven.API}/files/sky_01"
        files = json.loads(self.server.bodies[url])
        files["hdri"]["1k"]["hdr"]["url"] = "https://example.com/sky_01_1k.hdr"
        self.server.json(url, files)
        self.assertEqual(self.run_tool("fetch", "sky_01", "--out", str(self.out))[0], 1)

    @unittest.skipUnless(sys.platform == "darwin" and CLI.is_file(), "needs sora-cli on macOS")
    def test_snippets_load_in_sora_cli(self):
        scene = {}
        for asset in ("sky_01", "Chair_01", "wall_01"):
            scene.update(self.fetch(asset))
        # The stand-ins are PNG data under the .jpg names of the real maps; images are told apart by their content.
        scene["camera"] = {"position": [0.5, 0.5, 3], "target": [0.5, 0.5, 0]}
        scene["meshes"] = {"panel": {"primitive": "quad"}}
        scene["instances"] = [{"mesh": "panel", "material": "wall_01"}]
        path = self.out / "scene.json"
        path.write_text(json.dumps(scene))
        run = subprocess.run([str(CLI), "--scene-file", str(path), "--dry-run"], capture_output=True, text=True,
                             timeout=120, env={**os.environ, "SORA_MAX_GPU_MIB": "4096"})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
