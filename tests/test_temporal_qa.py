"""Tests of scripts/temporal_qa.py on synthetic sequences.

    python3 -m unittest discover -s tests -p "test_*.py"

The built-in PNG reader is always tested; the ways through ffmpeg are skipped where there is none.
"""

import contextlib
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import temporal_qa  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
WIDTH, HEIGHT = 96, 54


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def write_png(path, rgb, width=WIDTH, height=HEIGHT, filters=(0,)):
    """8 bit RGB; `filters` are the PNG row filters, used in turn."""
    stride = width * 3
    raw, previous = bytearray(), bytes(stride)
    for y in range(height):
        row = rgb[y * stride:(y + 1) * stride]
        kind = filters[y % len(filters)]
        raw.append(kind)
        for i, value in enumerate(row):
            a = row[i - 3] if i >= 3 else 0
            b = previous[i]
            c = previous[i - 3] if i >= 3 else 0
            p = a + b - c
            paeth = a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else b if abs(p - b) <= abs(p - c) else c
            raw.append((value - (0, a, b, (a + b) // 2, paeth)[kind]) & 255)
        previous = row
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(temporal_qa.PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw)))
                     + chunk(b"IEND", b""))


def scene(shift, base=60):
    """A gradient with a bright bar that moves as `shift` grows."""
    row = bytearray()
    for x in range(WIDTH):
        value = 220 if (x - shift) % WIDTH < 8 else base + x
        row += bytes((value, value, value // 2))
    return bytes(row) * HEIGHT


def flashed(frame, left=60, top=30, size=12):
    out = bytearray(frame)
    for y in range(top, top + size):
        out[(y * WIDTH + left) * 3:(y * WIDTH + left + size) * 3] = b"\xff" * (size * 3)
    return bytes(out)


def write_qoi(path, rgb, width=WIDTH, height=HEIGHT):
    """Every operation of the format, each where it fits."""
    out, table = bytearray(b"qoif" + struct.pack(">IIBB", width, height, 4, 0)), [None] * 64
    previous, run = (0, 0, 0, 255), 0
    for i in range(width * height):
        pixel = (*rgb[3 * i:3 * i + 3], 255 if i % 29 else 128)
        if pixel == previous:
            run += 1
            if run == 62:
                out.append(0xC0 | (run - 1))
                run = 0
            continue
        if run:
            out.append(0xC0 | (run - 1))
            run = 0
        r, g, b, a = pixel
        slot = (r * 3 + g * 5 + b * 7 + a * 11) % 64
        dr, dg, db = ((pixel[c] - previous[c] + 128) % 256 - 128 for c in range(3))
        if table[slot] == pixel:
            out.append(slot)
        elif a != previous[3]:
            out += bytes((0xFF, r, g, b, a))
        elif all(-2 <= d <= 1 for d in (dr, dg, db)):
            out.append(0x40 | (dr + 2) << 4 | (dg + 2) << 2 | (db + 2))
        elif -32 <= dg <= 31 and -8 <= dr - dg <= 7 and -8 <= db - dg <= 7:
            out += bytes((0x80 | (dg + 32), (dr - dg + 8) << 4 | (db - dg + 8)))
        else:
            out += bytes((0xFE, r, g, b))
        table[slot] = previous = pixel
    if run:
        out.append(0xC0 | (run - 1))
    path.write_bytes(bytes(out) + bytes(7) + b"\x01")


class TemporalQa(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write(self, frames, first=1):
        for i, frame in enumerate(frames):
            write_png(self.directory / f"frame_{first + i:04d}.png", frame)

    def run_qa(self, *extra, source=None, ffmpeg=False):
        argv = [str(source or self.directory), *extra] + ([] if ffmpeg else ["--no-ffmpeg"])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = temporal_qa.main(argv)
        return status, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def modes(self):
        return (False, True) if FFMPEG else (False,)

    def test_steady_motion_is_clean(self):
        self.write([scene(3 * i) for i in range(20)])
        for ffmpeg in self.modes():
            status, report, _ = self.run_qa("--strict", ffmpeg=ffmpeg)
            self.assertEqual((status, report), (0, {"ok": True, "frames": 20}))

    def test_flash_is_found_at_its_place(self):
        frames = [scene(2 * i) for i in range(20)]
        frames[9] = flashed(frames[9])
        self.write(frames, first=101)
        for ffmpeg in self.modes():
            status, report, _ = self.run_qa("--strict", ffmpeg=ffmpeg)
            self.assertEqual(status, 4)
            self.assertEqual([f["frame"] for f in report["flicker"]], [110])
            flash = report["flicker"][0]
            self.assertGreater(flash["ratio"], 3)
            self.assertTrue(60 <= flash["x"] < 72 and 30 <= flash["y"] < 42, flash)
            self.assertNotIn("frozen", report)
            self.assertNotIn("abnormal", report)

    def test_flash_in_a_still_shot(self):
        frames = [scene(0)] * 10
        frames[4] = flashed(frames[4])
        self.write(frames)
        _, report, _ = self.run_qa()
        self.assertEqual([f["frame"] for f in report["flicker"]], [5])

    def test_slight_flicker_of_the_whole_frame(self):
        frames = [scene(2 * i) for i in range(20)]
        frames[9] = bytes(min(value + 30, 255) for value in frames[9])
        self.write(frames)
        _, report, _ = self.run_qa()
        self.assertEqual([f["frame"] for f in report["flicker"]], [10])

    def test_flicker_on_every_other_frame(self):
        self.write([bytes(min(v + 30 * (i % 2), 255) for v in scene(2 * i)) for i in range(20)])
        _, report, _ = self.run_qa()
        self.assertEqual([f["frame"] for f in report["flicker"]], list(range(2, 20)))

    def test_camera_pan_over_texture_is_not_flagged(self):
        def world(x, y):
            return zlib.crc32(struct.pack("<ii", x // 5, y // 5)) % 200

        self.write([bytes(world(x + 3 * i, y) for y in range(HEIGHT) for x in range(WIDTH) for _ in range(3))
                    for i in range(20)])
        _, report, _ = self.run_qa()
        self.assertEqual(report, {"ok": True, "frames": 20})

    def test_small_object_crossing_is_not_flagged(self):
        self.write([flashed(scene(0), left=4 + 13 * i, top=12, size=6) for i in range(7)])
        _, report, _ = self.run_qa()
        self.assertTrue(report["ok"], report)

    def test_frozen_run(self):
        frames = [scene(3 * i) for i in range(8)] + [scene(24)] * 20 + [scene(3 * i) for i in range(9, 16)]
        self.write(frames)
        for ffmpeg in self.modes():
            status, report, _ = self.run_qa(ffmpeg=ffmpeg)
            self.assertEqual(status, 0)  # not strict
            self.assertEqual(report["frozen"], [{"start": 9, "end": 28, "length": 20}])
            self.assertNotIn("flicker", report)
        _, report, _ = self.run_qa("--freeze-frames", "21")
        self.assertTrue(report["ok"])

    def test_broken_frames(self):
        frames = [scene(3 * i) for i in range(16)]
        frames[3] = bytes(WIDTH * HEIGHT * 3)
        frames[7] = b"\xff" * (WIDTH * HEIGHT * 3)
        frames[11] = frames[12] = b"\xff\x00\xff" * (WIDTH * HEIGHT)
        self.write(frames)
        _, report, _ = self.run_qa()
        self.assertEqual(report["abnormal"], [{"kind": "black", "start": 4, "end": 4},
                                              {"kind": "white", "start": 8, "end": 8},
                                              {"kind": "constant", "start": 12, "end": 13}])

    def test_hard_cut_is_not_flagged(self):
        self.write([scene(2 * i) for i in range(10)] + [scene(2 * i + 40, base=130) for i in range(10)])
        status, report, _ = self.run_qa("--strict")
        self.assertEqual((status, report), (0, {"ok": True, "frames": 20}))

    def test_every_row_filter_is_read(self):
        rgb = bytes((x * 7 + y * 13 + c * 50) % 256 for y in range(HEIGHT) for x in range(WIDTH) for c in range(3))
        path = self.directory / "f_1.png"
        write_png(path, rgb, filters=(0, 1, 2, 3, 4))
        self.assertEqual(temporal_qa.read_png(path), (WIDTH, HEIGHT, rgb))

    def test_large_frames_report_original_coordinates(self):
        width, height = 640, 360
        plain = bytes((90, 90, 120)) * (width * height)
        spot = bytearray(plain)
        for y in range(200, 240):
            spot[(y * width + 400) * 3:(y * width + 440) * 3] = b"\xff" * 120
        for i in range(5):
            write_png(self.directory / f"{i}.png", bytes(spot) if i == 2 else plain, width, height)
        _, report, _ = self.run_qa()
        flash = report["flicker"][0]
        self.assertTrue(400 <= flash["x"] < 440 and 200 <= flash["y"] < 240, flash)

    def test_qoi_frames_read_like_png_frames(self):
        noise = bytes(zlib.crc32(struct.pack("<i", i // 7)) >> (i % 3 * 8) & 255 for i in range(WIDTH * HEIGHT * 3))
        path = self.directory / "f_1.qoi"
        write_qoi(path, noise)
        self.assertEqual(temporal_qa.read_qoi(path), (WIDTH, HEIGHT, noise))
        frames = [scene(2 * i) for i in range(20)]
        frames[9] = flashed(frames[9])
        for i, frame in enumerate(frames):
            write_qoi(self.directory / f"f_{i + 1}.qoi", frame)
        for ffmpeg in self.modes():
            _, report, err = self.run_qa(ffmpeg=ffmpeg)
            self.assertEqual([f["frame"] for f in report["flicker"]], [10], err)
        self.write(frames[:3])  # beside PNG files, those of QOI do not count
        self.assertEqual(self.run_qa()[1]["frames"], 3)

    def test_parts_report_what_the_whole_reports(self):
        # A flash, a frozen run and black frames, each across a boundary between parts of 16 frames.
        frames = [scene(3 * i) for i in range(64)]
        frames[16] = flashed(frames[16])
        frames[24:40] = [scene(72)] * 16
        frames[47:50] = [bytes(WIDTH * HEIGHT * 3)] * 3
        self.write(frames)
        for ffmpeg in self.modes():
            whole = self.run_qa("--jobs", "1", ffmpeg=ffmpeg)[1]
            self.assertTrue(whole["flicker"] and whole["frozen"] and whole["abnormal"], whole)
            self.assertEqual(self.run_qa("--jobs", "4", ffmpeg=ffmpeg)[1], whole)

    def test_errors(self):
        for argv in ([], [str(self.directory / "missing")], [str(self.directory), "--freeze-frames", "1"]):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                temporal_qa.main(argv)
            self.assertEqual(caught.exception.code, 2)
        status, report, err = self.run_qa()  # empty directory
        self.assertEqual((status, report), (1, None))
        self.assertIn("no numbered PNG", err)
        (self.directory / "1.png").write_bytes(b"not a picture")
        self.assertEqual(self.run_qa()[0], 1)

    def encode(self, frames, name, *codec):
        video = self.directory / name
        made = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{WIDTH}x{HEIGHT}", "-i", "pipe:0", *codec, str(video)],
                              input=b"".join(frames), capture_output=True)
        if made.returncode:
            self.skipTest("this ffmpeg cannot encode " + name)
        return video

    @unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_video(self):
        flash = [scene(2 * i) for i in range(20)]
        flash[9] = flashed(flash[9])
        frozen = [scene(3 * i) for i in range(8)] + [scene(24)] * 20 + [scene(3 * i) for i in range(9, 16)]
        for name, codec in (("clip.mkv", ("-c:v", "ffv1")), ("clip.mp4", ("-pix_fmt", "yuv420p"))):
            with self.subTest(name):
                status, report, err = self.run_qa("--strict", source=self.encode(flash, name, *codec), ffmpeg=True)
                self.assertEqual(status, 4, err)
                self.assertEqual(report["frames"], 20)
                self.assertEqual([f["frame"] for f in report["flicker"]], [9])  # counted from 0
                _, report, err = self.run_qa(source=self.encode(frozen, name, *codec), ffmpeg=True)
                self.assertNotIn("flicker", report, err)
                self.assertEqual(report["frozen"], [{"start": 8, "end": 27, "length": 20}])


if __name__ == "__main__":
    unittest.main()
