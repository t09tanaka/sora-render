#!/usr/bin/env python3
"""Temporal checks of a rendered sequence: flashes, frozen runs and broken frames.

    temporal_qa.py <directory of numbered PNG files | video file> [--strict] [--freeze-frames 15]

Prints one JSON object. Exit status: 0 analysed, 2 usage error, 1 runtime error, and with --strict 4 if anything was
found. Video needs ffmpeg and ffprobe; PNG frames use ffmpeg when there is one and a built-in reader otherwise.
"""

import argparse
import json
import operator
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import zlib
from pathlib import Path

WIDTH = 320  # frames are analysed at this width at most
TILES_X, TILES_Y = 16, 9  # differences are means over tiles, so that a local flash counts
# A flash differs from both neighbours by a multiple of the median difference and by a least number of levels of 255,
# either as a mean over the whole frame or in one tile. Tiles with moving edges have large differences as it is.
FRAME_RATIO, FRAME_FLOOR = 4.0, 3.0
TILE_RATIO, TILE_FLOOR = 3.0, 8.0
BRIDGE = 0.5  # while the neighbours differ from each other by less than this share of it
# Lossy coding does not repeat a still picture to the last bit: it still counts as still within these levels of 255.
CODEC_PEAK, CODEC_TILE = 12, 1.5
MAX_FLASHES = 50
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Failure(Exception):
    pass


def analysis_size(width, height):
    if width <= WIDTH:
        return width, height
    return WIDTH, max(1, round(height * WIDTH / width))


def png_size(path):
    with open(path, "rb") as file:
        head = file.read(24)
    if len(head) < 24 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise Failure(f"not a PNG file: {path.name}")
    return struct.unpack(">II", head[16:24])


def read_png(path):
    """(width, height, RGB bytes) of a PNG without interlacing; alpha is dropped."""
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise Failure(f"not a PNG file: {path.name}")
    position, header, palette, packed = 8, None, b"", []
    while position + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        body = data[position + 8:position + 8 + length]
        position += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            packed.append(body)
        elif kind == b"IEND":
            break
    if header is None:
        raise Failure(f"PNG without a header: {path.name}")
    width, height, depth, colour, _, _, interlace = header
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(colour)
    if interlace or channels is None or depth not in (8, 16) or (colour == 3 and depth != 8):
        raise Failure(f"this kind of PNG needs ffmpeg: {path.name}")
    step = channels * depth // 8
    stride = width * step
    raw = zlib.decompress(b"".join(packed))
    if len(raw) != (stride + 1) * height:
        raise Failure(f"truncated PNG: {path.name}")
    rows, previous = [], bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind, row = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        if kind == 1:
            for i in range(step, stride):
                row[i] = (row[i] + row[i - step]) & 255
        elif kind == 2:
            row = bytearray((a + b) & 255 for a, b in zip(row, previous))
        elif kind == 3:
            for i in range(stride):
                left = row[i - step] if i >= step else 0
                row[i] = (row[i] + ((left + previous[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                a = row[i - step] if i >= step else 0
                b = previous[i]
                c = previous[i - step] if i >= step else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                row[i] = (row[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        elif kind != 0:
            raise Failure(f"unknown PNG filter: {path.name}")
        rows.append(row)
        previous = row
    pixels = b"".join(rows)
    if colour == 3:
        entries = [palette[i:i + 3] for i in range(0, len(palette), 3)]
        return width, height, b"".join(entries[i] for i in pixels)
    wide = depth // 8  # of 16 bit samples the high byte is kept
    rgb = bytearray(width * height * 3)
    for channel in range(3):
        offset = channel * wide if channels >= 3 else 0
        rgb[channel::3] = pixels[offset::step]
    return width, height, bytes(rgb)


def shrink(rgb, width, height, small_width, small_height):
    """Area average of RGB bytes."""
    if (width, height) == (small_width, small_height):
        return rgb
    xs = [x * width // small_width for x in range(small_width + 1)]
    ys = [y * height // small_height for y in range(small_height + 1)]
    out = bytearray(small_width * small_height * 3)
    i = 0
    for y in range(small_height):
        rows = [rgb[r * width * 3:(r + 1) * width * 3] for r in range(ys[y], ys[y + 1])]
        for x in range(small_width):
            left, right = xs[x] * 3, xs[x + 1] * 3
            count = (xs[x + 1] - xs[x]) * len(rows)
            for c in range(3):
                out[i] = (sum(sum(row[left + c:right:3]) for row in rows) + count // 2) // count
                i += 1
    return bytes(out)


def read_exactly(stream, size):
    data = stream.read(size)
    while 0 < len(data) < size:
        more = stream.read(size - len(data))
        if not more:
            break
        data += more
    return data


def ffmpeg_frames(ffmpeg, source, size, feed=None):
    """Scaled RGB frames from ffmpeg; `feed` lists PNG files to pipe into it instead of reading `source`."""
    command = [ffmpeg, "-v", "error", "-nostdin"] if feed is None else [ffmpeg, "-v", "error"]
    command += ["-f", "image2pipe", "-c:v", "png", "-i", "pipe:0"] if feed is not None else ["-i", str(source)]
    command += ["-map", "0:v:0", "-vf", f"scale={size[0]}:{size[1]}:flags=area"]
    if feed is None:
        command += ["-fps_mode", "passthrough"]  # neither drop nor repeat frames of a variable rate
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE if feed is not None else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=errors)

        def write():
            try:
                for path in feed:
                    process.stdin.write(path.read_bytes())
                process.stdin.close()
            except OSError:
                pass  # ffmpeg has gone; its exit status tells

        writer = threading.Thread(target=write, daemon=True) if feed is not None else None
        if writer:
            writer.start()
        try:
            length = size[0] * size[1] * 3
            while True:
                frame = read_exactly(process.stdout, length)
                if not frame:
                    break
                if len(frame) != length:
                    raise Failure("ffmpeg returned a partial frame")
                yield frame
            if process.wait() != 0:
                errors.seek(0)
                raise Failure("ffmpeg failed: " + errors.read().decode(errors="replace").strip()[-400:])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()


def open_directory(directory, ffmpeg):
    numbered = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() != ".png" or not path.is_file():
            continue
        digits = re.findall(r"\d+", path.stem)
        if not digits:
            print(f"ignored, no frame number: {path.name}", file=sys.stderr)
            continue
        number = int(digits[-1])
        if number in numbered:
            raise Failure(f"two files for frame {number}: {numbered[number].name}, {path.name}")
        numbered[number] = path
    if not numbered:
        raise Failure("no numbered PNG files in the directory")
    numbers = sorted(numbered)
    paths = [numbered[n] for n in numbers]
    width, height = png_size(paths[0])
    for path in paths[1:]:
        if png_size(path) != (width, height):
            raise Failure(f"frames differ in size: {path.name}")
    small = analysis_size(width, height)
    if ffmpeg:
        frames = ffmpeg_frames(ffmpeg, None, small, feed=paths)
    else:
        frames = (shrink(read_png(path)[2], width, height, *small) for path in paths)
    return numbers, frames, (width, height), small


def open_video(path, ffmpeg):
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise Failure("video input needs ffmpeg and ffprobe")
    probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)],
                           capture_output=True, text=True)
    try:
        stream = json.loads(probe.stdout)["streams"][0]
        width, height = stream["width"], stream["height"]
        if any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in stream.get("side_data_list", [])):
            width, height = height, width
    except (ValueError, KeyError, IndexError):
        raise Failure("no video stream: " + (probe.stderr.strip()[-400:] or path.name)) from None
    small = analysis_size(width, height)
    return None, ffmpeg_frames(ffmpeg, path, small), (width, height), small


def edges(length, parts):
    parts = min(parts, length)
    return [i * length // parts for i in range(parts + 1)]


def difference(a, b):
    return bytes(map(abs, map(operator.sub, a, b)))


def tile_means(diff, width, height):
    xs, ys = edges(width, TILES_X), edges(height, TILES_Y)
    means = []
    for top, bottom in zip(ys, ys[1:]):
        for left, right in zip(xs, xs[1:]):
            total = sum(sum(diff[(y * width + left) * 3:(y * width + right) * 3]) for y in range(top, bottom))
            means.append(total / ((bottom - top) * (right - left) * 3))
    return means


def peak_of(before, after, width, xs, ys):
    """Where in this rectangle a frame differs most from both neighbours."""
    _, x, y = max((min(before[i], after[i]), x, y) for y in ys for x in xs
                  for i in range((y * width + x) * 3, (y * width + x) * 3 + 3))
    return x, y


def flash_candidates(before, after, bridge, size):
    """Differences from both neighbours while those agree: {"frame" or "tile": (level, x, y)}."""
    width, height = size
    found = {}
    a, b, c = (sum(diff) / len(diff) for diff in (before, after, bridge))
    if min(a, b) > FRAME_FLOOR and c < BRIDGE * min(a, b):
        found["frame"] = (min(a, b), *peak_of(before, after, width, range(width), range(height)))
    best = None
    for tile, (a, b, c) in enumerate(zip(tile_means(before, width, height), tile_means(after, width, height),
                                         tile_means(bridge, width, height))):
        level = min(a, b)
        if level > TILE_FLOOR and c < BRIDGE * level and (best is None or level > best[0]):
            best = (level, tile)
    if best:
        xs, ys = edges(width, TILES_X), edges(height, TILES_Y)
        row, column = divmod(best[1], len(xs) - 1)
        found["tile"] = (best[0], *peak_of(before, after, width, range(xs[column], xs[column + 1]),
                                           range(ys[row], ys[row + 1])))
    return found


def abnormal_kind(frame):
    highest = max(frame)
    lowest = min(frame)
    if highest < 8:
        return "black"
    if lowest > 247:
        return "white"
    for channel in range(3):
        plane = frame[channel::3]
        if max(plane) - min(plane) > 1:
            return None
    return "constant"


def analyse(numbers, frames, original, small, freeze_frames=15, lossy=False):
    steps, means, candidates, abnormal, frozen, seen = [], [], [], [], [], []
    previous = before = None
    last_diff = None
    run_start = 0

    def number(index):
        return numbers[index] if numbers else index

    def close_run(end):
        length = end - run_start + 1
        if length >= freeze_frames:
            frozen.append({"start": number(run_start), "end": number(end), "length": length})

    count = 0
    for index, frame in enumerate(frames):
        if numbers and index >= len(numbers):
            raise Failure("more frames than files")
        count += 1
        kind = abnormal_kind(frame)
        if kind:
            if abnormal and abnormal[-1]["kind"] == kind and seen[-1] == index - 1:
                abnormal[-1]["end"] = number(index)
            else:
                abnormal.append({"kind": kind, "start": number(index), "end": number(index)})
            seen.append(index)
        if previous is not None:
            diff = difference(previous, frame)
            steps.append(max(tile_means(diff, *small)))
            means.append(sum(diff) / len(diff))
            peak = max(diff)
            if peak > (CODEC_PEAK if lossy else 0) or (lossy and steps[-1] > CODEC_TILE):
                close_run(index - 1)
                run_start = index
            if before is not None and min(steps[-2:]) > FRAME_FLOOR:
                found = flash_candidates(last_diff, diff, difference(before, frame), small)
                if found:
                    candidates.append((index - 1, found))
            last_diff = diff
        before, previous = previous, frame
    if count == 0:
        raise Failure("no frames")
    if numbers and count != len(numbers):
        raise Failure(f"decoded {count} of {len(numbers)} frames")
    close_run(count - 1)

    def median(values, scope):
        """Of the moving steps, leaving out those into and out of flashes, which would raise their own baseline."""
        spiking = {step for index, found in candidates if scope in found for step in (index - 1, index)}
        # A moving object looks like this in a tile, but never over the whole frame: where most steps look like a
        # flash in a tile, that is how the sequence moves.
        if scope == "tile" and 2 * len(spiking) > len(values):
            spiking = set()
        moving = [v for step, v in enumerate(values) if v > 0 and step not in spiking]
        return statistics.median(moving) if moving else 0.0

    baselines = {"frame": (median(means, "frame"), FRAME_RATIO), "tile": (median(steps, "tile"), TILE_RATIO)}
    flicker = []
    for index, found in candidates:
        spikes = [(level / max(baselines[scope][0], 1.0), x, y) for scope, (level, x, y) in found.items()
                  if level > baselines[scope][1] * baselines[scope][0]]
        if spikes:
            ratio, x, y = max(spikes)
            flicker.append({"frame": number(index), "ratio": round(ratio, 1),
                            "x": int((x + 0.5) * original[0] / small[0]),
                            "y": int((y + 0.5) * original[1] / small[1])})

    report = {"ok": not (flicker or frozen or abnormal), "frames": count}
    if flicker:
        report["flicker"] = flicker[:MAX_FLASHES]
        if len(flicker) > MAX_FLASHES:
            report["flicker_total"] = len(flicker)
    if frozen:
        report["frozen"] = frozen
    if abnormal:
        report["abnormal"] = abnormal
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find flashes, frozen runs and broken frames in a sequence.")
    parser.add_argument("input", type=Path, help="directory of numbered PNG files, or a video file")
    parser.add_argument("--strict", action="store_true", help="exit with 4 if anything is found")
    parser.add_argument("--freeze-frames", type=int, default=15, metavar="N",
                        help="identical frames in a row that count as frozen (default 15)")
    parser.add_argument("--no-ffmpeg", action="store_true", help="read PNG frames with the built-in reader")
    args = parser.parse_args(argv)
    if args.freeze_frames < 2:
        parser.error("--freeze-frames must be at least 2")
    if not args.input.exists():
        parser.error(f"no such input: {args.input}")
    ffmpeg = None if args.no_ffmpeg else shutil.which("ffmpeg")
    try:
        if args.input.is_dir():
            source = open_directory(args.input, ffmpeg)
        else:
            source = open_video(args.input, ffmpeg)
        report = analyse(*source, freeze_frames=args.freeze_frames, lossy=not args.input.is_dir())
    except (Failure, OSError, zlib.error, struct.error, IndexError) as error:
        print(f"temporal_qa: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 4 if args.strict and not report["ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
