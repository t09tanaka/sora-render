#!/usr/bin/env python3
"""Renders a long sequence with several sora-cli processes: here, on other machines over SSH, or both.

    python3 scripts/distributed_render.py --local 2 --frame-range 0:512 --out shots/frame.qoi \\
        -- --scene multilight --mode fast --spp 1
    python3 scripts/distributed_render.py --ssh user@node-1 --ssh node-2:/opt/sora/sora-cli ... -- ...

Options after `--` go to sora-cli. The files get the names that a single process would give them.

The range is cut into chunks, and a node asks for the next one when it has delivered its last, so a faster node
renders more of them. In the fast mode a chunk begins with --warmup hidden frames, which build up the history
that the frames before the chunk would have left. A chunk that fails is tried again, on another node if there is
one, and its frames appear under their names only when all of them have arrived. Only a node that cannot be reached
or does not run sora-cli is given up; bad chunks are not its fault.

Every node needs the same build of sora-cli, and SSH nodes a login without a password. Shot and LUT files and the scene
of --gltf or --scene-file are sent along; nothing stays behind on a node. SSH nodes only take scenes in a single file: a
.glb with its buffers and images inside, or a scene file without images, OBJ meshes, LUTs and glTF files.

effective_ms_per_frame covers everything from the start to the last file in its place. S_c is the time per
frame of Blender Cycles on one machine, taken from --baseline, divided by it. It is null when that baseline is
not valid or of another scene, or if frames are missing; the quotient is then only in raw_S_c_unverified. The
quality of the frames is not judged here: that is what bench_vs_blender.py is for.

Exit codes: 0 all frames are there, 1 some are missing, 2 usage error. Needs nothing but Python and ssh.
"""

import argparse
import collections
import hashlib
import json
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
PATIENCE = 2  # failures in a row after which a node is given up, and tries that a node has with one chunk
INVALID_SAMPLES, REFUSED = 3, 4  # exit codes of sora-cli; the latter one is that of --strict
CHUNKS_PER_NODE = 6
CHUNK_SIZES = 64, 256  # the least and the most that chunk_size() returns
WARMUP = 8  # hidden frames before a chunk of the fast mode
# Options of sora-cli that are set here, or that name files a node does not have.
RESERVED_OPTIONS = {"--frame", "--frames", "--frame-range", "--warmup", "--out", "--out-qoi", "--out-hdr",
                    "--out-exr", "--out-albedo", "--out-normal",
                    "--out-clay", "--diagnostics-json", "--export-scene-json", "--dry-run", "--shot-json", "--lut",
                    "--lens-profile"}
# Those that name a file with an image for every frame, and what it is called on the node.
IMAGES = {"--out": "image", "--out-hdr": "linear", "--out-exr": "beauty", "--out-albedo": "albedo",
          "--out-normal": "normal", "--out-clay": "clay"}
SWITCHES = {"--strict"}  # the options of sora-cli that take no value
SCENE_OPTIONS = "--gltf", "--scene-file"  # these name a file, too
# Where the time of a node goes. other_ms: launching sora-cli, its last files, and the way back.
PARTS = ("render_ms", "warmup_ms", "startup_ms", "other_ms")


class Chunk(NamedTuple):
    start: int
    count: int

    def __str__(self):
        return f"{self.start}:{self.count}"


def chunk_size(frames, nodes):
    """Frames per chunk if nobody says otherwise. Every chunk costs a start and a warm-up, so long sequences are cut
    into longer ones; but a node that is slower than the others should not keep them waiting with its last one."""
    return min(max(-(-frames.count // (CHUNKS_PER_NODE * nodes)), CHUNK_SIZES[0]), CHUNK_SIZES[1])


def split(frames, size):
    """Chunks of at most `size` frames. Their lengths differ by one at most: a short rest would be mostly warm-up."""
    n = -(-frames.count // size)
    edges = [frames.start + frames.count * i // n for i in range(n + 1)]
    return [Chunk(a, b - a) for a, b in zip(edges, edges[1:])]


# --- nodes ---------------------------------------------------------------------------------------
# run() leaves the files that sora-cli writes for `arguments` in `directory`. `inputs` are the files the
# arguments refer to, {name: path}. Raises subprocess.SubprocessError.

class LocalNode:
    remote = False

    def __init__(self, name, cli):
        self.name, self.cli = name, cli

    def run(self, arguments, inputs, directory, timeout):
        for name, path in inputs.items():
            shutil.copyfile(path, directory / name)
        subprocess.run([self.cli, *arguments], cwd=directory, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       timeout=timeout, check=True)


class SshNode:
    remote = True

    def __init__(self, address):
        """`address` is <host> with sora-cli on its PATH, or <host>:<path>, relative to the home directory."""
        self.name = address
        self.host, _, path = address.partition(":")
        if not self.host or self.host.startswith("-"):
            raise ValueError(f"not a host: {address!r}")
        path = path.removeprefix("~/")
        self.cli = "sora-cli" if not path else ("" if path.startswith("/") else '"$HOME"/') + shlex.quote(path)

    def run(self, arguments, inputs, directory, timeout):
        # Everything travels through one connection: the inputs on the way there, the results on the way back.
        # Stream tar extraction directly from stdout to avoid a redundant temp-file copy on disk.
        script = ('d=$(mktemp -d "${TMPDIR:-/tmp}/sora-XXXXXX") && trap \'rm -rf "$d"\' EXIT && '
                  'trap "exit 1" HUP INT TERM && cd "$d" && tar -xf - && '
                  f'{self.cli} {shlex.join(arguments)} >/dev/null && COPYFILE_DISABLE=1 tar -cf - .')
        with tempfile.TemporaryFile() as sent:
            with tarfile.open(fileobj=sent, mode="w", dereference=True) as archive:
                for name, path in inputs.items():
                    archive.add(path, name)
            sent.seek(0)
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
                   "-o", "Compression=no", "-c", "aes128-gcm@openssh.com",
                   self.host, f"sh -c {shlex.quote(script)}"]
            proc = subprocess.Popen(cmd, stdin=sent, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stderr_chunks = []
            def _drain_stderr():
                stderr_chunks.append(proc.stderr.read())
            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                    for member in archive:
                        name = member.name.removeprefix("./")
                        if member.isfile() and "/" not in name:  # never outside of `directory`
                            src = archive.extractfile(member)
                            if src is not None:
                                with open(directory / name, "wb") as file:
                                    shutil.copyfileobj(src, file)
            except tarfile.ReadError:
                pass
            finally:
                if proc.stdout:
                    proc.stdout.close()
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            err_thread.join(timeout=5)
            stderr_bytes = b"".join(stderr_chunks)
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd, output=b"", stderr=stderr_bytes)


# --- rendering -----------------------------------------------------------------------------------

def numbered(path, frame):
    """The name sora-cli gives to a frame of a sequence."""
    return path.with_name(f"{path.stem}_{frame:04d}{path.suffix}")


def render_chunk(args, node, chunk):
    """Renders a chunk on a node, puts its frames in their place and returns where the time went."""
    started = time.monotonic()
    outputs = {option: (f"{IMAGES[option]}{path.suffix}", path) for option, path in args.images.items()}
    inputs = {option: (f"{name}{path.suffix}", path)
              for option, name, path in (("--shot-json", "shot", args.shot_json), ("--lut", "look", args.lut),
                                         ("--lens-profile", "lens", args.lens_profile)) if path}
    # sora-cli runs in a directory of its own. Here it can still read the scene where it is, next to what belongs to it.
    scene = args.scene_args
    if scene and node.remote:
        inputs[scene[0]] = f"scene{Path(scene[1]).suffix}", Path(scene[1])
        scene = []
    arguments = [*args.cli_args, *scene, "--frame-range", str(chunk), "--diagnostics-json", "diagnostics.json"]
    if args.warmup:
        arguments += ["--warmup", str(args.warmup)]
    for option, (name, _) in {**inputs, **outputs}.items():
        arguments += [option, name]

    # Next to the results, so that putting the frames in their place takes no time.
    with tempfile.TemporaryDirectory(prefix=".chunk-", dir=next(iter(outputs.values()))[1].parent) as directory:
        directory = Path(directory)
        node.run(arguments, dict(inputs.values()), directory, args.timeout)
        diagnostics = directory / "diagnostics.json"
        if not diagnostics.is_file():
            raise ValueError("the diagnostics are missing")
        run = json.loads(diagnostics.read_text())
        if (run["first_frame"], len(run["frame_ms"])) != chunk:
            raise ValueError("the diagnostics are of other frames")
        moves = [(directory / numbered(Path(name), k), numbered(path, k))
                 for name, path in outputs.values() for k in range(chunk.start, chunk.start + chunk.count)]
        for source, _ in moves:
            if not source.is_file():
                raise ValueError(f"{source.name} is missing")
        for source, target in moves:
            shutil.move(source, target)

    first = run["frames"][0]
    parts = {"render_ms": sum(run["frame_ms"]), "warmup_ms": first["warmup_ms"],
             "startup_ms": first["total_ms"] - first["warmup_ms"] - run["frame_ms"][0]}
    parts["other_ms"] = 1000 * (time.monotonic() - started) - sum(parts.values())
    return {"node": node.name, "first_frame": chunk.start, "frames": chunk.count, **parts}


def reason(error):
    """One line about a failed chunk."""
    if not isinstance(error, subprocess.CalledProcessError):
        return str(error) or type(error).__name__
    lines = error.stderr.decode(errors="replace").split("\n") if error.stderr else []
    lines = [line.strip() for line in lines if line.strip()] or ["no message"]
    # sora-cli prints its usage after the message.
    return f"exit code {error.returncode}: {next((x for x in lines if x.startswith('sora-cli:')), lines[-1])}"


def blames_node(error):
    """Did sora-cli not even get to its work? ssh fails with 255, a shell that finds no program with 126 or 127."""
    if isinstance(error, subprocess.CalledProcessError):
        return error.returncode in (126, 127, 255)
    return isinstance(error, (OSError, subprocess.TimeoutExpired))


def tries(error):
    """How often a node may fail with a chunk. Invalid samples come from the scene: the same node finds them again. So it
    is with what --strict refuses, though another node may have more memory."""
    final = isinstance(error, subprocess.CalledProcessError) and error.returncode in (INVALID_SAMPLES, REFUSED)
    return 1 if final else PATIENCE


def distribute(nodes, chunks, work):
    """Calls work(node, chunk) for every chunk, each node in a thread of its own. Returns the chunks nobody could do.

    A node that cannot be reached, or does not run sora-cli, is given up after PATIENCE failures in a row. Any other
    failure is held against the chunk, however many there are: it goes to the end of the queue, for nodes that have
    not failed with it, or not often enough. So bad chunks never cost a good node, and a node that does everything
    wrong never costs a chunk that another one can render.
    """
    waiting, busy, changed = collections.deque(chunks), 0, threading.Condition()

    def serve(node):
        nonlocal busy
        failures, left = 0, {}  # in a row; how often this node may still try a chunk that it has failed with
        while failures < PATIENCE:
            with changed:
                def next_chunk():
                    return next((c for c in waiting if left.get(c, PATIENCE) > 0), None)
                changed.wait_for(lambda: next_chunk() or not busy)  # a chunk in work may still come back
                chunk = next_chunk()
                if not chunk:
                    return
                waiting.remove(chunk)
                busy += 1
            error = None
            try:
                work(node, chunk)
            except Exception as e:  # whatever it is, the chunk is not done
                error = e
            if error and blames_node(error):
                failures += 1
            else:
                failures = 0
                if error:
                    left[chunk] = min(left.get(chunk, PATIENCE), tries(error)) - 1
            with changed:
                busy -= 1
                if error:
                    waiting.append(chunk)
                    print(f"{node.name}: frames {chunk} failed: {reason(error)}", file=sys.stderr)
                changed.notify_all()
        print(f"{node.name}: given up after {PATIENCE} failures in a row", file=sys.stderr)

    threads = [threading.Thread(target=serve, args=(node,), daemon=True) for node in nodes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sorted(waiting)


# --- results -------------------------------------------------------------------------------------

def load_baseline(args):
    """Time per frame of Cycles, and what keeps it from being the one S_c is defined with."""
    data = json.loads(args.baseline.read_text())
    problems = []
    if data["TIMING_VALID"] is not True:
        problems = [f"baseline: {p}" for p in data.get("timing_problems") or ["its timing is not valid"]]
    with tempfile.TemporaryDirectory() as directory:
        scene = Path(directory) / "scene.json"
        files = [x for option, path in (("--shot-json", args.shot_json), ("--lens-profile", args.lens_profile)) if path
                 for x in (option, path)]
        export = subprocess.run([args.cli, *args.cli_args, *args.scene_args, *files, "--export-scene-json", scene],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if export.returncode:  # a thin lens, distortion or motion blur, for example, which no baseline has
            error = subprocess.CalledProcessError(export.returncode, args.cli, stderr=export.stderr)
            problems.append(f"baseline: cannot be compared with this scene: {reason(error)}")
        elif hashlib.sha256(scene.read_bytes()).hexdigest() != data["scene_sha256"]:
            problems.append("baseline: measured with another scene, camera or size")
    return data["steady_ms_per_frame"], problems


def summarize(records, nodes, wall_ms, baseline=None, missing=()):
    """`records` come from render_chunk(), `baseline` from load_baseline(), `missing` from distribute()."""
    frames = sum(r["frames"] for r in records)
    share = {part: sum(r[part] for r in records) / (wall_ms * len(nodes)) for part in PARTS}
    share["idle_ms"] = 1 - sum(share.values())  # nothing to do, or work that came to nothing
    summary = {
        "complete": not missing,
        "missing": [str(chunk) for chunk in missing],  # as for --frame-range
        "frames": frames,
        "wall_ms": wall_ms,
        "effective_ms_per_frame": wall_ms / frames if frames else None,
        "node_ms_per_frame": sum(r["render_ms"] for r in records) / frames if frames else None,
        "share_of_node_time": {part.removesuffix("_ms"): value for part, value in share.items()},
        "nodes": [{"node": node.name, "chunks": sum(r["node"] == node.name for r in records),
                   "frames": sum(r["frames"] for r in records if r["node"] == node.name)} for node in nodes],
        "chunks": records,
    }
    if baseline:
        baseline_ms, problems = baseline
        if missing:
            problems = [*problems, f"{sum(chunk.count for chunk in missing)} frames are missing"]
        s_c = baseline_ms / summary["effective_ms_per_frame"] if frames else None
        summary.update(baseline_ms_per_frame=baseline_ms, S_c=None if problems else s_c,
                       raw_S_c_unverified=s_c if problems else None, S_c_problems=problems)
    return summary


def report(summary):
    if not summary["frames"]:
        print("\nno frame has been rendered")
        return
    print(f"\n{summary['frames']} frames in {summary['wall_ms'] / 1000:.2f} s: "
          f"{summary['effective_ms_per_frame']:.2f} ms per frame, {summary['node_ms_per_frame']:.2f} ms inside a node")
    print("node time: " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in summary["share_of_node_time"].items()))
    for node in summary["nodes"]:
        print(f"  {node['node']}: {node['frames']} frames in {node['chunks']} chunks")
    if "S_c" in summary:
        print(f"S_c = {summary['S_c']:.1f}x" if summary["S_c"] is not None else
              f"S_c = null (raw_S_c_unverified = {summary['raw_S_c_unverified']:.1f}x)")
        for problem in summary["S_c_problems"]:
            print(f"  {problem}")


def frame_range(text):
    start, _, count = text.partition(":")
    if not (start.isdecimal() and count.isdecimal() and int(count) > 0):
        raise argparse.ArgumentTypeError(f"expected <start>:<count>, got {text!r}")
    return Chunk(int(start), int(count))


def positive(text):
    if not (text.isdecimal() and int(text) > 0):
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return int(text)


def not_negative(text):
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"expected zero or a positive integer, got {text!r}")
    return int(text)


def other_files(option, path):
    """The files that a scene refers to. Raises ValueError if it cannot be read."""
    data = path.read_bytes()
    if data[:4] == b"glTF":
        length, kind = struct.unpack_from("<I4s", data, 12) if len(data) >= 20 else (0, b"")
        if kind != b"JSON":
            raise ValueError("a .glb without a JSON chunk")
        data = data[20:20 + length]
    root = json.loads(data)

    def values(*path):
        """What is under a path of keys; None stands for every entry of a list or an object."""
        found = [root]
        for key in path:
            if key is None:
                found = [v for x in found for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ())]
            else:
                found = [x[key] for x in found if isinstance(x, dict) and key in x]
        return [x for x in found if isinstance(x, str)]

    if option == "--gltf":
        uris = values("buffers", None, "uri") + values("images", None, "uri")
        return [uri for uri in uris if not uri[:5].lower() == "data:"]
    others = []
    for name in values("gltf") + values("gltf", "path"):
        others.append(name)
        try:  # what that file needs in turn, by names that are relative to the scene file as well
            others += [str(Path(name).parent / uri) for uri in other_files("--gltf", path.parent / name)]
        except (OSError, ValueError, struct.error):
            pass  # sora-cli tells what is wrong with it
    return (others + values("environment_map", "image") + values("textures", None, "image") + values("meshes", None, "obj") +
            values("look", "lut"))


def options_of(cli_args):
    """The options of sora-cli with their values, as lists of one or two strings. Raises ValueError."""
    options, rest = [], list(cli_args)
    while rest:
        size = 1 if rest[0] in SWITCHES else 2
        if len(rest) < size:
            raise ValueError(f"{rest[0]} has no value or is one too many")
        options.append(rest[:size])
        del rest[:size]
    return options


def take_scene(parser, args):
    """Moves the option that names a scene file from cli_args to scene_args, with an absolute path."""
    args.scene_args, kept = [], []
    for option, *value in options_of(args.cli_args):
        if option not in SCENE_OPTIONS:
            kept += [option, *value]
            continue
        value, = value
        if args.scene_args:
            parser.error(f"more than one of {' and '.join(SCENE_OPTIONS)}")
        path = Path(value).resolve()
        if not path.is_file():
            parser.error(f"{value} does not exist")
        if option == "--gltf" and args.baseline:
            parser.error("there is no baseline for --gltf")
        if args.ssh:
            try:
                others = other_files(option, path)
            except (ValueError, struct.error) as error:
                parser.error(f"{value}: {error}")
            if others:
                parser.error(f"{value} needs other files, which are not sent to SSH nodes: {', '.join(others[:3])}")
        args.scene_args = [option, str(path)]
    args.cli_args = kept


def tell_apart(nodes):
    """Numbers the nodes that have the same name, such as two processes on one host."""
    names = [node.name for node in nodes]
    for i, node in enumerate(nodes):
        if names.count(names[i]) > 1:
            node.name = f"{names[i]} #{names[:i + 1].count(names[i])}"
    return nodes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="%(prog)s [options] -- <options of sora-cli>")
    parser.add_argument("--frame-range", type=frame_range, required=True, metavar="START:COUNT")
    parser.add_argument("--out", type=Path, help="tone-mapped frames, .png or .qoi")
    parser.add_argument("--out-hdr", type=Path, help="linear frames, .bin")
    parser.add_argument("--out-exr", type=Path, help="linear frames, .exr; with --aov on behind the --, also the layers "
                                                     "of the first surface")
    parser.add_argument("--out-albedo", type=Path, help="albedo of the first surface, .bin or .exr")
    parser.add_argument("--out-normal", type=Path, help="normal of the first surface, .bin or .exr")
    parser.add_argument("--out-clay", type=Path, help="grey picture of the shapes, .png or .qoi")
    parser.add_argument("--local", type=not_negative, help="processes on this machine; default: 1, or 0 with --ssh")
    parser.add_argument("--ssh", type=SshNode, action="append", default=[], metavar="HOST[:PATH]",
                        help="a node and its sora-cli; repeat it for more nodes, or for two processes on one")
    parser.add_argument("--chunk", "--chunk-size", type=positive, metavar="FRAMES",
                        help="frames per chunk at most; default: 64 to 256, by the length of the range and the "
                             "number of nodes")
    parser.add_argument("--warmup", type=not_negative,
                        help="hidden frames before a chunk; default: 8 in the fast mode, else 0")
    parser.add_argument("--timeout", type=positive, metavar="SECONDS", help="for one chunk; default: none")
    parser.add_argument("--shot-json", type=Path)
    parser.add_argument("--lut", type=Path)
    parser.add_argument("--lens-profile", type=Path)
    parser.add_argument("--cli", type=Path, default=ROOT / "build" / "sora-cli", help="sora-cli on this machine")
    parser.add_argument("--baseline", type=Path, help="bench/blender_baseline.json, to get S_c")
    parser.add_argument("--report", type=Path, help="JSON file with the times of every chunk")
    parser.add_argument("cli_args", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    reserved = RESERVED_OPTIONS.intersection(args.cli_args)
    if reserved:
        parser.error(f"not allowed behind the --: {', '.join(sorted(reserved))}")
    try:
        options = {option: value[0] if value else None for option, *value in options_of(args.cli_args)}
    except ValueError as error:
        parser.error(f"behind the --, {error}")
    args.images = {option: path for option in IMAGES if (path := getattr(args, option[2:].replace("-", "_")))}
    if not args.images:
        parser.error(f"pass at least one of {', '.join(IMAGES)}")
    for path in filter(None, (args.shot_json, args.lut, args.lens_profile, args.baseline)):
        if not path.is_file():
            parser.error(f"{path} does not exist")
    take_scene(parser, args)
    args.cli = args.cli.resolve()
    if args.local is None:
        args.local = 0 if args.ssh else 1
    if (args.local or args.baseline) and not args.cli.is_file():
        parser.error(f"{args.cli} does not exist: cmake --build build -j")
    if args.warmup is None:
        args.warmup = WARMUP if options.get("--mode") == "fast" else 0
    args.nodes = tell_apart([LocalNode(f"local {i + 1}", args.cli) for i in range(args.local)] + args.ssh)
    if not args.nodes:
        parser.error("there is no node: pass --local and / or --ssh")
    if args.chunk is None:
        args.chunk = chunk_size(args.frame_range, len(args.nodes))
    return args


def main(argv=None):
    args = parse_args(argv)
    baseline = load_baseline(args) if args.baseline else None
    for path in args.images.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    chunks, records = split(args.frame_range, args.chunk), []

    def work(node, chunk):
        records.append(render_chunk(args, node, chunk))
        print(f"[{len(records)}/{len(chunks)}] frames {chunk} from {node.name}", flush=True)

    started = time.monotonic()
    missing = distribute(args.nodes, chunks, work)
    wall_ms = 1000 * (time.monotonic() - started)
    summary = summarize(records, args.nodes, wall_ms, baseline, missing)
    report(summary)
    if args.report:
        args.report.write_text(json.dumps(summary, indent=1) + "\n")
    if missing:
        print(f"missing: --frame-range {', '.join(map(str, missing))}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
