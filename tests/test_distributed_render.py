"""Tests of the distributed renderer: chunks, nodes that fail, the way over SSH, and what it reports.

    python3 -m unittest discover -s tests -p "test_*.py"

A stand-in for sora-cli and one for ssh, which runs the remote command here, do for most of it. The tests of the
real sora-cli use $SORA_CLI, else build/sora-cli, and are skipped when neither exists.
"""

import contextlib
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import distributed_render as distributed  # noqa: E402
from distributed_render import Chunk  # noqa: E402

CLI = Path(os.environ.get("SORA_CLI") or ROOT / "build" / "sora-cli").resolve()

# Writes text files that say which frame they are and what they were rendered with. `faults` next to it holds
# {first frame: [exit code or "short", ...]}, one entry for every time that chunk is to go wrong.
STUB_CLI = '''#!{python}
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if "--export-scene-json" in options:
    open(options["--export-scene-json"], "w").write("the scene")
    sys.exit(0)
start, count = map(int, options["--frame-range"].split(":"))
with open(os.path.join(here, "calls"), "a") as calls:
    calls.write(json.dumps([sorted(os.listdir(".")), sys.argv[1:]]) + "\\n")
fault = 0
marks = os.path.join(here, "faults", str(start))
if os.path.isdir(marks) and os.listdir(marks):
    mark = os.path.join(marks, sorted(os.listdir(marks))[0])
    fault = open(mark).read()
    os.remove(mark)
if fault and fault != "short":
    print("sora-cli: it broke\\nusage: a lot of text", file=sys.stderr)
    sys.exit(int(fault))
seen = "".join(open(options[o]).read() for o in ("--shot-json", "--lut") if o in options)
for option in ("--out", "--out-hdr"):
    if option in options:
        stem, suffix = os.path.splitext(options[option])
        for k in range(start, start + count - (fault == "short")):
            open(f"{{stem}}_{{k:04d}}{{suffix}}", "w").write(f"{{option}} {{k}} {{seen}}")
frames = [{{"total_ms": 10.0, "warmup_ms": 0.0}} for _ in range(count)]
frames[0] = {{"total_ms": 50.0, "warmup_ms": 30.0}}
json.dump({{"first_frame": start, "frame_ms": [10.0] * count, "frames": frames}},
          open(options["--diagnostics-json"], "w"))
print("this must not get into the archive")
'''

# Everything ssh would do, except for the network: the last argument is a command for a shell in the home directory.
STUB_SSH = '''#!{python}
import os, sys
host, command = sys.argv[-2:]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssh_calls"), "a").write(host + "\\n")
if host == "down":
    print("ssh: connect to host down port 22: Connection refused", file=sys.stderr)
    sys.exit(255)
os.chdir(os.environ["HOME"])
os.execv("/bin/sh", ["sh", "-c", command])
'''


class Chunks(unittest.TestCase):
    def test_every_frame_once(self):
        for start in (0, 7):
            for count in range(1, 40):
                for size in (1, 3, 8, 100):
                    chunks = distributed.split(Chunk(start, count), size)
                    frames = [k for c in chunks for k in range(c.start, c.start + c.count)]
                    self.assertEqual(frames, list(range(start, start + count)))
                    lengths = [c.count for c in chunks]
                    self.assertLessEqual(max(lengths), size)
                    self.assertLessEqual(max(lengths) - min(lengths), 1)

    def test_no_more_chunks_than_needed(self):
        self.assertEqual(distributed.split(Chunk(0, 128), 64), [(0, 64), (64, 64)])
        self.assertEqual(distributed.split(Chunk(10, 65), 64), [(10, 32), (42, 33)])

    def test_long_ranges_get_long_chunks(self):
        for count, nodes, size in ((8, 1, 64), (384, 1, 64), (768, 2, 64), (769, 2, 65), (1200, 2, 100),
                                   (100_000, 3, 256)):
            self.assertEqual(distributed.chunk_size(Chunk(5, count), nodes), size)


class Distribute(unittest.TestCase):
    """The queue alone, with functions in place of renderers."""

    def run_nodes(self, names, chunks, work):
        nodes = [distributed.LocalNode(name, None) for name in names]
        with contextlib.redirect_stderr(io.StringIO()) as log:
            missing = distributed.distribute(nodes, chunks, work)
        return missing, log.getvalue()

    def test_a_dead_node_costs_nothing_but_itself(self):
        chunks, done = distributed.split(Chunk(0, 20), 1), []

        def work(node, chunk):
            if node.name == "dead":
                raise OSError("no route")
            done.append(chunk)
        missing, log = self.run_nodes(["dead", "good"], chunks, work)
        self.assertEqual((missing, sorted(done)), ([], chunks))
        self.assertLessEqual(log.count("no route"), distributed.PATIENCE)

    def test_a_node_may_stumble(self):
        chunks, done, stumbled = distributed.split(Chunk(0, 12), 1), [], set()

        def work(_, chunk):  # every chunk fails once: never twice in a row with one node
            if chunk not in stumbled and chunk.start % 2 == 0:
                stumbled.add(chunk)
                raise OSError("hiccup")
            done.append(chunk)
        missing, log = self.run_nodes(["only"], chunks, work)
        self.assertEqual((missing, sorted(done), log.count("hiccup")), ([], chunks, 6))

    def test_a_chunk_that_always_fails_comes_last(self):
        chunks, done = distributed.split(Chunk(0, 10), 1), []

        def work(_, chunk):
            if chunk.start == 3:
                raise ValueError("bad frame")
            done.append(chunk.start)
        for names in (["a"], ["a", "b", "c"]):
            done.clear()
            missing, log = self.run_nodes(names, chunks, work)
            self.assertEqual((missing, sorted(done)), ([(3, 1)], [k for k in range(10) if k != 3]))
            self.assertEqual(log.count("bad frame"), distributed.PATIENCE * len(names))
            self.assertNotIn("given up", log)

    def failure(self, code):
        return subprocess.CalledProcessError(code, "sora-cli", stderr=b"sora-cli: it broke")

    def test_bad_chunks_do_not_cost_a_good_node(self):
        chunks = distributed.split(Chunk(0, 12), 1)
        for bad in ((0, 1), (0, 1, 2, 3, 7, 11), range(12)):
            for error in (self.failure(3), self.failure(1), self.failure(-11), ValueError("short")):
                for names in (["only"], ["a", "b", "c"]):
                    done = []

                    def work(_, chunk):
                        if chunk.start in bad:
                            raise error
                        done.append(chunk.start)
                    missing, log = self.run_nodes(names, chunks, work)
                    self.assertEqual([c.start for c in missing], list(bad))
                    self.assertEqual(sorted(done), [k for k in range(12) if k not in bad])
                    self.assertNotIn("given up", log)

    def test_invalid_samples_are_not_looked_for_twice_on_a_node(self):
        tried = []

        def work(node, chunk):
            tried.append((node.name, chunk.start))
            if chunk.start == 1:
                raise self.failure(3)
        missing, _ = self.run_nodes(["a", "b"], distributed.split(Chunk(0, 4), 1), work)
        self.assertEqual(missing, [(1, 1)])
        self.assertEqual(sorted(t for t in tried if t[1] == 1), [("a", 1), ("b", 1)])

    def test_a_node_that_does_everything_wrong_costs_no_chunk(self):
        chunks = distributed.split(Chunk(0, 12), 1)
        for error in (self.failure(1), self.failure(3)):
            done = []

            def work(node, chunk):
                if node.name == "broken":
                    raise error
                time.sleep(0.002)  # so that the other one gets to see every chunk
                done.append(chunk)
            missing, _ = self.run_nodes(["broken", "good"], chunks, work)
            self.assertEqual((missing, sorted(done)), ([], chunks))

    def test_nodes_out_of_reach_are_given_up(self):
        chunks = distributed.split(Chunk(0, 12), 1)
        for error in (self.failure(255), self.failure(127), subprocess.TimeoutExpired("ssh", 1), OSError("no ssh")):
            tried = []

            def work(node, chunk):
                tried.append(chunk)
                raise error
            missing, log = self.run_nodes(["a", "b"], chunks, work)
            self.assertEqual((missing, log.count("given up")), (chunks, 2))
            self.assertEqual(len(tried), 2 * distributed.PATIENCE)

    def test_idle_nodes_wait_for_what_may_come_back(self):
        tried = []

        def work(node, _):
            tried.append(node.name)
            if tried[0] == node.name:  # the only chunk fails there, long after the other node has run out of work
                time.sleep(0.2)
                raise OSError("too late")
        missing, _ = self.run_nodes(["a", "b"], [Chunk(0, 1)], work)
        self.assertEqual(missing, [])
        self.assertEqual(len(set(tried)), 2)


class Runs(unittest.TestCase):
    """The whole script with the stand-ins."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name) / "it's a home"  # as hard to quote as possible
        self.tools, self.out = self.home / "my tools", Path(temp.name) / "out"
        self.tools.mkdir(parents=True)
        self.scratch = Path(temp.name) / "scratch"
        self.scratch.mkdir()
        self.cli = self.tools / "sora-cli"
        for path, text in ((self.cli, STUB_CLI), (self.tools / "ssh", STUB_SSH)):
            path.write_text(text.format(python=sys.executable))
            path.chmod(0o755)
        environment = {"PATH": f"{self.tools}{os.pathsep}{os.environ['PATH']}", "HOME": str(self.home),
                       "TMPDIR": str(self.scratch)}
        patch = mock.patch.dict(os.environ, environment)
        patch.start()
        self.addCleanup(patch.stop)

    def fault(self, start, *faults):
        directory = self.tools / "faults" / str(start)
        directory.mkdir(parents=True, exist_ok=True)
        for i, fault in enumerate(faults):
            (directory / str(i)).write_text(str(fault))

    def calls(self):
        return [json.loads(line) for line in (self.tools / "calls").read_text().splitlines()]

    def run_script(self, *args, cli_args=("--mode", "fast")):
        with contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(output):
            try:
                code = distributed.main(["--cli", str(self.cli), *map(str, args), "--", *cli_args])
            except SystemExit as error:  # argparse
                code = error.code
        return code, output.getvalue()

    def frames(self):
        return sorted(p.name for p in self.out.iterdir())

    def check_run(self, *nodes):
        shot, look = self.home / "a shot.json", self.home / "$look.cube"
        shot.write_text("shot ")
        look.write_text("look")
        code, output = self.run_script(*nodes, "--frame-range", "9995:10", "--chunk", 3, "--out", self.out / "f.qoi",
                                       "--out-hdr", self.out / "h.bin", "--shot-json", shot, "--lut", look,
                                       "--report", self.out / "report.json")
        self.assertEqual(code, 0, output)
        for k in range(9995, 10005):
            for name, option in ((f"f_{k:04d}.qoi", "--out"), (f"h_{k:04d}.bin", "--out-hdr")):
                self.assertEqual((self.out / name).read_text(), f"{option} {k} shot look")
        self.assertEqual(len(self.frames()), 21)  # and nothing else but the report
        self.assertEqual(list(self.scratch.iterdir()), [])
        for files, arguments in self.calls():
            self.assertEqual(files, ["look.cube", "shot.json"])
            self.assertEqual(arguments[:2], ["--mode", "fast"])
            self.assertEqual(arguments[arguments.index("--warmup") + 1], "8")
        summary = json.loads((self.out / "report.json").read_text())
        self.assertEqual(sum(node["frames"] for node in summary["nodes"]), 10)
        self.assertEqual(sorted(c["first_frame"] for c in summary["chunks"]), [9995, 9997, 10000, 10002])
        for chunk in summary["chunks"]:
            self.assertEqual([chunk[k] for k in ("render_ms", "warmup_ms", "startup_ms")],
                             [10 * chunk["frames"], 30, 10])
        return output

    def test_local_nodes(self):
        self.check_run("--local", 2)

    def test_ssh_nodes(self):
        self.check_run("--ssh", "user@one:my tools/sora-cli", "--ssh", f"two:{self.cli}", "--ssh", "three",
                       "--ssh", "four:~/my tools/sora-cli")
        hosts = (self.tools / "ssh_calls").read_text().split()
        self.assertEqual(len(hosts), 4)
        self.assertLessEqual(set(hosts), {"user@one", "two", "three", "four"})

    def test_two_processes_on_one_host_are_told_apart(self):
        address, report = f"one:{self.cli}", self.out / "report.json"
        code, output = self.run_script("--ssh", address, "--ssh", address, "--ssh", "two", "--frame-range", "0:12",
                                       "--chunk", 1, "--out", self.out / "f.png", "--report", report)
        self.assertEqual(code, 0, output)
        summary = json.loads(report.read_text())
        self.assertEqual([n["node"] for n in summary["nodes"]], [f"{address} #1", f"{address} #2", "two"])
        self.assertEqual(sum(n["frames"] for n in summary["nodes"]), 12)
        self.assertEqual(sum(n["chunks"] for n in summary["nodes"]), 12)

    def test_each_way_of_naming_a_remote_program(self):
        for address in ("one:my tools/sora-cli", f"one:{self.cli}", "one", "one:~/my tools/sora-cli"):
            with self.subTest(address=address):
                code, output = self.run_script("--ssh", address, "--frame-range", "0:1", "--out", self.out / "f.png")
                self.assertEqual((code, self.frames()), (0, ["f_0000.png"]), output)
                (self.out / "f_0000.png").unlink()

    def test_a_host_is_never_an_option(self):
        for address in ("-oProxyCommand=x", ":path", ""):
            code, _ = self.run_script("--ssh", address, "--frame-range", "0:1", "--out", self.out / "f.png")
            self.assertEqual(code, 2)
        self.assertFalse((self.tools / "ssh_calls").exists())

    def test_failed_chunks_are_rendered_again(self):
        for nodes, message in ((("--local", 2), "frames 0:2 failed: exit code 1: sora-cli: it broke"),
                               (("--ssh", "one", "--ssh", "two"), "frames 4:2 failed: image_0005.png is missing"),
                               (("--ssh", "one", "--ssh", "down"), "exit code 255: ssh: connect to host down")):
            with self.subTest(nodes=nodes):
                self.fault(0, 1)
                self.fault(4, "short")
                code, output = self.run_script(*nodes, "--frame-range", "0:8", "--chunk", 2,
                                               "--out", self.out / "f.png")
                self.assertEqual((code, self.frames()), (0, [f"f_{k:04d}.png" for k in range(8)]), output)
                self.assertIn(message, output)
                self.assertEqual(list((self.tools / "faults").glob("*/*")), [])

    def test_missing_frames_are_named(self):
        self.fault(2, *[3] * 9)
        for nodes in (("--local", 1), ("--ssh", "one")):
            code, output = self.run_script(*nodes, "--frame-range", "0:6", "--chunk", 2, "--out", self.out / "f.png")
            self.assertEqual(code, 1)
            self.assertEqual(self.frames(), [f"f_{k:04d}.png" for k in (0, 1, 4, 5)])  # none of the failed chunk
            self.assertIn("exit code 3: sora-cli: it broke", output)
            self.assertIn("missing: --frame-range 2:2", output)
            self.assertNotIn("given up", output)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_no_node_at_all(self):
        code, output = self.run_script("--ssh", "down", "--frame-range", "0:6", "--out", self.out / "f.png")
        self.assertEqual((code, self.frames()), (1, []))
        self.assertIn("Connection refused", output)
        self.assertIn("missing: --frame-range 0:6", output)

    def test_a_node_cannot_write_elsewhere(self):
        archive = self.tools / "answer.tar"
        with tarfile.open(archive, "w") as tar:
            for name in ("../evil", "image_0000.png/../../evil", str(self.home / "evil"), "sub/evil", "image_0000.png"):
                tar.addfile(tarfile.TarInfo(name))
            link = tarfile.TarInfo("diagnostics.json")
            link.type, link.linkname = tarfile.SYMTYPE, str(archive)
            tar.addfile(link)
        (self.tools / "ssh").write_text(f"#!/bin/sh\nexec cat {shlex.quote(str(archive))}\n")
        code, _ = self.run_script("--ssh", "one", "--frame-range", "0:1", "--out", self.out / "f.png")
        self.assertEqual((code, self.frames()), (1, []))
        self.assertEqual(list(self.home.parent.rglob("*evil*")), [])

    def test_a_node_that_hangs(self):
        self.cli.write_text("#!/bin/sh\nexec sleep 60\n")
        code, output = self.run_script("--timeout", 1, "--frame-range", "0:1", "--out", self.out / "f.png")
        self.assertEqual((code, self.frames()), (1, []))
        self.assertIn("timed out after 1 seconds", output)

    def test_warm_up_is_for_the_fast_mode(self):
        for cli_args, extra, expected in ((("--mode", "fast"), (), "8"), (("--mode", "fast"), ("--warmup", 0), None),
                                          (("--mode", "pt"), (), None), ((), ("--warmup", 5), "5")):
            (self.tools / "calls").unlink(missing_ok=True)
            code, output = self.run_script("--frame-range", "0:1", "--out", self.out / "f.png", *extra,
                                           cli_args=cli_args)
            self.assertEqual(code, 0, output)
            (_, arguments), = self.calls()
            options = dict(zip(arguments[::2], arguments[1::2]))
            self.assertEqual(options.get("--warmup"), expected)

    def test_usage_errors(self):
        good = "--frame-range", "0:2", "--out", self.out / "f.png"
        for args, cli_args in ((good[:2], ()), (good[2:], ()), (("--frame-range", "0:0", *good[2:]), ()),
                               (("--frame-range", "5", *good[2:]), ()), ((*good, "--local", 0), ()),
                               ((*good, "--chunk", 0), ()), ((*good, "--warmup", -1), ()), ((*good, "--local", -1), ()),
                               ((*good, "--lut", self.out / "none.cube"), ()),
                               (good, ("--frames", "3")), (good, ("--scene", "cornell", "--out", "x.png"))):
            with self.subTest(args=args, cli_args=cli_args):
                self.assertEqual(self.run_script(*args, cli_args=cli_args)[0], 2)
        self.assertFalse((self.tools / "calls").exists())

    # --- S_c ---

    def baseline(self, scene=b"the scene", valid=True, problems=("machine was busy",)):
        path = self.home / "baseline.json"
        path.write_text(json.dumps({
            "steady_ms_per_frame": 5000.0, "scene_sha256": hashlib.sha256(scene).hexdigest(), "TIMING_VALID": valid,
            "timing_problems": [] if valid else problems}))
        return path

    def summary_with(self, baseline, expected=0):
        report = self.out / "report.json"
        code, output = self.run_script("--frame-range", "0:4", "--out", self.out / "f.png", "--baseline", baseline,
                                       "--chunk", 2, "--report", report)
        self.assertEqual(code, expected, output)
        return json.loads(report.read_text()), output

    def test_s_c_counts_the_whole_run(self):
        summary, output = self.summary_with(self.baseline())
        self.assertAlmostEqual(summary["S_c"], 5000.0 / summary["effective_ms_per_frame"])
        self.assertEqual((summary["raw_S_c_unverified"], summary["S_c_problems"]), (None, []))
        self.assertEqual(summary["effective_ms_per_frame"], summary["wall_ms"] / 4)
        # The stand-in claims less time than it takes to start: the clock is that of this script.
        self.assertGreater(summary["wall_ms"], sum(c["other_ms"] for c in summary["chunks"]))
        self.assertAlmostEqual(sum(summary["share_of_node_time"].values()), 1)
        self.assertEqual((summary["complete"], summary["missing"]), (True, []))
        self.assertIn("S_c = ", output)

    def test_s_c_needs_a_valid_baseline_of_the_same_scene(self):
        for baseline, problem in (({"valid": False}, "machine was busy"), ({"scene": b"another"}, "another scene"),
                                  ({"valid": False, "problems": ()}, "not valid")):
            summary, output = self.summary_with(self.baseline(**baseline))
            self.assertIsNone(summary["S_c"])
            self.assertAlmostEqual(summary["raw_S_c_unverified"], 5000.0 / summary["effective_ms_per_frame"])
            self.assertIn(problem, " ".join(summary["S_c_problems"]))
            self.assertIn("S_c = null", output)

    def test_s_c_needs_all_frames(self):
        self.fault(2, *[3] * 9)
        summary, output = self.summary_with(self.baseline(), expected=1)
        self.assertEqual((summary["complete"], summary["missing"], summary["frames"]), (False, ["2:2"], 2))
        self.assertIsNone(summary["S_c"])
        self.assertAlmostEqual(summary["raw_S_c_unverified"], 5000.0 / summary["effective_ms_per_frame"])
        self.assertIn("2 frames are missing", summary["S_c_problems"])
        self.assertIn("S_c = null", output)

        self.fault(0, *[3] * 9)
        summary, output = self.summary_with(self.baseline(), expected=1)  # a run without any result has a report, too
        self.assertEqual((summary["complete"], summary["missing"], summary["frames"]), (False, ["0:2", "2:2"], 0))
        self.assertEqual((summary["S_c"], summary["raw_S_c_unverified"]), (None, None))
        self.assertIn("no frame has been rendered", output)


@unittest.skipUnless(CLI.is_file(), "sora-cli is not built")
class RealCli(unittest.TestCase):
    common = "--scene", "multilight", "--width", "64", "--height", "36"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def distributed(self, name, *args, cli_args):
        with contextlib.redirect_stdout(io.StringIO()):
            code = distributed.main(["--cli", str(CLI), "--local", "2", "--out", str(self.dir / f"{name}.qoi"),
                                     "--out-hdr", str(self.dir / f"{name}.bin"), "--report",
                                     str(self.dir / "report.json"), *args, "--", *self.common, *cli_args])
        self.assertEqual(code, 0)
        return json.loads((self.dir / "report.json").read_text())

    def test_samples_per_pixel_by_default(self):
        for mode, spp in (("pt", 16), ("fast", 1)):
            run = subprocess.run([CLI, *self.common, "--mode", mode], check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(run.stdout)["spp"], spp)
        run = subprocess.run([CLI, *self.common, "--mode", "fast", "--spp", "1025"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("at most 1024 spp", run.stderr)

    def test_independent_frames_are_the_same_as_from_one_process(self):
        cli_args = "--spp", "2"
        self.distributed("many", "--frame-range", "3:7", "--chunk", "2", cli_args=cli_args)
        subprocess.run([CLI, *self.common, *cli_args, "--frame-range", "3:7", "--out", self.dir / "one.qoi",
                        "--out-hdr", self.dir / "one.bin"], check=True, stdout=subprocess.DEVNULL)
        for k in range(3, 10):
            for suffix in ("qoi", "bin"):
                self.assertEqual((self.dir / f"many_{k:04d}.{suffix}").read_bytes(),
                                 (self.dir / f"one_{k:04d}.{suffix}").read_bytes())

    def test_chunks_of_the_fast_mode_warm_up(self):
        summary = self.distributed("fast", "--frame-range", "0:12", "--chunk", "6", "--warmup", "4",
                                   cli_args=("--mode", "fast", "--spp", "1"))
        first, second = sorted(summary["chunks"], key=lambda c: c["first_frame"])
        self.assertEqual((first["first_frame"], second["first_frame"]), (0, 6))
        self.assertEqual(first["warmup_ms"], 0)  # nothing comes before frame 0
        self.assertGreater(second["warmup_ms"], 0)
        self.assertEqual(len(list(self.dir.glob("fast_*"))), 24)


if __name__ == "__main__":
    unittest.main()
