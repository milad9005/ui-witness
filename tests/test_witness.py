"""Tests of bin/witness with a fake agent-device and a fake adb (no phone, simulator or emulator).

Run from the repository: python3 -I -m unittest tests.test_witness   (or: python3 -I -m unittest)
A recorded action takes about 3 s here (the step's own waits for quiet and for a still picture, and tape.py).
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
WITNESS = LAB / "bin/witness"
APP = "com.example.app"
STAGED = LAB / "android/.local/attach/libledgeragent.so"


def load_witness_module():
    spec = importlib.util.spec_from_file_location("witness", LAB / "bin/witness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def phone_wall(ledger):
    """The fake phone's time at its next marker (fake_adb.py's date: just after the ledger's last line)."""
    lines = [json.loads(line) for line in Path(ledger).read_text().splitlines() if line.strip()]
    header = lines[0]["hdr"]
    last = max((value["t"] for row in lines[1:] for value in [row, *row.values()] if isinstance(value, dict) and isinstance(value.get("t"), (int, float))), default=0)
    return header["wall"] + max(2, last + 0.05 - header["t0"])


class Phone(unittest.TestCase):
    """A fresh fake phone, fake launcher and field folder per test."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="witness-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.phone = self.tmp / "phone"
        self.field = self.tmp / "field"
        self.phone.mkdir()
        for name, script in (("agent-device", "fake_device.py"), ("adb", "fake_adb.py")):
            path = self.tmp / name
            path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{LAB / "tests" / script}" "$@"\n')
            path.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith(("WITNESS", "FAKE_", "AGENT_DEVICE", "TAPE_"))}
        self.env.update(FAKE_PHONE=str(self.phone), AGENT_DEVICE_REAL=str(self.tmp / "agent-device"),
                        LAB_ADB=str(self.tmp / "adb"), ANDROID_SERIAL="emulator-5554", WITNESS_LEAD="lab",
                        WITNESS_FIELD=str(self.field), WITNESS_FAST="1", WITNESS_CONFIG="none")
        # (each call waits for its step, so its lines come with it; the default, async, is tested in Async)
        self.env["WITNESS_WAIT"] = "sync"

    def witness(self, *args, **env):
        return subprocess.run([str(WITNESS), *args], capture_output=True, text=True, env=dict(self.env, **env), timeout=60)

    def fake(self, *args, **env):
        """The same command straight to the fake launcher: what the witness must reproduce (on a phone of its
        own, so the test phone's logs and processes stay as the witness left them)."""
        reference = self.tmp / "reference"
        reference.mkdir(exist_ok=True)
        return subprocess.run([self.env["AGENT_DEVICE_REAL"], *args], capture_output=True, text=True,
                              env=dict(self.env, FAKE_PHONE=str(reference), **env), timeout=60)

    def calls(self, log):
        path = self.phone / log
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def tape_lines(self, result):
        return [line for line in result.stderr.splitlines() if line.startswith("[tape] ")]

    def driver_part(self, result):
        """stderr without the witness's own lines (which come last)."""
        return "".join(line for line in result.stderr.splitlines(keepends=True) if not line.startswith("[tape] "))

    def usage(self):
        path = self.field / "lab/usage.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def assertPassedThrough(self, result, *args, **env):
        expected = self.fake(*args, **env)
        self.assertEqual(result.stdout, expected.stdout)
        self.assertEqual(self.driver_part(result), expected.stderr)
        self.assertEqual(result.returncode, expected.returncode)
        lines = result.stderr.splitlines()
        tape = self.tape_lines(result)
        self.assertEqual(lines[len(lines) - len(tape):], tape, "the [tape] lines come after the driver's output")
        self.assertLessEqual(len(tape), 8)


class ReadOnly(Phone):
    def test_read_only_commands_only_pass_through(self):
        for args, code in ((["snapshot", "-i"], "4"), (["find", "text", "Save", "exists"], "0"), (["keyboard", "status"], "0"),
                           (["get", "text", "@e3"], "1"), (["wait", "text", "Done"], "0"), (["close"], "0"), (["help"], "0")):
            with self.subTest(args=args):
                verb = args[0].upper()
                result = self.witness(*args, **{f"FAKE_EXIT_{verb}": code})
                self.assertPassedThrough(result, *args, **{f"FAKE_EXIT_{verb}": code})
                self.assertEqual(self.tape_lines(result), [])
        self.assertEqual(self.calls("adb.log"), [], "a read-only command touches nothing on the phone")
        self.assertEqual(self.usage(), [])
        self.assertFalse((self.field / "lab/runs").exists())

    def test_witness_off_passes_actions_through(self):
        result = self.witness("press", "@e1", WITNESS="0", FAKE_EXIT_PRESS="2")
        self.assertPassedThrough(result, "press", "@e1", FAKE_EXIT_PRESS="2")
        self.assertEqual(self.tape_lines(result), [])
        self.assertEqual(self.calls("adb.log"), [])

    def test_open_remembers_the_package(self):
        result = self.witness("open", APP, "--activity", "x")
        self.assertPassedThrough(result, "open", APP, "--activity", "x")
        self.assertEqual(json.loads((self.field / "lab/.witness-state.json").read_text())["app"], APP)

    def test_no_app_known(self):
        result = self.witness("press", "@e1")
        self.assertEqual(result.stdout, "fake press: ok\n")
        self.assertEqual(self.tape_lines(result), ["[tape] off: no app yet: set WITNESS_APP, or open the app through this launcher (actions are not recorded)"])
        self.assertEqual(result.returncode, 0)

    def test_no_lead(self):
        """WITNESS_LEAD is an optional label: without it the home itself holds the runs and state."""
        self.witness("open", APP, WITNESS_LEAD="")
        self.assertEqual(json.loads((self.field / ".witness-state.json").read_text())["app"], APP)
        result = self.witness("scroll", "down", WITNESS_LEAD="", FAKE_EXIT_SCROLL="5", WITNESS_APP="")
        self.assertPassedThrough(result, "scroll", "down", FAKE_EXIT_SCROLL="5")
        self.assertNotIn("WITNESS_LEAD", result.stderr)
        self.assertEqual(json.loads((self.field / "usage.jsonl").read_text().splitlines()[-1])["lead"], "")

    def test_a_lead_that_is_not_a_plain_name(self):
        result = self.witness("scroll", "down", WITNESS_LEAD="../elsewhere", WITNESS_APP=APP)
        self.assertPassedThrough(result, "scroll", "down")
        self.assertEqual(self.tape_lines(result), ["[tape] off: WITNESS_LEAD must be a plain name (letters, digits, . _ -), "
                                                   "not '../elsewhere' (actions are not recorded)"])
        self.assertFalse(self.field.exists())

    def test_a_label_and_its_old_name(self):
        """WITNESS_LABEL names the home's subfolder; WITNESS_LEAD (its old name) still does, and the label wins over it;
        usage.jsonl keeps it as "label", and as "lead" for the tallies that read that field."""
        env = dict(WITNESS_LEAD="", WITNESS_LABEL="qa")
        self.witness("open", APP, **env)
        self.assertEqual(json.loads((self.field / "qa/.witness-state.json").read_text())["app"], APP)
        self.witness("scroll", "down", FAKE_EXIT_SCROLL="5", **env)
        entry = json.loads((self.field / "qa/usage.jsonl").read_text().splitlines()[-1])
        self.assertEqual((entry["label"], entry["lead"]), ("qa", "qa"))
        self.witness("open", APP, WITNESS_LEAD="old", WITNESS_LABEL="new")
        self.assertTrue((self.field / "new/.witness-state.json").exists())
        self.assertFalse((self.field / "old").exists(), "WITNESS_LABEL wins")
        result = self.witness("scroll", "down", WITNESS_LEAD="", WITNESS_LABEL="../x", WITNESS_APP=APP)
        self.assertEqual(self.tape_lines(result), ["[tape] off: WITNESS_LABEL must be a plain name (letters, digits, . _ -), "
                                                   "not '../x' (actions are not recorded)"])

    def test_the_real_launcher_missing(self):
        result = self.witness("snapshot", AGENT_DEVICE_REAL=str(self.tmp / "nothing-here"))
        self.assertEqual(result.returncode, 127)
        result = self.witness("press", "@e1", AGENT_DEVICE_REAL=str(self.tmp / "nothing-here"), WITNESS_APP=APP)
        self.assertEqual(result.returncode, 127)


class Classify(unittest.TestCase):
    def test_split(self):
        witness = load_witness_module()
        actions = [["press", "@e1"], ["click", "id=x"], ["longpress", "10", "20"], ["fill", "@e2", "a"], ["type", "abc"],
                   ["scroll", "down", "--settle"], ["swipe", "1", "2", "3", "4"], ["back"], ["gesture", "pan", "1", "2", "3", "4"],
                   ["--session", "s1", "press", "@e1"], ["find", "text", "Save"], ["keyboard", "dismiss"], ["alert", "accept"],
                   ["home"], ["batch", "--steps", "[]"]]
        reads = [["snapshot", "-i"], ["screenshot", "a.png"], ["get", "text", "@e1"], ["find", "text", "Save", "exists"],
                 ["wait", "500"], ["apps"], ["help"], ["devices"], ["open", APP], ["close"], ["keyboard", "status"],
                 ["alert", "get"], ["--session", "press", "snapshot"], ["appstate"], ["logs", "path"]]
        for args in actions:
            self.assertTrue(witness.is_action(*witness.parse(args)), args)
        for args in reads:
            self.assertFalse(witness.is_action(*witness.parse(args)), args)

    def test_summary_or_fallback(self):
        witness = load_witness_module()
        run = Path(tempfile.mkdtemp(prefix="witness-test-"))
        self.addCleanup(shutil.rmtree, run, ignore_errors=True)
        tape = "".join(f"line {n}\n" for n in range(19))
        (run / "tape.txt").write_text(tape)
        one = witness.Witness([], {})
        recorded = f"recorded: {run}/tape.txt (19 lines)"
        self.assertEqual(one.summarize("", run), [recorded])
        self.assertEqual(one.summarize(tape + "[600 chars, ~171 tokens]\n", run), [recorded])
        self.assertEqual(one.summarize("the sheet flickered once\n[tape] toast \"Saved\" came and went\n", run),
                         ["the sheet flickered once", 'toast "Saved" came and went', recorded])
        self.assertEqual(one.summarize("".join(f"s{n}\n" for n in range(7)), run), [recorded])


@unittest.skipUnless(STAGED.exists(), "the recorder's attach files are not staged (android/.local/attach)")
class Recorded(Phone):
    def test_actions_are_recorded_and_attach_follows_the_process(self):
        self.witness("open", APP)
        first = self.witness("press", "@e1")
        self.assertPassedThrough(first, "press", "@e1")
        tape = self.tape_lines(first)
        self.assertEqual(tape[0], f"[tape] attached the recorder to {APP} (pid 4000)")
        self.assertRegex(tape[-1], r"^\[tape\] recorded: .*/field/lab/runs/\d{8}-\d{6}-press/tape\.txt \(\d+ lines\)$")
        run = Path(tape[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])
        for name in ("before.png", "final.png", "ledger.jsonl", "tape.txt", "action.txt", "outcome.txt"):
            self.assertTrue((run / name).exists(), name)
        self.assertEqual((run / "outcome.txt").read_text(), "fake press: ok\n")
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:1] == ["press"]), 1, "the action ran once")
        self.assertTrue(any("lab.motion.ACTION" in " ".join(call) for call in self.calls("adb.log")), "the marker was sent")

        second = self.witness("scroll", "down")
        self.assertEqual([line for line in self.tape_lines(second) if "attached" in line], [], "same process: no second attach")
        # (the fake app never changes: tape.py's QA summary says so, then the tape's path)
        self.assertTrue(self.tape_lines(second)[0].startswith("[tape] the action had no visible effect: nothing in the app changed"), second.stderr)
        self.assertEqual(len(self.tape_lines(second)), 2)

        self.witness("open", APP)  # a new process
        third = self.witness("back")
        self.assertEqual(self.tape_lines(third)[0], f"[tape] attached the recorder to {APP} (pid 4001)")
        attaches = [call for call in self.calls("adb.log") if call[1:3] == ["am", "attach-agent"]]
        self.assertEqual(len(attaches), 2)

        usage = self.usage()
        self.assertEqual([entry["verb"] for entry in usage], ["press", "scroll", "back"])
        for entry in usage:
            self.assertEqual(set(entry) >= {"time", "lead", "serial", "app", "verb", "seconds_added", "tape_chars", "lines_printed", "error"}, True)
            self.assertEqual((entry["lead"], entry["serial"], entry["app"], entry["error"]), ("lab", "emulator-5554", APP, None))
            self.assertGreater(entry["tape_chars"], 0)
            self.assertLess(entry["seconds_added"], 14)
        self.assertEqual([entry["lines_printed"] for entry in usage], [3, 2, 3])

    def test_an_x86_emulator_is_said_plainly(self):
        """Only ARM recorders ship: an x86 or x86_64 device gets one clear line, and nothing is copied into the app."""
        self.witness("open", APP)
        result = self.witness("press", "@e1", FAKE_ABI="x86_64,x86")
        self.assertPassedThrough(result, "press", "@e1", FAKE_ABI="x86_64,x86")
        self.assertEqual(self.tape_lines(result), [f"[tape] off: the recorder could not be attached to {APP} (pid 4000): no recorder "
                                                   "for this CPU (x86_64,x86): only ARM recorders ship; use an ARM64 emulator image "
                                                   "(e.g. on Apple Silicon) or an ARM phone; actions are not recorded until the app restarts"])
        self.assertEqual([call for call in self.calls("adb.log") if "code_cache" in " ".join(call) or "attach-agent" in call], [])

    def test_a_failed_command_is_not_recorded(self):
        self.witness("open", APP)
        result = self.witness("press", "@e9", FAKE_EXIT_PRESS="3")
        self.assertPassedThrough(result, "press", "@e9", FAKE_EXIT_PRESS="3")
        self.assertEqual([line for line in self.tape_lines(result) if "recorded" in line or "error" in line], [])
        self.assertEqual(self.usage()[-1]["error"], "the command exited with 3")

    def test_screenshot_warning(self):
        self.witness("open", APP)
        self.witness("press", "@e1")
        still = self.witness("screenshot", str(self.tmp / "a.png"))
        self.assertPassedThrough(still, "screenshot", str(self.tmp / "a.png"))
        self.assertEqual(self.tape_lines(still), [])
        drawing = self.witness("screenshot", str(self.tmp / "a.png"), FAKE_DRAW=APP)
        self.assertEqual(self.tape_lines(drawing), ["[tape] warning: the app was still drawing when this screenshot was taken (it may show a moment mid-change)"])
        self.assertEqual(drawing.returncode, 0)

    def test_session_step_unchanged_and_not_witnessed_twice(self):
        self.witness("open", APP)
        env = dict(self.env, AGENT_DEVICE=self.env["AGENT_DEVICE_REAL"])
        attach = subprocess.run([sys.executable, "-I", str(LAB / "session.py"), "android", "attach", APP], capture_output=True, text=True, env=env)
        self.assertIn(f"recorder attached to {APP} (pid 4000)", attach.stdout)
        for launcher in (self.env["AGENT_DEVICE_REAL"], str(WITNESS)):
            out = self.tmp / f"step-{Path(launcher).name}"
            step = subprocess.run([sys.executable, "-I", str(LAB / "session.py"), "android", "step", APP, str(out), "press", "@e1"],
                                  capture_output=True, text=True, env=dict(env, AGENT_DEVICE=launcher), timeout=60)
            self.assertEqual(step.returncode, 0, step.stderr)
            self.assertTrue(step.stdout.startswith((out / "tape.txt").read_text()))
            self.assertNotIn("[tape]", step.stdout + step.stderr)
        self.assertFalse((self.field / "lab/runs").exists(), "session.py's own step through the witness is not recorded twice")


class Isolation(Phone):
    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached

    def test_failure_before_the_action(self):
        result = self.witness("press", "@e2", FAKE_ADB_FAIL="date", FAKE_EXIT_PRESS="6")
        self.assertPassedThrough(result, "press", "@e2", FAKE_EXIT_PRESS="6")
        self.assertEqual(len(self.tape_lines(result)), 1)
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] error: "), result.stderr)
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:2] == ["press", "@e2"]), 1)

    def test_failure_after_the_action(self):
        # (only the calls after the action, the watch on the ledger and its fetch, use exec-out)
        result = self.witness("press", "@e3", FAKE_ADB_FAIL="exec-out")
        self.assertPassedThrough(result, "press", "@e3")
        self.assertEqual(len(self.tape_lines(result)), 1)
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] error: "), result.stderr)
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:2] == ["press", "@e3"]), 1, "the action ran once")
        self.assertIsNotNone(self.usage()[-1]["error"])

    def test_a_locked_phone_leaves_no_run(self):
        runs = sorted((self.field / "lab/runs").iterdir())
        result = self.witness("press", "@e5", FAKE_FOCUS="NotificationShade")
        self.assertPassedThrough(result, "press", "@e5")
        self.assertEqual(len(self.tape_lines(result)), 1)
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] not recorded: the phone is locked"), result.stderr)
        self.assertEqual(sorted((self.field / "lab/runs").iterdir()), runs, "no empty run dir is left behind")
        self.assertNotIn("run", self.usage()[-1])

    def test_a_lost_phone(self):
        result = self.witness("press", "@e4", FAKE_ADB_FAIL="shell", FAKE_EXIT_PRESS="1")
        self.assertPassedThrough(result, "press", "@e4", FAKE_EXIT_PRESS="1")
        self.assertEqual(self.tape_lines(result), ["[tape] not recorded: adb: error: device offline"])


class Fast(Phone):
    """What keeps a recorded action cheap: the settled picture serving as the next "before", the recorder's heartbeat
    not counted as motion, the "before" picture taken while the phone is checked, the timing."""

    PERF = '{"perf":{"t":411131.4,"elements":15,"frames":0,"rested":60}}'
    RATE = '{"ev":{"fps":120,"kind":"rate","t":411131.5}}'

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.first = self.witness("press", "@e1")  # attached; its settled picture is kept

    def shots(self):
        """The step's pictures: through adb's screencap (the witness's default) or the launcher."""
        return (sum(1 for call in self.calls("device.log") if call[:1] == ["screenshot"])
                + sum(1 for call in self.calls("adb.log") if call[:2] == ["shell", "screencap"]))

    def ledger(self, *lines):
        with open(self.phone / APP / "files/ledger.jsonl", "a") as ledger:
            ledger.write("".join(line + "\n" for line in lines))

    def run_of(self, result):
        return Path(self.tape_lines(result)[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])

    def test_the_settled_picture_serves_as_the_next_before(self):
        kept = json.loads((self.field / "lab/.witness-state.json").read_text())["attached"][f"emulator-5554 {APP}"]["last"]
        self.assertEqual(kept["png"], str(self.run_of(self.first) / "final.png"))
        shots = self.shots()
        second = self.witness("scroll", "down")
        self.assertPassedThrough(second, "scroll", "down")
        self.assertEqual(self.shots() - shots, 2, "only the settled picture and its check")
        run = self.run_of(second)
        self.assertEqual((run / "before.png").read_bytes(), (self.run_of(self.first) / "final.png").read_bytes())
        self.assertEqual(float((run / "before.t").read_text()), kept["t"])

    def test_the_heartbeat_and_an_animation_that_came_back_are_no_change(self):
        # the recorder's cost line and a refresh-rate note, then element 7 fading and back
        self.ledger(self.PERF, self.RATE, '{"f":901,"t":411131.6,"ch":{"7":{"a":0.5,"s":1.2}}}',
                    '{"f":902,"t":411131.7,"ch":{"7":{"a":1,"s":1}}}')
        shots = self.shots()
        self.witness("scroll", "down")
        self.assertEqual(self.shots() - shots, 2)

    def test_motion_since_takes_a_new_before_picture(self):
        for line in ('{"f":901,"t":411131.6,"ch":{"7":{"x":30}}}', '{"ev":{"phase":"down","at":[1,2],"kind":"touch","t":411131.6}}'):
            with self.subTest(line=line):
                self.ledger(self.PERF, line)
                shots = self.shots()
                self.witness("scroll", "down")
                self.assertEqual(self.shots() - shots, 3)
                self.witness("scroll", "down")  # (kept again)

    def test_more_motion_than_one_android_argument_holds(self):
        """2026-12-20, a phone: 141 KB of motion between two steps, and the check failed with "printf: Argument list too
        long" (Android limits one argument to 128 KiB; the fake adb too). The check's lines never go through an argument."""
        pad = "x" * 120
        motion = [f'{{"f":{1000 + i},"t":{411131.6 + i * 0.0005:.4f},"ch":{{"7":{{"x":{i % 50},"pad":"{pad}"}}}}}}' for i in range(2500)]
        self.ledger(*motion)
        self.assertGreater(sum(len(line) + 1 for line in motion), 262144)
        shots = self.shots()
        second = self.witness("scroll", "down")
        self.assertPassedThrough(second, "scroll", "down")
        self.assertTrue(self.tape_lines(second)[-1].startswith("[tape] recorded: "), second.stderr)
        self.assertNotIn("Argument list too long", second.stderr)
        self.assertEqual(self.shots() - shots, 3, "the motion was seen: a new before picture")
        self.assertIn("last", json.loads((self.field / "lab/.witness-state.json").read_text())["attached"][f"emulator-5554 {APP}"])

        # the app stopped after more motion: "not running", not adb's complaint
        self.ledger(*motion)
        (self.phone / APP / "pid").unlink()
        third = self.witness("scroll", "down")
        self.assertPassedThrough(third, "scroll", "down")
        self.assertEqual(self.tape_lines(third), [f"[tape] not recorded: {APP} is not running (open it first)"])

    def test_the_check_reads_the_motion_whole(self):
        """session.android_probe: the lines after the size it is given, heartbeat aside, as far as PROBE_TAIL."""
        ledger = self.phone / APP / "files/ledger.jsonl"
        since = ledger.stat().st_size
        motion = [f'{{"f":{1000 + i},"t":{411131.6 + i * 0.0005:.4f},"ch":{{"7":{{"x":{i},"pad":"{"y" * 150}"}}}}}}' for i in range(2000)]
        self.ledger(self.PERF, *motion)
        sys.path.insert(0, str(LAB))
        self.addCleanup(sys.path.remove, str(LAB))
        import session
        environ = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(environ)))
        os.environ.update(self.env)
        session.configure(self.env)
        probe = session.android_probe(APP, since=since)
        self.assertEqual((probe["error"], probe["moved"], probe["pid"]), ("", True, (self.phone / APP / "pid").read_text()))
        expected = "".join(line + "\n" for line in motion)[:session.PROBE_TAIL]
        self.assertEqual(probe["tail"], expected)
        self.assertEqual(probe["size"], ledger.stat().st_size)
        self.ledger(self.PERF)
        still = session.android_probe(APP, since=ledger.stat().st_size - len(self.PERF) - 1)
        self.assertEqual((still["moved"], still["tail"], still["error"]), (False, "", ""))

    def test_an_old_picture_is_not_used(self):
        state = json.loads((self.field / "lab/.witness-state.json").read_text())
        state["attached"][f"emulator-5554 {APP}"]["last"]["at"] -= 120
        (self.field / "lab/.witness-state.json").write_text(json.dumps(state))
        shots = self.shots()
        self.witness("scroll", "down")
        self.assertEqual(self.shots() - shots, 3)

    def test_the_heartbeat_is_not_drawing(self):
        result = self.witness("screenshot", str(self.tmp / "a.png"), FAKE_DRAW=APP, FAKE_DRAW_LINE=self.PERF)
        self.assertEqual(self.tape_lines(result), [])

    def test_a_locked_phone_drops_the_early_picture(self):
        state = json.loads((self.field / "lab/.witness-state.json").read_text())
        del state["attached"][f"emulator-5554 {APP}"]["last"]
        (self.field / "lab/.witness-state.json").write_text(json.dumps(state))
        runs = sorted((self.field / "lab/runs").iterdir())
        shots = self.shots()
        result = self.witness("press", "@e5", FAKE_FOCUS="NotificationShade")
        self.assertEqual(self.shots() - shots, 1, "the before picture was taken while the phone was checked")
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] not recorded: the phone is locked"), result.stderr)
        self.assertEqual(sorted((self.field / "lab/runs").iterdir()), runs)

    def test_timing(self):
        result = self.witness("scroll", "down", WITNESS_TIMING="1")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] timing \(ms\): startup=\d+ .*quiet=\d+ .*final_shot=\d+ .*tape=\d+")
        phases = self.usage()[-1]["phases_ms"]
        self.assertTrue({"ready", "marker", "quiet", "final_shot", "check_shot", "fetch", "tape"} <= set(phases), phases)
        self.assertNotIn("phases", " ".join(self.tape_lines(self.witness("scroll", "down"))))


class EndOfStep(Phone):
    """After each recorded action: is the app still in front and alive? Said first, kept in usage.jsonl."""

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached
        self.wall = phone_wall(self.phone / APP / "files/ledger.jsonl")  # (the fake phone's time at the next marker)

    def test_in_front_says_nothing(self):
        result = self.witness("scroll", "down")
        self.assertNotIn("no longer in front", result.stderr)
        self.assertNotIn("end", self.usage()[-1])
        self.assertIn("end_check", self.usage()[-1]["phases_ms"])

    def test_a_crash(self):
        logcat = "|".join([f"{self.wall - 60:.3f}  4000  4000 E AndroidRuntime: FATAL EXCEPTION: main",
                           f"{self.wall + 0.8:.3f}  4000  4000 E AndroidRuntime: FATAL EXCEPTION: main",
                           f"{self.wall + 0.8:.3f}  4000  4000 E AndroidRuntime: Process: {APP}, PID: 4000",
                           f"{self.wall + 0.8:.3f}  4000  4000 E AndroidRuntime: java.lang.IllegalStateException: boom",
                           f"{self.wall + 0.8:.3f}  4000  4000 E AndroidRuntime: \tat com.example.app.Main.onClick(Main.kt:12)"])
        result = self.witness("press", "@e2", FAKE_CRASH=APP, FAKE_LEAVE="com.sec.android.app.launcher/com.sec.android.app.launcher.Launcher",
                              FAKE_LOGCAT=logcat)
        self.assertPassedThrough(result, "press", "@e2")
        first = self.tape_lines(result)[0]
        self.assertEqual(first, "[tape] the app was no longer in front at the end of the step (crashed: its process is gone; in front: "
                                "com.sec.android.app.launcher/com.sec.android.app.launcher.Launcher; logcat: AndroidRuntime: FATAL EXCEPTION: main"
                                f" | AndroidRuntime: Process: {APP}, PID: 4000 | AndroidRuntime: java.lang.IllegalStateException: boom)")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: ")
        self.assertEqual(self.usage()[-1]["end"], "crashed")

    def test_left_and_not_responding(self):
        result = self.witness("press", "@e2", FAKE_LEAVE="com.android.settings/com.android.settings.Settings")
        self.assertEqual(self.tape_lines(result)[0], "[tape] the app was no longer in front at the end of the step (left: in front: "
                                                     "com.android.settings/com.android.settings.Settings)")
        self.assertEqual([call for call in self.calls("adb.log") if call[:1] == ["logcat"]], [], "no logcat when the app is alive")
        (self.phone / "focus").unlink()
        logcat = f"{self.wall + 3:.3f}  1000  1200 E ActivityManager: ANR in {APP} ({APP}/.Main)|{self.wall + 3:.3f}  1000  1200 E ActivityManager: PID: 4000"
        result = self.witness("press", "@e3", FAKE_LEAVE=f"Application Not Responding: {APP}", FAKE_LOGCAT=logcat)
        self.assertEqual(self.tape_lines(result)[0], "[tape] the app was no longer in front at the end of the step (not responding: in front: "
                                                     f"Application Not Responding: {APP}; logcat: ActivityManager: ANR in {APP} ({APP}/.Main) | "
                                                     "ActivityManager: PID: 4000)")


class OwnWindow(Phone):
    """From a field run: an app's emoji bar is a PopupWindow ("Pop-Up Window", no package in its
    title): the app is still in front. The window's owner is read from its entry in `dumpsys window windows`."""

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached

    def test_a_popup_of_the_app_is_not_left(self):
        result = self.witness("press", "@e2", FAKE_LEAVE="Pop-Up Window", FAKE_FOCUS_PACKAGE=APP)
        self.assertNotIn("no longer in front", result.stderr)
        self.assertNotIn("end", self.usage()[-1])

    def test_a_window_of_another_package_without_its_name_is_left(self):
        result = self.witness("press", "@e2", FAKE_LEAVE="Pop-Up Window", FAKE_FOCUS_PACKAGE="com.android.systemui")
        self.assertEqual(self.tape_lines(result)[0], "[tape] the app was no longer in front at the end of the step (left: in front: Pop-Up Window)")

    def test_without_the_windows_entry_it_is_left_as_before(self):
        result = self.witness("press", "@e2", FAKE_LEAVE="Pop-Up Window")
        self.assertEqual(self.tape_lines(result)[0], "[tape] the app was no longer in front at the end of the step (left: in front: Pop-Up Window)")


class KeepAwake(Phone):
    """A phone on battery: a screen that dozes is woken before the step (never unlocked), a dimmed one gets a key the
    apps ignore, and a long wait sends one before the timeout runs out. No setting is changed."""

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached

    def keys(self):
        return [call[3] for call in self.calls("adb.log") if call[1:3] == ["input", "keyevent"]]

    def test_a_dozing_screen_is_woken(self):
        result = self.witness("scroll", "down", FAKE_POWER="dozing")
        self.assertPassedThrough(result, "scroll", "down")
        lines = self.tape_lines(result)
        self.assertRegex(lines[-2], r"^\[tape\] recorded: ")
        self.assertTrue(lines[-1].startswith("[tape] the screen was off: woke it before the step"), lines)
        self.assertEqual(self.keys(), ["KEYCODE_WAKEUP"])

    def test_woken_to_a_lock_screen_stops(self):
        result = self.witness("scroll", "down", FAKE_POWER="dozing", FAKE_FOCUS="StatusBar")
        self.assertPassedThrough(result, "scroll", "down")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] not recorded: the phone is locked"), result.stderr)
        self.assertEqual(self.keys(), ["KEYCODE_WAKEUP"], "woken, never unlocked")

    def test_a_dimmed_screen_gets_a_key_the_app_ignores(self):
        result = self.witness("scroll", "down", FAKE_POWER="dim")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: ")
        self.assertEqual(self.keys(), ["0"])

    def test_a_long_wait_keeps_the_screen_on(self):
        result = self.witness("scroll", "down", FAKE_POWER="battery", LAB_AWAKE_TIMEOUT="5.3")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] kept the screen on: "), result.stderr)
        self.assertIn("0", self.keys())

    def test_nothing_is_sent_to_a_phone_that_stays_on(self):
        self.witness("scroll", "down", LAB_AWAKE_TIMEOUT="")
        self.witness("scroll", "down", FAKE_POWER="battery")
        self.assertEqual(self.keys(), [])

    def test_the_timeout_from_the_power_manager(self):
        import session
        self.assertEqual(session.power_timeout("mWakefulness=Awake mStayOn=false mScreenOffTimeoutSetting=30000"), 30.0)
        self.assertIsNone(session.power_timeout("mWakefulness=Awake mStayOn=true mScreenOffTimeoutSetting=1800000"))
        self.assertIsNone(session.power_timeout("Display Power: state=ON"))


class Usage(Phone):
    def test_a_tag_marks_development_lines(self):
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1", WITNESS_TAG="dev")
        self.witness("press", "@e1")
        self.assertEqual([entry.get("tag") for entry in self.usage()], ["dev", None])
        self.assertEqual([Path(entry["run"]).parent.name for entry in self.usage()], [".dev", "runs"], "a tagged run is kept apart")

    def test_a_failed_screencap_takes_the_picture_through_the_launcher(self):
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        result = self.witness("press", "@e1", FAKE_SCREENCAP_FAIL="1")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: ")
        self.assertGreaterEqual(sum(1 for call in self.calls("device.log") if call[:1] == ["screenshot"]), 2)
        pictures = self.field / "lab/runs"
        self.assertTrue(all((run / "final.png").exists() and (run / "before.png").exists() for run in pictures.iterdir()))

    def test_the_screencap_picture_is_the_launchers(self):
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        import numpy as np
        from PIL import Image
        self.witness("open", APP)
        result = self.witness("press", "@e1", WITNESS_SCREENCAP="1")
        run = Path(self.tape_lines(result)[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])
        with Image.open(run / "final.png") as taken, Image.open(LAB / "tests/fixtures/screen.png") as fixture:
            self.assertTrue((np.asarray(taken) == np.asarray(fixture.convert("RGBA"))).all())
            self.assertEqual(taken.info.get("srgb"), 0)


class Simulator(Phone):
    """iOS simulator: `open <bundle>` launches the app with the recorder (session.py's ios launch), and actions are
    recorded through session.py's ios step; fake xcrun and ps stand in for the simulator."""

    UDID = "FAKE-UDID"

    def setUp(self):
        super().setUp()
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        for name in ("xcrun", "ps"):
            (bin_dir / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{LAB / "tests/fake_sim.py"}" {name} "$@"\n')
            (bin_dir / name).chmod(0o755)
        gate = self.tmp / "busy-gate"
        gate.write_text('#!/bin/sh\nexit "${FAKE_GATE:-0}"\n')
        gate.chmod(0o755)
        del self.env["ANDROID_SERIAL"]
        self.env.update(UDID=self.UDID, FAKE_UDID=self.UDID, FAKE_IOS="1", LAB_IOS_LEDGERS=str(self.tmp / "ledgers"),
                        WITNESS_GATE=str(gate), PATH=f"{bin_dir}:{self.env.get('PATH', '/usr/bin:/bin')}")

    def sim_calls(self, *words):
        return [call for call in self.calls("sim.log") if all(word in call for word in words)]

    def test_open_launches_with_the_recorder_and_actions_are_recorded(self):
        opened = self.witness("open", APP)
        self.assertPassedThrough(opened, "open", APP)
        self.assertEqual(self.tape_lines(opened), [f"[tape] launched {APP} with the recorder (pid 4000)"])
        self.assertTrue((self.tmp / f"ledgers/{APP}.ledger.jsonl").exists())
        result = self.witness("press", "@e1", WITNESS_SCREENCAP="0")
        self.assertPassedThrough(result, "press", "@e1")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: .*/field/lab/runs/\d{8}-\d{6}-press/tape\.txt \(\d+ lines\)$")
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:1] == ["press"]), 1, "the action ran once")
        self.assertTrue(self.sim_calls("notifyutil"), "the marker was posted")
        self.assertIn(["screenshot", str(Path(self.tape_lines(result)[-1].split("recorded: ")[1]).parent / "final.png"), "--pixel-density", "3"],
                      self.calls("device.log"))
        entry = self.usage()[-1]
        self.assertEqual((entry["platform"], entry["serial"], entry["app"], entry["error"]), ("ios", self.UDID, APP, None))
        again = self.witness("open", APP)  # running with the recorder: only brought to the front
        self.assertEqual(self.tape_lines(again), [])
        self.assertEqual(len(self.sim_calls("launch")), 1)

    def test_an_app_started_without_the_recorder(self):
        subprocess.run([self.env["AGENT_DEVICE_REAL"], "open", APP], env=self.env, capture_output=True)
        result = self.witness("scroll", "down", WITNESS_APP=APP)
        self.assertPassedThrough(result, "scroll", "down")
        self.assertEqual(self.tape_lines(result), [f"[tape] not recorded: {APP} runs without the recorder (it was started some other way): "
                                                   f"`open {APP}` through this launcher relaunches it with the recorder (the app restarts)"])
        self.assertEqual(self.sim_calls("launch"), [], "never relaunched in the middle of the work")
        self.assertFalse((self.field / "lab/runs").exists())
        opened = self.witness("open", APP)
        self.assertEqual(self.tape_lines(opened), [f"[tape] launched {APP} with the recorder (pid 4001)"])

    def test_open_relaunch_is_followed_by_the_recorder(self):
        self.witness("open", APP)
        result = self.witness("open", APP, "--relaunch")
        self.assertPassedThrough(result, "open", APP, "--relaunch")
        self.assertEqual(self.tape_lines(result), [f"[tape] relaunched {APP} with the recorder (pid 4002) after open started it without: "
                                                   "the app restarted, take a new snapshot"])

    def test_a_crash_and_leaving(self):
        self.witness("open", APP)
        result = self.witness("press", "@e1", FAKE_INACTIVE=APP)
        self.assertEqual(self.tape_lines(result)[0], "[tape] the app was no longer in front at the end of the step (left: the app went inactive: "
                                                     "another app, the home screen or a system sheet is in front)")
        result = self.witness("press", "@e1", FAKE_CRASH=APP)
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] the app was no longer in front at the end of the step (crashed: its process is gone"))
        self.assertEqual([entry.get("end") for entry in self.usage()], ["left", "crashed"])

    def test_not_running_and_not_a_simulator(self):
        result = self.witness("press", "@e1", WITNESS_APP=APP)
        self.assertEqual(self.tape_lines(result), [f"[tape] not recorded: {APP} is not running on the simulator (open it first)"])
        result = self.witness("press", "@e1", WITNESS_APP=APP, UDID="00008110-0123456789ABCDEF")
        self.assertPassedThrough(result, "press", "@e1")
        self.assertEqual(self.tape_lines(result), ["[tape] off: 00008110-0123456789ABCDEF is not a simulator on this Mac "
                                                   "(the witness records iOS simulator apps; actions are not recorded)"])

    def test_the_gate_is_a_command_prefix_and_optional(self):
        said = self.tmp / "gate.log"
        gate = self.tmp / "logging-gate"
        gate.write_text(f'#!/bin/sh\necho "$@" >> "{said}"\nexit 0\n')
        gate.chmod(0o755)
        self.witness("open", APP)
        result = self.witness("press", "@e1", WITNESS_GATE=f"{gate} --who qa/test")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] recorded: "), result.stderr)
        self.assertEqual(said.read_text(), "--who qa/test --check\n")
        said.unlink()
        result = self.witness("press", "@e1", WITNESS_GATE="")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] recorded: "), result.stderr)
        self.assertFalse(said.exists(), "unset: no check")

    def test_a_busy_mac_leaves_the_action_unrecorded(self):
        self.witness("open", APP)
        result = self.witness("press", "@e1", FAKE_GATE="75")
        self.assertPassedThrough(result, "press", "@e1")
        self.assertTrue(self.tape_lines(result)[0].startswith(f"[tape] not recorded: not now: the gate ({self.tmp / 'busy-gate'} --check) "
                                                              "says the Mac is busy"), result.stderr)
        self.assertFalse((self.field / "lab/runs").exists())

    def run_of(self, result):
        return Path(self.tape_lines(result)[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])

    def test_pictures_through_simctl_and_the_process_asked_about_alone(self):
        self.witness("open", APP)
        first = self.run_of(self.witness("press", "@e1"))
        self.assertEqual([call for call in self.calls("device.log") if call[:1] == ["screenshot"]], [], "simctl took the pictures")
        self.assertIn(["xcrun", "simctl", "io", self.UDID, "screenshot", "--type=png", str(first / "before.png.part")], self.calls("sim.log"))
        self.assertTrue((first / "final.png").is_file() and not (first / "final.png.part").exists())
        calls = len(self.calls("sim.log"))
        result = self.witness("scroll", "down")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: ")
        asked = [call for call in self.calls("sim.log")[calls:] if call[0] == "ps"]
        self.assertTrue(asked and all("-p" in call and "-A" not in call for call in asked), asked)
        # a picture simctl cannot take is taken through the launcher
        result = self.witness("press", "@e2", FAKE_SIMSHOT="fail")
        self.assertIn(["screenshot", str(self.run_of(result) / "final.png"), "--pixel-density", "3"], self.calls("device.log"))
        # the process gone: every process is asked about, and the step says it crashed
        result = self.witness("press", "@e1", FAKE_CRASH=APP)
        self.assertTrue(self.tape_lines(result)[0].startswith("[tape] the app was no longer in front at the end of the step (crashed"))

    def test_the_settled_picture_serves_as_the_next_before(self):
        self.witness("open", APP)
        first = self.run_of(self.witness("press", "@e1"))
        state = json.loads((self.field / "lab/.witness-state.json").read_text())
        self.assertEqual(state["attached"][f"{self.UDID} {APP}"]["last"]["png"], str(first / "final.png"))
        second = self.run_of(self.witness("scroll", "down"))
        self.assertEqual((second / "before.png").read_bytes(), (first / "final.png").read_bytes())
        self.assertFalse([call for call in self.calls("sim.log") if call[-1:] == [str(second / "before.png.part")]], "no before picture taken")
        self.assertIn("before_reused", self.usage()[-1]["phases_ms"])
        self.assertEqual(float((second / "before.t").read_text()), state["attached"][f"{self.UDID} {APP}"]["last"]["t"])
        # anything written to the ledger since (a frame): a new picture
        with open(self.tmp / f"ledgers/{APP}.ledger.jsonl", "a") as ledger:
            ledger.write('{"f":950,"t":411150.0,"ch":{"7":{"x":31}}}\n')
        third = self.run_of(self.witness("scroll", "down"))
        self.assertIn(["xcrun", "simctl", "io", self.UDID, "screenshot", "--type=png", str(third / "before.png.part")], self.calls("sim.log"))

    def test_a_password_is_hidden(self):
        self.witness("open", APP)
        secret = "hunter2-secret"
        for verb, args in (("fill", ("@e5", secret)), ("type", (secret,))):
            with self.subTest(verb=verb):
                result = self.witness(verb, *args, FAKE_SECURE=APP)
                self.assertPassedThrough(result, verb, *args)
                run = self.run_of(result)
                for name in ("action.txt", "outcome.txt", "tape.txt", "ledger.jsonl"):
                    self.assertNotIn(secret, (run / name).read_text(), name)
                self.assertIn("[hidden]", (run / "action.txt").read_text())
        self.assertNotIn(secret, (self.phone / "sim.log").read_text(), "the marker carries no text")
        self.assertNotIn(secret, (self.field / "lab/usage.jsonl").read_text())

    def test_typed_text_stays_when_no_secure_field_holds_a_text(self):
        self.witness("open", APP)
        result = self.witness("fill", "@e6", "plain words")
        self.assertTrue((self.run_of(result) / "action.txt").read_text().startswith("fill @e6 plain words\n"))
        result = self.witness("type", "more words")
        self.assertTrue((self.run_of(result) / "action.txt").read_text().startswith("type more words\n"))
        self.assertIn("fake type: ok typed more words", (self.run_of(result) / "outcome.txt").read_text())

    def test_what_a_private_command_shows_is_not_in_the_next_steps_ledger(self):
        canary = "PRIVATE-CANARY-ios"
        self.witness("open", APP)
        self.witness("press", "@e1", WITNESS_SCREENCAP="0")
        self.witness("press", "@e9", WITNESS="0", FAKE_SHOW=f"{APP}:{canary}")
        self.witness("back", WITNESS="0", FAKE_SHOW=APP)
        result = self.witness("press", "@e3", WITNESS_SCREENCAP="0")
        run = Path(self.tape_lines(result)[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])
        self.assertIn(canary, (self.tmp / f"ledgers/{APP}.ledger.jsonl").read_text(), "(the recorder did record it)")
        self.assertNotIn('"f":950', (run / "ledger.jsonl").read_text(), "kept from the step's marker on")
        self.assertEqual([str(path) for path in self.field.rglob("*") if path.is_file() and canary.encode() in path.read_bytes()], [])

    def test_the_platform(self):
        witness = load_witness_module()
        for argv, env, expected in (([], {}, "android"), ([], {"UDID": "x"}, "ios"), ([], {"UDID": "x", "ANDROID_SERIAL": "y"}, "android"),
                                    (["--platform", "ios", "press", "@e1"], {"ANDROID_SERIAL": "y"}, "ios"),
                                    (["--platform=android", "press"], {"UDID": "x"}, "android"),
                                    (["--udid", "x", "press"], {"ANDROID_SERIAL": "y"}, "ios"), (["--serial", "y", "back"], {"UDID": "x"}, "android"),
                                    (["press", "@e1", "--platform", "ios"], {}, "ios"), (["fill", "@e1", "--", "--udid"], {}, "android"),
                                    ([], {"WITNESS_PLATFORM": "ios", "ANDROID_SERIAL": "y"}, "ios")):
            self.assertEqual(witness.platform_of(argv, env), expected, (argv, env))
        self.assertEqual(witness.Witness(["--udid", "U1", "press"], {}).udid, "U1")

    def test_a_dead_recorder_one_line_then_passthrough_then_relaunch(self):
        self.witness("open", APP)
        with open(self.tmp / f"ledgers/{APP}.ledger.jsonl", "a") as ledger:
            ledger.write('{"ev":{"kind":"active","t":411111.0}}\n')  # (in front: the fixture's last word is "inactive")
        for _ in range(2):
            self.assertEqual(self.tape_lines(self.witness("press", "@e1", FAKE_NO_MARKER="1", WITNESS_SCREENCAP="0")),
                             ["[tape] not recorded: the recorder did not receive the marker (it may have stopped)"])
        third = self.witness("press", "@e1", FAKE_NO_MARKER="1")
        self.assertPassedThrough(third, "press", "@e1")
        self.assertEqual(len(self.tape_lines(third)), 1)
        self.assertTrue(self.tape_lines(third)[0].startswith(DEAD), third.stderr)
        self.assertIn(f"`open {APP} --relaunch` through this launcher records again", third.stderr)
        self.assertEqual(len(self.sim_calls("launch")), 1, "never relaunched in the middle of the work")
        fourth = self.witness("press", "@e1", FAKE_NO_MARKER="1")
        self.assertPassedThrough(fourth, "press", "@e1")
        self.assertEqual(self.tape_lines(fourth), [])
        self.assertEqual(self.usage()[-1]["recorder"], "not running")
        self.witness("open", APP, "--relaunch")
        result = self.witness("press", "@e1", WITNESS_SCREENCAP="0")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] recorded: "), result.stderr)


class ReviewFixes(Phone):
    """The fixes of the review of 2026-12-13: timeouts (a phone that does not answer), the step's own marker, the
    recorder's errors, the ledger kept from before the marker and the "before" picture, no stale picture reused,
    typed passwords hidden, a phone woken to no focused window."""

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.first = self.witness("press", "@e1")  # attached; its settled picture is kept

    def ledger_path(self):
        return self.phone / APP / "files/ledger.jsonl"

    def run_of(self, result):
        return Path(self.tape_lines(result)[-1].split("recorded: ")[1].rsplit("/tape.txt", 1)[0])

    def shots(self):
        return (sum(1 for call in self.calls("device.log") if call[:1] == ["screenshot"])
                + sum(1 for call in self.calls("adb.log") if call[:2] == ["shell", "screencap"]))

    def forget_last(self):
        state = json.loads((self.field / "lab/.witness-state.json").read_text())
        state["attached"][f"emulator-5554 {APP}"].pop("last", None)
        (self.field / "lab/.witness-state.json").write_text(json.dumps(state))

    def assertTimedOut(self, result, verb, *args, line="[tape] not recorded: adb did not answer within 1 s", seconds=6):
        self.assertPassedThrough(result, verb, *args)
        self.assertTrue(self.tape_lines(result)[0].startswith(line), result.stderr)
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:1] == [verb]), 1 + (verb == "press"), "the command ran once")
        self.assertLess(self.usage()[-1]["seconds_added"], seconds)

    def test_a_phone_that_does_not_answer_before_the_action(self):
        # the check (probe), the marker, the early picture: each slow call is given up after its timeout, and the command runs
        for slow, timeout, args in (("mCurrentFocus:4", "probe=1", ("scroll", "down")), ("lab.motion.ACTION:4", "marker=1", ("back",)),
                                    ("screencap:4", "screencap=1", ("swipe", "1", "2", "3", "4"))):
            with self.subTest(slow=slow):
                self.forget_last()
                runs = sorted((self.field / "lab/runs").iterdir())
                result = self.witness(*args, FAKE_ADB_SLEEP=slow, LAB_TIMEOUTS=timeout)
                self.assertTimedOut(result, args[0], *args[1:])
                if slow != "lab.motion.ACTION:4":
                    self.assertEqual(sorted((self.field / "lab/runs").iterdir()), runs, "no run is left behind")

    def test_a_phone_that_does_not_answer_after_the_action(self):
        result = self.witness("press", "@e7", FAKE_ADB_SLEEP="set -f:4", LAB_TIMEOUTS="fetch=1")
        self.assertTimedOut(result, "press", "@e7")

    def test_the_marker_must_reach_the_ledger(self):
        result = self.witness("press", "@e2", FAKE_NO_MARKER="1")
        self.assertPassedThrough(result, "press", "@e2")
        self.assertEqual(self.tape_lines(result), ["[tape] not recorded: the recorder did not receive the marker (it may have stopped)"])
        self.assertEqual(self.usage()[-1]["error"], "the recorder did not receive the marker (it may have stopped)")
        # an error the recorder wrote after the marker's place is named
        error = '{"ev":{"kind":"recorder_error","t":411200.0,"where":"marker","error":"IllegalStateException: gone"}}'
        result = self.witness("press", "@e2", FAKE_NO_MARKER="1", WITNESS_SCREENCAP="0", FAKE_DRAW=APP, FAKE_DRAW_LINE=error)
        self.assertEqual(self.tape_lines(result), ["[tape] not recorded: the recorder did not receive the marker (it may have stopped); "
                                                   "its last error: marker: IllegalStateException: gone"])
        # the marker of an earlier step is not this step's
        self.assertIn('"what":"press @e1"', self.ledger_path().read_text())

    def test_a_recorder_error_is_said(self):
        result = self.witness("press", "@e3", FAKE_RECORDER_ERROR="1")
        self.assertPassedThrough(result, "press", "@e3")
        lines = self.tape_lines(result)
        self.assertEqual(lines[0], "[tape] the recorder wrote an error during this step (sample: IllegalStateException: boom): the tape may be incomplete")
        self.assertRegex(lines[-1], r"^\[tape\] recorded: ")
        self.assertIn("recorder_error", (self.run_of(result) / "ledger.jsonl").read_text())
        self.assertIn("IllegalStateException", self.usage()[-1]["recorder_error"])

    def test_the_ledger_keeps_the_seconds_before_the_marker(self):
        self.forget_last()
        result = self.witness("press", "@e4", FAKE_SHOT_EARLIER="6.5")
        run = self.run_of(result)
        rows = [json.loads(line) for line in (run / "ledger.jsonl").read_text().splitlines()]  # (whole lines only)
        self.assertIn("hdr", rows[0])
        marker = next(row["ev"]["t"] for row in rows if row.get("ev", {}).get("kind") == "action" and row["ev"].get("what") == "press @e4")
        before = float((run / "before.t").read_text())
        self.assertAlmostEqual(marker - before, 6.5, delta=0.2, msg="before.t is the picture's own time, not the marker's")
        times = [row.get("t", next((value.get("t") for value in row.values() if isinstance(value, dict) and "t" in value), None)) for row in rows[1:]]
        earlier = [t for t in times if t is not None and t < marker - 0.1]
        self.assertTrue(earlier, "lines from before the marker are kept")
        self.assertLessEqual(min(earlier), before + 1.01, "kept from the picture's time on (the heartbeat writes once a second)")
        whole = [json.loads(line) for line in self.ledger_path().read_text().splitlines()]
        self.assertLess(len(rows), len(whole), "not the whole ledger")
        # a step whose "before" is the last settled picture keeps the ledger from that picture's size on
        second = self.witness("scroll", "down")
        data = (self.run_of(second) / "ledger.jsonl").read_text()
        self.assertIn('"what":"press @e4"', data)

    def test_a_phone_that_slept(self):
        # the phone's wall clock runs 600 s ahead of the recorder's (it stops in sleep): the marker's own time is used
        self.forget_last()
        result = self.witness("press", "@e8", FAKE_SLEPT="600", FAKE_SHOT_EARLIER="2")
        self.assertRegex(self.tape_lines(result)[-1], r"^\[tape\] recorded: ", result.stderr)
        run = self.run_of(result)
        rows = [json.loads(line) for line in (run / "ledger.jsonl").read_text().splitlines()]
        marker = next(row["ev"]["t"] for row in rows if row.get("ev", {}).get("what") == "press @e8")
        self.assertAlmostEqual(marker - float((run / "before.t").read_text()), 2, delta=0.2)
        self.assertTrue(any(row.get("t", marker) < marker - 1 for row in rows[1:] if "perf" not in row) or
                        any(row["perf"]["t"] < marker - 1 for row in rows[1:] if "perf" in row), "the seconds before the marker are kept")

    def test_no_reuse_with_a_surface_or_the_keyboard(self):
        shots = self.shots()
        self.witness("scroll", "down", FAKE_IME="shown")
        self.assertEqual(self.shots() - shots, 3, "the keyboard is up: a new before picture")
        # an element the recorder sees only as a surface (a video) on the screen: its settled picture is not kept
        with open(self.ledger_path(), "a") as ledger:
            ledger.write('{"f":960,"t":411135.0,"new":[{"id":99,"name":"android.view.TextureView","parent":5,"depth":5,"x":0,"y":400,"w":360,"h":200,'
                         '"a":1,"s":1,"r":0,"o":9,"v":1,"surf":"drawn"}]}\n')
        self.witness("scroll", "down")
        self.assertNotIn("last", json.loads((self.field / "lab/.witness-state.json").read_text())["attached"][f"emulator-5554 {APP}"])
        shots = self.shots()
        self.witness("scroll", "down")
        self.assertEqual(self.shots() - shots, 3)

    def test_stall_records_are_not_motion(self):
        with open(self.ledger_path(), "a") as ledger:
            ledger.write('{"stall":{"from":411131.1,"to":411131.2,"ms":100.0}}\n{"perf":{"t":411131.4,"elements":15,"frames":0,"rested":60}}\n')
        shots = self.shots()
        self.witness("scroll", "down")
        self.assertEqual(self.shots() - shots, 2, "only the settled picture and its check: the stall was no change")

    def test_a_password_is_hidden(self):
        secret = "hunter2-secret"
        for verb, args, ime in (("type", (secret,), "shown:0x81"), ("fill", ("@e5", secret), ""), ("fill", ("@e5", secret), "shown:0xe1")):
            with self.subTest(verb=verb, ime=ime):
                result = self.witness(verb, *args, FAKE_IME=ime)
                self.assertPassedThrough(result, verb, *args)
                run = self.run_of(result)
                for name in ("action.txt", "outcome.txt", "tape.txt", "ledger.jsonl"):
                    self.assertNotIn(secret, (run / name).read_text(), name)
                self.assertIn("[hidden]", (run / "action.txt").read_text())
        self.assertNotIn(secret, (self.phone / "adb.log").read_text(), "the marker carries no password")
        self.assertNotIn(secret, (self.field / "lab/usage.jsonl").read_text())
        # an ordinary field: what was typed stays in action.txt (fill's marker hides it all the same)
        result = self.witness("fill", "@e6", "plain words", FAKE_IME="shown:0x1")
        run = self.run_of(result)
        self.assertTrue((run / "action.txt").read_text().startswith("fill @e6 plain words\n"))
        self.assertIn('"what":"fill @e6 [hidden]"', (run / "ledger.jsonl").read_text())
        result = self.witness("type", "more words", FAKE_IME="shown:0x1")
        self.assertIn('"what":"type more words"', (self.run_of(result) / "ledger.jsonl").read_text())

    def test_woken_to_no_focused_window(self):
        result = self.witness("scroll", "down", FAKE_POWER="dozing", FAKE_FOCUS="none")
        self.assertPassedThrough(result, "scroll", "down")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] not recorded: the screen was off, and after waking it no window has the focus"),
                        result.stderr)


class ReviewUnits(unittest.TestCase):
    def test_password_input_types(self):
        import session
        for value, password in (("81", True), ("91", True), ("e1", True), ("12", True), ("1", False), ("21", False), ("2", False), ("x", None)):
            self.assertEqual(session.password_type(value), password, value)
        self.assertEqual(session.ime_state("curEditorInfo: inputType=0x81 inputType=0x1 mInputShown=true mInputEditorInfo: inputType=0x81 "), (True, True))
        self.assertEqual(session.ime_state("curEditorInfo: inputType=0x1 inputType=0x81 mInputShown=false "), (False, False), "the history is not the field")
        self.assertEqual(session.ime_state("inputType=0x81 mInputShown=false "), (False, None))
        self.assertEqual(session.ime_state(""), (None, None))

    def test_screen_flags(self):
        import session
        folder = Path(tempfile.mkdtemp(prefix="witness-test-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = folder / "ledger.jsonl"
        base = '{"hdr":{"t0":1,"wall":1,"screen":[360,740]}}\n{"f":1,"t":1,"new":[{"id":1,"a":1,"v":1},{"id":2,"surf":"drawn","a":1,"v":1,"x":0,"y":0,"w":10,"h":10}]}\n'
        for tail, flags in (("", {"surf": True, "keyboard": None}),
                            ('{"f":2,"t":2,"gone":[2]}\n', {"surf": False, "keyboard": None}),
                            ('{"f":2,"t":2,"key":1,"new":[{"id":1,"a":1,"v":1}]}\n', {"surf": False, "keyboard": None}),
                            ('{"f":2,"t":2,"ch":{"2":{"a":0}}}\n{"ev":{"to":[0,0,0,0],"show":true,"kind":"keyboard","t":2}}\n', {"surf": False, "keyboard": True}),
                            ('{"f":2,"t":2,"ch":{"2":{"surf":"canvas"}}}\n', {"surf": False, "keyboard": None}),  # (a Compose root: walked)
                            ('{"f":2,"t":2,"ch":{"2":{"y":5000}}}\n', {"surf": False, "keyboard": None})):  # (off the screen)
            path.write_text(base + tail)
            self.assertEqual(session.screen_flags(path), flags, tail)

    def test_the_watch_reads_size_and_motion_together(self):
        import session
        watch = session.LedgerWatch.__new__(session.LedgerWatch)
        watch.lock, watch.size, watch.active, watch.heard = __import__("threading").Lock(), 10, 1.0, 1.0
        self.assertEqual(watch.snapshot(), (10, 1.0, 1.0))


class IosUnits(unittest.TestCase):
    """The iOS step's own parts: the ledger it keeps (ios_part), a secure field's text."""

    def ledger(self):
        """A simulator ledger: element 1 moves every second from t=100 to t=160, element 2 is there until t=105, a
        declared animation and a touch early on, the heartbeat, and the marker at t=150. (bytes, the marker's offset)"""
        lines = [{"hdr": {"platform": "ios-sim", "screen": [390, 844], "t0": 99.0, "wall": 1.0, "fps": 60}},
                 {"tt": 100.0, "f": 1, "t": 100.0, "now": 100.01, "new": [{"id": 1, "name": "a", "x": 0, "p": 0}, {"id": 2, "name": "b", "x": 5}]},
                 {"decl": {"layer": 1, "key": "position", "dur": 0.3, "at": 100.5}}]
        for second in range(101, 161):
            lines.append({"f": second - 99, "t": float(second), "now": second + 0.01, "ch": {"1": {"x": second}}})
            if second == 105:
                lines[-1]["gone"] = [2]
            if second == 110:
                lines.append({"ev": {"kind": "touch", "phase": "down", "t": 110.2}})
            if second == 150:
                lines.append({"ev": {"kind": "action", "t": 150.5}})
            lines.append({"perf": {"t": second + 0.5, "elements": 1}})
        data = b"".join(json.dumps(line, separators=(",", ":")).encode() + b"\n" for line in lines)
        return data, data.index(b'{"ev":{"kind":"action"')

    def test_the_ledger_kept(self):
        import session
        folder = Path(tempfile.mkdtemp(prefix="witness-test-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        data, since = self.ledger()
        (folder / "ledger.jsonl").write_bytes(data + b'{"f":99,"t":161.0,"ch":{"1"')  # (a line still being written)
        kept, part = session.ios_part(folder / "ledger.jsonl", since, 120.0)
        self.assertEqual(part, data[since:])
        rows = [json.loads(line) for line in kept.splitlines()]
        key = next(row for row in rows if row.get("key"))
        self.assertEqual((key["f"], key["t"], key["now"]), (20, 119.0, 119.01), "the keyframe stands where the last frame before the cut was")
        self.assertEqual(key["new"], [{"id": 1, "name": "a", "x": 119, "p": 0}], "every element as the frames left it, the one gone left out")
        self.assertEqual(rows[0], json.loads(data.split(b"\n")[0]))
        self.assertEqual(rows[1]["decl"]["key"], "position", "a declared animation is kept")
        self.assertIn({"ev": {"kind": "touch", "phase": "down", "t": 110.2}}, rows, "an event before the cut is kept")
        self.assertEqual(sum(1 for row in rows if "perf" in row), 60, "the heartbeat is kept")
        self.assertEqual([row["t"] for row in rows if "f" in row and not row.get("key")], [float(second) for second in range(120, 161)])
        self.assertTrue(kept.endswith(data[data.index(b'{"f":21,'):]), "from the cut on, the ledger as it is")
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, None), (data, data[since:]), "no cut: the whole ledger")
        # the replay kept for the next step gives the same as a replay from the start
        cache = folder / "replay.json"
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, 110.0, cache)[0], session.ios_part(folder / "ledger.jsonl", since, 110.0)[0])
        self.assertEqual(json.loads(cache.read_text())["t"], 110.0)
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, 120.0, cache), (kept, part))
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, 115.0, cache)[0], session.ios_part(folder / "ledger.jsonl", since, 115.0)[0],
                         "an earlier cut than the one kept: replayed from the start")
        # another ledger (the app launched again): the replay kept is not used
        other = data.replace(b'"t0":99.0', b'"t0":98.0')
        (folder / "ledger.jsonl").write_bytes(other)
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, 120.0, cache)[0], session.ios_part(folder / "ledger.jsonl", since, 120.0)[0])
        self.assertTrue(session.ios_part(folder / "ledger.jsonl", since, 120.0, cache)[0].startswith(other.split(b"\n")[0]))
        # a torn line before the cut: no keyframe is made
        (folder / "ledger.jsonl").write_bytes(data.replace(b'{"f":12,', b'{"f":12', 1))
        self.assertIsNone(session.ios_part(folder / "ledger.jsonl", since, 120.0)[0])

    def test_a_private_command_in_the_ledger_kept(self):
        """WITNESS=0: an event from a private command's span is not carried into a later step's ledger, and a step cut
        by one keeps the ledger only up to the size at the cut."""
        import session
        folder = Path(tempfile.mkdtemp(prefix="witness-test-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        data, since = self.ledger()
        (folder / "ledger.jsonl").write_bytes(data)
        kept, _ = session.ios_part(folder / "ledger.jsonl", since, 120.0, spans=[(110.0, 111.0)])
        self.assertNotIn(b'"kind":"touch"', kept, "the touch on the private screen")
        self.assertIn(b'"decl"', kept)
        self.assertEqual(session.ios_part(folder / "ledger.jsonl", since, 120.0, spans=[(112.0, None)])[0],
                         session.ios_part(folder / "ledger.jsonl", since, 120.0)[0], "a span after the touch takes nothing away")
        cache = folder / "replay.json"
        session.ios_part(folder / "ledger.jsonl", since, 115.0, cache, spans=[(110.0, 111.0)])
        self.assertNotIn(b'"kind":"touch"', session.ios_part(folder / "ledger.jsonl", since, 120.0, cache)[0], "nor through the replay kept")
        kept, _ = session.ios_part(folder / "ledger.jsonl", since, 140.0, through=since)
        self.assertEqual([json.loads(line)["t"] for line in kept.splitlines() if line.startswith(b'{"f"') and b'"key"' not in line],
                         [float(second) for second in range(151, 161)], "through: every frame before the size `since` replayed")
        limit = data.index(b'{"f":55,')
        kept, part = session.ios_part(folder / "ledger.jsonl", since, 120.0, limit=limit + 5)
        self.assertTrue(kept.endswith(data[data.index(b'{"f":21,'):limit]), "up to the last whole line before the limit")
        self.assertEqual(part, data[since:limit])

    def test_a_secure_field_holding_a_text(self):
        import session
        bullets = "\u2022" * 6
        self.assertTrue(session.secure_typed(json.dumps({"f": 1, "t": 1, "ch": {"4": {"txt": bullets}}}, ensure_ascii=False).encode()))
        self.assertTrue(session.secure_typed(json.dumps({"f": 1, "t": 1, "new": [{"id": 4, "txt": bullets}]}).encode()), "escaped")
        self.assertFalse(session.secure_typed(json.dumps({"f": 1, "t": 1, "ch": {"4": {"txt": bullets + " 1234"}}}, ensure_ascii=False).encode()),
                         "a masked card number is no secure field")
        self.assertFalse(session.secure_typed(b'{"f":1,"t":1,"ch":{"4":{"txt":"Password"}}}\n'))

class LedgerReturns(unittest.TestCase):
    def test_an_animation_that_came_back(self):
        import session
        fixture = str(LAB / "tests/fixtures/ledger.jsonl")
        back = '{"f":901,"t":1,"ch":{"7":{"a":0.5,"x":21}}}\n{"stall":{"from":1,"to":2,"ms":1}}\n{"f":902,"t":2,"ch":{"7":{"a":1,"x":20}}}\n'
        self.assertTrue(session.ledger_returns(fixture, back))
        self.assertTrue(session.ledger_returns(fixture, ""))
        self.assertFalse(session.ledger_returns(fixture, back.split("\n")[0] + "\n"), "still on its way back")
        self.assertFalse(session.ledger_returns(fixture, back[:-12]), "a line cut short")
        self.assertFalse(session.ledger_returns(fixture, '{"f":901,"t":1,"new":[{"id":99,"x":0}]}\n'), "something new")
        self.assertFalse(session.ledger_returns(fixture, '{"f":901,"t":1,"gone":[7]}\n'), "something gone")
        self.assertFalse(session.ledger_returns(fixture, '{"ev":{"kind":"touch","t":1}}\n'), "a touch")
        self.assertFalse(session.ledger_returns(fixture, '{"f":901,"t":1,"key":1,"new":[]}\n'), "another marker")
        self.assertFalse(session.ledger_returns(str(LAB / "tests/no-such-ledger.jsonl"), back))


class NotDebuggable(Phone):
    def test_said_once_per_process(self):
        self.witness("open", APP)
        (self.phone / APP / "nodebug").touch()
        first = self.witness("press", "@e1")
        self.assertPassedThrough(first, "press", "@e1")
        self.assertEqual(self.tape_lines(first), [f"[tape] off: {APP} is not a debuggable build (actions are not recorded)"])
        second = self.witness("press", "@e1")
        self.assertPassedThrough(second, "press", "@e1")
        self.assertEqual(self.tape_lines(second), [])
        self.witness("open", APP)  # a new process: said again
        third = self.witness("back")
        self.assertEqual(len(self.tape_lines(third)), 1)
        self.assertFalse((self.field / "lab/runs").exists())
        self.assertEqual([call for call in self.calls("adb.log") if "attach-agent" in call], [])


OFF = "[tape] off: no app yet: set WITNESS_APP, or open the app through this launcher (actions are not recorded)"


class Output(Phone):
    """WITNESS_OUT, last.txt and `witness last` (an action with no app yet is not recorded and says so: no recorder
    needed)."""

    def test_lines_go_to_stdout_only_where_it_is_safe(self):
        self.assertEqual(self.witness("press", "@e1").stdout, "fake press: ok\n")
        out = self.witness("press", "@e1", WITNESS_OUT="stdout")
        self.assertEqual((out.stdout, out.stderr, out.returncode), ("fake press: ok\n" + OFF + "\n", "fake press: note\n", 0))
        both = self.witness("press", "@e1", WITNESS_OUT="both", FAKE_EXIT_PRESS="4")
        self.assertEqual((both.stdout, both.stderr, both.returncode), ("fake press: ok\n" + OFF + "\n", "fake press: note\n" + OFF + "\n", 4))
        # asked for JSON, or the driver's stdout is JSON: stdout stays the driver's alone
        for args, env in ((("press", "@e1", "--json"), {}), (("press", "--format", "json", "@e1"), {}), (("press", "@e1"), {"FAKE_STDOUT": '{"ok": true}'})):
            with self.subTest(args=args):
                result = self.witness(*args, WITNESS_OUT="both", **env)
                self.assertPassedThrough(result, *args, **env)
                self.assertEqual(self.tape_lines(result), [OFF])
        # a read-only command's stdout is data: never
        snapshot = self.witness("snapshot", "-i", WITNESS_OUT="stdout")
        self.assertPassedThrough(snapshot, "snapshot", "-i")

    def test_last_txt_and_witness_last(self):
        self.witness("press", "@e1")
        text = (self.field / "lab/last.txt").read_text()
        self.assertRegex(text.splitlines()[0], r"^step: press  run: -  mode: sync  at: \S+  started: [\d.]+$")
        self.assertEqual(text.splitlines()[1:], [OFF])
        self.assertEqual(list((self.field / "lab").glob("*.tmp")) + list((self.field / "lab").glob(".*.tmp")), [])
        last = self.witness("witness", "last")
        self.assertEqual((last.stdout, last.returncode), (text, 0))
        self.assertFalse([call for call in self.calls("device.log") if "witness" in call], "never passed to the driver")
        self.assertEqual(self.witness("witness", "last", WITNESS_LEAD="other").returncode, 1)

    def test_async_off_is_said_at_once(self):
        result = self.witness("press", "@e1", WITNESS_WAIT="async", FAKE_EXIT_PRESS="3")
        self.assertPassedThrough(result, "press", "@e1", FAKE_EXIT_PRESS="3")
        self.assertEqual(self.tape_lines(result), [OFF])
        row = self.usage()[-1]
        self.assertEqual((row["mode"], row["error"], row["cut"]), ("async", OFF[len("[tape] "):], False))
        self.assertEqual(self.witness("press", "@e1").stderr.count("[tape]"), 1, "said once")


class Concurrent(Phone):
    def test_state_saves_at_once(self):
        """Field 12-15: two calls at once raced on one temporary name (FileNotFoundError), and the later one's whole
        state undid the earlier one's change. Eight processes each change their own keys twenty times."""
        code = ("import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('witness', {str(LAB / 'bin/witness.py')!r})\n"
                "w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)\n"
                "one = w.Witness([], {'WITNESS_LEAD': 'lab', 'WITNESS_FIELD': sys.argv[1]})\n"
                "for n in range(20):\n"
                "    state = one.load_state()\n"
                "    state.setdefault('attached', {})[f'{sys.argv[2]} {n}'] = {'pid': n}\n"
                "    state.pop('gone', None)\n"
                "    one.save_state(state)\n")
        (self.field / "lab").mkdir(parents=True)
        (self.field / "lab/.witness-state.json").write_text(json.dumps({"app": APP, "gone": 1}))
        workers = [subprocess.Popen([sys.executable, "-I", "-c", code, str(self.field), f"k{index}"], stderr=subprocess.PIPE, text=True)
                   for index in range(8)]
        for worker in workers:
            said = worker.communicate(timeout=60)[1]
            self.assertEqual((worker.returncode, said), (0, ""))
        state = json.loads((self.field / "lab/.witness-state.json").read_text())
        self.assertEqual((len(state["attached"]), state["app"], "gone" in state), (160, APP, False))
        self.assertEqual([path.name for path in (self.field / "lab").iterdir() if path.name.endswith(".tmp")], [])

    def test_two_actions_at_once(self):
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached
        env = dict(self.env, FAKE_SLEEP="0.3")
        calls = [subprocess.Popen([str(WITNESS), "press", f"@e{index}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                 for index in (2, 3)]
        results = [call.communicate(timeout=60) + (call.returncode,) for call in calls]
        for out, err, code in results:
            self.assertEqual((out, code), ("fake press: ok\n", 0))
            self.assertNotRegex(err, r"\[tape\] error: ", err)
        runs = [line.split("recorded: ")[1].rsplit("/tape.txt", 1)[0] for _, err, _ in results for line in err.splitlines() if "recorded: " in line]
        self.assertEqual(len(set(runs)), 2, "each its own run dir")
        self.assertEqual(len(self.usage()), 3)


@unittest.skipUnless(STAGED.exists(), "the recorder's attach files are not staged (android/.local/attach)")
class Async(Phone):
    """WITNESS_WAIT=async: the call returns once the command did; the step settles in a background process; its lines
    come with the next call (or `witness last`), each once; the next action ends a step still settling."""

    def setUp(self):
        super().setUp()
        self.env["WITNESS_WAIT"] = "async"
        self.addCleanup(self.witness, "witness", "last", "--wait")  # (no background step outlives the test's folder)
        self.witness("open", APP)

    def test_async_is_the_default(self):
        del self.env["WITNESS_WAIT"]
        result = self.witness("press", "@e1")
        self.assertPassedThrough(result, "press", "@e1")
        run = self.pending_run(result)
        self.witness("witness", "last", "--wait")
        self.assertEqual(self.row(run)["mode"], "async")
        self.assertEqual(self.tape_lines(self.witness("back", WITNESS_WAIT="sync"))[-1][:len("[tape] recorded: ")], "[tape] recorded: ")
        self.assertEqual(self.usage()[-1]["mode"], "sync")

    def pending_run(self, result):
        line = self.tape_lines(result)[-1]
        self.assertRegex(line, r"^\[tape\] pending: \S+/runs/\d{8}-\d{6}-[\w-]+ settles in the background \(async\)")
        return Path(line.split("pending: ")[1].split(" settles")[0])

    def row(self, run):
        return next(entry for entry in self.usage() if entry.get("run") == str(run))

    def test_the_call_returns_when_the_command_did(self):
        first = self.witness("press", "@e1")
        self.assertPassedThrough(first, "press", "@e1")
        run = self.pending_run(first)
        self.assertEqual(len(self.tape_lines(first)), 1)
        last = self.witness("witness", "last", "--wait")
        tag = f"[tape] [earlier press {run.name}] "
        self.assertEqual(last.stdout.splitlines()[0], tag + f"attached the recorder to {APP} (pid 4000)")
        self.assertRegex(last.stdout.splitlines()[-1], "^" + re.escape(tag) + r"recorded: .*/tape\.txt \(\d+ lines\)$")
        self.assertTrue((run / "tape.txt").exists() and (run / "final.png").exists())
        # the time the caller waited, and the step's own
        second = self.witness("scroll", "down")
        self.witness("witness", "last", "--wait")
        row = self.row(self.pending_run(second))
        self.assertEqual((row["mode"], row["cut"], row["error"]), ("async", False, None))
        self.assertLess(row["seconds_added"], 1.5)
        self.assertGreater(row["seconds_background"], row["seconds_added"] + 0.5)
        self.assertGreater(row["tape_chars"], 0)
        # printed once: then only last.txt (the latest step), and nothing for a later command
        again = self.witness("witness", "last")
        self.assertTrue(again.stdout.startswith("step: scroll  run: "), again.stdout)
        self.assertEqual(self.tape_lines(self.witness("snapshot")), [])
        self.assertEqual([line for line in self.tape_lines(self.witness("press", "@e2")) if "[earlier" in line], [])

    def test_the_next_action_ends_a_step_still_settling(self):
        self.witness("press", "@e1")
        self.witness("witness", "last", "--wait")  # (attached, settled)
        moving = threading.Event()

        def move():
            # (the app keeps drawing: the step would wait LONGEST_WAIT for quiet)
            for n in range(60):
                if moving.wait(0.05):
                    return
                with open(self.phone / APP / "files/ledger.jsonl", "a") as ledger:
                    ledger.write('{"f":%d,"t":411131.6,"ch":{"7":{"x":%d}}}\n' % (900 + n, n))

        mover = threading.Thread(target=move)
        mover.start()
        self.addCleanup(moving.set)
        first = self.witness("press", "@e2")
        cut = self.pending_run(first)
        second = self.witness("press", "@e3", WITNESS_OUT="stdout")
        moving.set()
        mover.join()
        self.assertEqual((second.stdout.splitlines()[0], self.driver_part(second), second.returncode), ("fake press: ok", "fake press: note\n", 0))
        rest = self.witness("witness", "last", "--wait")
        seen = self.tape_lines(second) + second.stdout.splitlines() + rest.stdout.splitlines()
        mine = [line for line in seen if f"[earlier press {cut.name}]" in line]
        self.assertIn("the next action came before the screen settled: this step ended there", mine[0])
        self.assertEqual(sum(1 for line in mine if "recorded: " in line), 1, "printed once")
        self.assertEqual(self.tape_lines(second), [], "WITNESS_OUT=stdout: the lines are on stdout")
        self.assertIn("[tape] pending: ", second.stdout)
        # its picture and tape end where the next action began
        ledger = (cut / "ledger.jsonl").read_text()
        self.assertIn('"what":"press @e2"', ledger)
        self.assertNotIn('"what":"press @e3"', ledger)
        self.assertTrue((cut / "tape.txt").exists() and (cut / "final.png").exists())
        row, later = self.row(cut), self.usage()[-1]
        self.assertEqual((row["cut"], later["cut"]), (True, False))
        self.assertLessEqual(later.get("seconds_cut_wait", 0), 0.4, "the next action waited at most ~0.3 s for it")
        self.assertIn('"what":"press @e3"', (Path(later["run"]) / "ledger.jsonl").read_text())

    CANARY = "PRIVATE-CANARY-7f3a"

    def private_scene(self):
        """A step still settling (the app keeps drawing), then `WITNESS=0 press @e9` opens a screen with CANARY on it,
        which stays up until the step would have settled on it, then `WITNESS=0 back` closes it. The cut step's run.
        (Pictures through the launcher, whose fake writes what the screen shows into them.)"""
        self.env["WITNESS_SCREENCAP"] = "0"
        self.witness("press", "@e1")
        self.witness("witness", "last", "--wait")  # (attached, settled)
        moving = threading.Event()

        def move():
            for n in range(60):
                if moving.wait(0.05):
                    return
                with open(self.phone / APP / "files/ledger.jsonl", "a") as ledger:
                    ledger.write('{"f":%d,"t":411131.6,"ch":{"7":{"x":%d}}}\n' % (900 + n, n))

        mover = threading.Thread(target=move)
        mover.start()
        self.addCleanup(moving.set)
        cut = self.pending_run(self.witness("press", "@e2"))
        private = self.witness("press", "@e9", WITNESS="0", FAKE_SHOW=f"{APP}:{self.CANARY}")
        self.assertEqual((private.stdout, private.stderr, private.returncode), ("fake press: ok\n", "fake press: note\n", 0))
        moving.set()
        mover.join()
        self.witness("witness", "last", "--wait")  # (the cut step, done; uncut, it would settle on the private screen now)
        closed = self.witness("back", WITNESS="0", FAKE_SHOW=APP)
        self.assertEqual((closed.stdout, closed.returncode), ("fake back: ok\n", 0))
        return cut

    def test_a_private_command_first_ends_a_step_still_settling(self):
        cut = self.private_scene()
        calls = self.calls("device.log")
        private = calls.index(["press", "@e9"])
        shots = [index for index, call in enumerate(calls) if call[:1] == ["screenshot"] and call[1].startswith(str(cut))]
        self.assertTrue(shots)
        self.assertLess(max(shots), private, "the cut step took its last picture before the private command ran")
        acks = list((self.field / "lab/.witness-steps").glob("*.ack"))
        self.assertEqual(len(acks), 1)
        self.assertLessEqual(acks[0].stat().st_mtime, float((self.phone / "shown-at").read_text()), "its final picture fixed first")
        row = self.row(cut)
        self.assertEqual((row["cut"], row["error"]), (True, None))
        ledger = (cut / "ledger.jsonl").read_text()
        self.assertIn('"what":"press @e2"', ledger)
        self.assertNotIn(self.CANARY, ledger)
        self.assertNotIn('"f":950', ledger, "no frame from the private command on")
        self.assertTrue((cut / "tape.txt").exists())
        self.assertNotIn(self.CANARY.encode(), (cut / "final.png").read_bytes())

    def test_what_a_private_command_shows_is_never_kept(self):
        self.private_scene()
        run = self.pending_run(self.witness("press", "@e3"))
        last = self.witness("witness", "last", "--wait")
        self.assertRegex(last.stdout, re.escape(f"[earlier press {run.name}] ") + r"recorded: .*/tape\.txt")
        ledger = (run / "ledger.jsonl").read_text()
        self.assertIn('"what":"press @e3"', ledger)
        self.assertNotIn('"f":950', ledger, "the step soon after keeps its ledger from its own marker on")
        self.assertIn(self.CANARY, (self.phone / APP / "files/ledger.jsonl").read_text(), "(the recorder on the phone did record it)")
        leaked = [str(path) for path in self.field.rglob("*") if path.is_file() and self.CANARY.encode() in path.read_bytes()]
        self.assertEqual(leaked, [])
        windows = json.loads((self.field / "lab/.witness-state.json").read_text())["private"]
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(window[1] is not None and window[3] is not None for window in windows))

    def test_a_private_command_stops_a_step_that_does_not_fix_its_picture(self):
        """A cut step whose final picture is not fixed within PRIVATE_WAIT is stopped before the private command runs."""
        witness = load_witness_module()
        home = self.field / "lab"
        steps = home / ".witness-steps"
        steps.mkdir(parents=True, exist_ok=True)
        run = home / "runs/20261222-000000-press"
        run.mkdir(parents=True)
        (run / "final.png").write_bytes(b"picture")
        stuck = subprocess.Popen([sys.executable, "-c", "import os, time; os.setsid(); time.sleep(60)"])
        self.addCleanup(stuck.kill)
        time.sleep(0.2)
        report = {"id": "1-stuck", "verb": "press", "run": str(run), "pid": stuck.pid, "started": time.time(), "status": "pending",
                  "lines": [], "printed": False}
        (steps / "1-stuck.json").write_text(json.dumps(report))
        call = witness.Witness(["press", "@e9"], dict(self.env, WITNESS="0"))
        self.assertEqual(call.home, home)
        call.cut_pending(private=True)
        self.assertTrue((steps / "1-stuck.cut").exists())
        self.assertTrue(json.loads((steps / "1-stuck.cut").read_text())["private"])
        missing = call.await_cut(0.2)
        self.assertEqual([entry["id"] for entry in missing], ["1-stuck"])
        call.stop_uncut(missing)
        self.assertIsNotNone(stuck.wait(timeout=5), "stopped")
        self.assertFalse((run / "final.png").exists(), "its unfinished picture removed")
        saved = json.loads((steps / "1-stuck.json").read_text())
        self.assertEqual(saved["status"], "done")
        self.assertIn("WITNESS=0", saved["lines"][0])

    def test_a_dead_recorder_found_in_the_background(self):
        """The misses are counted by the background steps (each beside the next call's own, which cuts it), in the
        shared state: the recorder is attached once more, then said not running once, by the call in front; later
        actions pass straight through."""
        self.witness("press", "@e1")
        self.witness("witness", "last", "--wait")  # (attached)
        own, earlier = [], []
        for _ in range(8):
            result = self.witness("press", "@e2", FAKE_NO_MARKER="1")
            self.assertEqual((result.stdout, result.returncode), ("fake press: ok\n", 0))
            for line in self.tape_lines(result):
                (earlier if line.startswith("[tape] [earlier ") else own).append(line)
            if any(line.startswith(DEAD) for line in own):
                break
        earlier += self.witness("witness", "last", "--wait").stdout.splitlines()
        self.assertEqual(sum(1 for line in own if line.startswith(DEAD)), 1, own)
        self.assertFalse([line for line in earlier if DEAD[len("[tape] "):] in line], "said by the call in front, once")
        self.assertTrue(any("did not receive the marker" in line for line in earlier), earlier)
        self.assertEqual(len([call for call in self.calls("adb.log") if call[1:3] == ["am", "attach-agent"]]), 2, "one more attach")
        entry = json.loads((self.field / "lab/.witness-state.json").read_text())["attached"][f"emulator-5554 {APP}"]
        self.assertIn("dead", entry)
        result = self.witness("back", FAKE_NO_MARKER="1")
        self.assertPassedThrough(result, "back")
        self.assertEqual(self.tape_lines(result), [])
        self.assertEqual((self.usage()[-1]["recorder"], self.usage()[-1]["mode"]), ("not running", "async"))


class PrivateUnits(unittest.TestCase):
    """WITNESS=0: what session.py keeps of the ledger around a private command."""

    def test_the_ledger_up_to_the_cut(self):
        import session
        data = b'{"f":1,"t":1.0}\n{"f":2,"t":2.0}\n{"f":3,"t":3.0}\n'
        self.assertEqual(session.kept_until(data, 0, None), data)
        self.assertEqual(session.kept_until(data, 0, 20), b'{"f":1,"t":1.0}\n', "a line cut short is not kept")
        self.assertEqual(session.kept_until(data, 100, 116), b'{"f":1,"t":1.0}\n', "from the offset the data begins at")
        self.assertEqual(session.kept_until(data, 100, 50), b"")
        self.assertEqual(session.kept_until(data, 0, 0), b"")

    def test_from_the_steps_own_marker(self):
        import session
        lines = [b'{"f":9,"t":9.0,"new":[{"id":950,"txt":"secret"}]}', b'{"f":9,"t":9.9,"gone":[950]}', b'{"perf":{"t":9.95}}',
                 b'{"f":9,"t":9.97,"key":1,"new":[]}', b'{"ev":{"what":"press @e3","kind":"action","t":10.0}}', b'{"f":10,"t":10.2,"ch":{}}']
        data = b"\n".join(lines) + b"\n"
        self.assertEqual(session.from_own_marker(data), b"\n".join(lines[3:]) + b"\n")
        no_key = b"\n".join(lines[:3] + lines[4:]) + b"\n"
        self.assertEqual(session.from_own_marker(no_key), b"\n".join(lines[4:]) + b"\n", "no keyframe: from the marker")
        self.assertEqual(session.from_own_marker(b"".join(lines[:2])), b"".join(lines[:2]), "no marker: as it is (the step stops)")

    def test_soon_after_a_private_command(self):
        import session
        now = 10000.0
        self.assertFalse(session.after_private(None, now))
        self.assertFalse(session.after_private([[now - 500, now - 400, 1.0, 2.0]], now))
        self.assertTrue(session.after_private([[now - 500, now - 100, 1.0, 2.0]], now))
        self.assertTrue(session.after_private([[now - 5, None, 1.0, None]], now), "one still running")
        self.assertFalse(session.after_private([[now - 5000, None, 1.0, None]], now), "one that never ended, long ago")
        self.assertTrue(session.after_private([["?"]], now), "one that cannot be read")
        self.assertEqual(session.private_spans([[now - 5, now - 4, 1.0, 2.0], [now - 3, None, 3.0, None], ["?"]]), [(1.0, 2.0), (3.0, None)])


class Trim(unittest.TestCase):
    def test_a_cut_ledger_ends_at_the_next_marker(self):
        import session
        lines = [b'{"hdr":{"t0":1}}', b'{"f":1,"t":9.9,"key":1,"new":[]}', b'{"ev":{"what":"press @e1","kind":"action","t":10.0}}',
                 b'{"f":2,"t":10.5,"ch":{"7":{"x":1}}}', b'{"f":2,"t":11.0,"key":1,"new":[]}', b'{"ev":{"what":"press @e2","kind":"action","t":11.03}}',
                 b'{"f":3,"t":11.2,"ch":{"7":{"x":2}}}']
        data = b"\n".join(lines) + b"\n"
        self.assertEqual(session.trim_at_next_marker(data, 10.0), b"\n".join(lines[:4]) + b"\n")
        self.assertEqual(session.trim_at_next_marker(data, 11.03), data)
        self.assertEqual(session.trim_at_next_marker(data, None), data)


DEAD = "[tape] witness: recorder not running, actions are not recorded; reason: "


class DeadRecorder(Phone):
    """A recorder that stopped (2026-12-17: 92 actions in a row each ran a whole step to end in a missed marker): two
    misses with a still ledger, one more attach, one more miss, then one line and the actions pass straight through
    until the app is relaunched."""

    def setUp(self):
        super().setUp()
        if not STAGED.exists():
            self.skipTest("the recorder's attach files are not staged")
        self.witness("open", APP)
        self.witness("press", "@e1")  # attached

    def runs(self):
        return sorted(path.name for path in (self.field / "lab/runs").iterdir())

    def test_one_line_then_passthrough_then_recovery(self):
        missed = "[tape] not recorded: the recorder did not receive the marker (it may have stopped)"
        for _ in range(2):
            self.assertEqual(self.tape_lines(self.witness("press", "@e2", FAKE_NO_MARKER="1")), [missed])
        third = self.witness("press", "@e2", FAKE_NO_MARKER="1")
        self.assertPassedThrough(third, "press", "@e2")
        self.assertEqual(self.tape_lines(third), [f"[tape] attached the recorder to {APP} again (pid 4000): the markers of the last 2 actions "
                                                  "did not reach the ledger, and it did not grow while the step ran (no heartbeat)", missed])
        self.assertEqual(len([call for call in self.calls("adb.log") if call[1:3] == ["am", "attach-agent"]]), 2, "one more attach")

        runs = self.runs()
        fourth = self.witness("press", "@e3", FAKE_NO_MARKER="1", FAKE_EXIT_PRESS="4")
        self.assertPassedThrough(fourth, "press", "@e3", FAKE_EXIT_PRESS="4")
        self.assertEqual(len(self.tape_lines(fourth)), 1)
        self.assertTrue(self.tape_lines(fourth)[0].startswith(DEAD + "the markers of the last 3 actions did not reach the ledger"), fourth.stderr)
        self.assertIn("attaching it again did not help", fourth.stderr)
        self.assertIn(f"close and open {APP} again to record", fourth.stderr)
        self.assertEqual(self.usage()[-1]["recorder"], "not running")
        self.assertTrue(self.usage()[-1]["error"].startswith("witness: recorder not running"))

        for args in (("swipe", "1", "2", "3", "4"), ("back",)):
            calls = len(self.calls("adb.log"))
            result = self.witness(*args, FAKE_NO_MARKER="1")
            self.assertPassedThrough(result, *args)
            self.assertEqual(self.tape_lines(result), [], "said once, not per action")
            self.assertEqual(self.calls("adb.log")[calls:], [["shell", "pidof", "-s", APP]], "one pidof, nothing else")
            entry = self.usage()[-1]
            self.assertEqual((entry["recorder"], entry["error"]), ("not running", "off"))
            self.assertIn("did not reach the ledger", entry["passthrough"])
            self.assertLess(entry["seconds_added"], 1.5)
        self.assertEqual(self.runs(), runs, "no run dir for an action passed through")
        self.assertEqual(sum(1 for call in self.calls("device.log") if call[:1] == ["back"]), 1, "the action ran once")

        self.witness("open", APP)  # relaunched: a new process, recorded again
        back = self.witness("press", "@e4")
        self.assertEqual(self.tape_lines(back)[0], f"[tape] attached the recorder to {APP} (pid 4001)")
        self.assertTrue(self.tape_lines(back)[-1].startswith("[tape] recorded: "), back.stderr)
        state = json.loads((self.field / "lab/.witness-state.json").read_text())["attached"][f"emulator-5554 {APP}"]
        self.assertFalse(set(state) & {"misses", "still", "dead", "reattached"}, state)

    def test_a_marker_that_arrives_clears_the_suspicion(self):
        self.witness("press", "@e2", FAKE_NO_MARKER="1")
        path = self.field / "lab/.witness-state.json"
        self.assertEqual(json.loads(path.read_text())["attached"][f"emulator-5554 {APP}"]["misses"], 1)
        result = self.witness("press", "@e2")
        self.assertTrue(self.tape_lines(result)[-1].startswith("[tape] recorded: "), result.stderr)
        self.assertNotIn("misses", json.loads(path.read_text())["attached"][f"emulator-5554 {APP}"])


class NotRunning(Phone):
    """An app that is not running: said once, then the actions pass through quietly (usage.jsonl keeps the line each
    time) until it runs again."""

    LINE = f"not recorded: {APP} is not running (open it first)"

    def test_said_once_then_quiet_until_it_runs(self):
        first = self.witness("press", "@e1", WITNESS_APP=APP)
        self.assertPassedThrough(first, "press", "@e1")
        self.assertEqual(self.tape_lines(first), ["[tape] " + self.LINE])
        for args in (("swipe", "1", "2", "3", "4"), ("back",)):
            calls = len(self.calls("adb.log"))
            result = self.witness(*args, WITNESS_APP=APP)
            self.assertPassedThrough(result, *args)
            self.assertEqual(self.tape_lines(result), [], "said once, not per action")
            self.assertEqual(self.calls("adb.log")[calls:], [["shell", "pidof", "-s", APP]], "one pidof, nothing else")
            self.assertEqual(self.usage()[-1]["error"], self.LINE)
        self.assertEqual([row["error"] for row in self.usage()], [self.LINE] * 3)
        self.assertFalse((self.field / "lab/runs").exists() and any((self.field / "lab/runs").iterdir()), "no run dir")

        # another phone: said there too
        other = self.witness("back", WITNESS_APP=APP, ANDROID_SERIAL="emulator-5556")
        self.assertEqual(self.tape_lines(other), ["[tape] " + self.LINE])

        if not STAGED.exists():
            return
        self.witness("open", APP)
        self.assertTrue(self.tape_lines(self.witness("press", "@e1"))[-1].startswith("[tape] recorded: "))
        (self.phone / APP / "pid").unlink()  # it stopped again: said again, once
        self.assertEqual(self.tape_lines(self.witness("press", "@e1")), ["[tape] " + self.LINE])
        self.assertEqual(self.tape_lines(self.witness("press", "@e1")), [])

    def test_open_says_it_again(self):
        self.witness("press", "@e1", WITNESS_APP=APP)
        self.witness("open", APP)
        (self.phone / APP / "pid").unlink()  # (an app that stopped at once)
        self.assertEqual(self.tape_lines(self.witness("press", "@e1")), ["[tape] " + self.LINE])


class DeadRecorderUnits(unittest.TestCase):
    def test_the_verdict(self):
        witness = load_witness_module().Witness([], {})
        self.assertIsNone(witness.suspect({}))
        self.assertIsNone(witness.suspect({"misses": 1, "still": True}), "one miss: suspect only")
        self.assertIsNone(witness.suspect({"misses": 2, "still": False}), "the ledger grew: one more try")
        self.assertEqual(witness.suspect({"misses": 2, "still": True})[0], "reattach")
        self.assertEqual(witness.suspect({"misses": 3, "still": False})[0], "reattach", "three in a row in any case")
        verdict = witness.suspect({"misses": 3, "still": True, "reattached": True,
                                   "why": "the recorder did not receive the marker (it may have stopped); its last error: stopped: 50 recorder errors"})
        self.assertEqual(verdict[0], "dead")
        self.assertIn("its last error: stopped: 50 recorder errors; attaching it again did not help", verdict[1])


PRUNE = LAB / "bin/witness-prune"


class Prune(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="witness-prune-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.field = self.tmp / "field"
        self.lead = self.field / "lab"
        self.runs = self.lead / "runs"
        for name in ("20261201-100000-press", "20261201-100001-scroll", "20261202-120000-back", "20261203-090000-press",
                     "20261203-090000-press-2", "20261204-080000-swipe"):
            (self.runs / name).mkdir(parents=True)
            (self.runs / name / "before.png").write_bytes(b"x" * 1000)
        self.recent = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() - 60)) + "-press"
        (self.runs / self.recent).mkdir()
        for odd in (".dev/20261101-000000-press", ".ledgers"):
            (self.runs / odd).mkdir(parents=True)
        outside = self.tmp / "outside/20261101-000000-press"
        outside.mkdir(parents=True)
        (outside / "keep.png").write_bytes(b"y")
        (self.runs / "20261101-000000-link").symlink_to(outside, target_is_directory=True)
        (self.lead / "usage.jsonl").write_text("{}\n")
        (self.lead / "outcomes.jsonl").write_text(json.dumps({"helped": [{"run": "20261201-100001-scroll"}]}) + "\n")
        (self.lead / "reports").mkdir()
        (self.lead / "reports/r.md").write_text("see field/lab/runs/20261202-120000-back/tape.txt\n")
        self.env = dict(os.environ, WITNESS_FIELD=str(self.field), WITNESS_LEAD="lab")

    def prune(self, *args):
        return subprocess.run([sys.executable, "-I", str(PRUNE), *args], capture_output=True, text=True, env=self.env, timeout=60)

    def left(self):
        return sorted(path.name for path in self.runs.iterdir())

    def test_dry_run_by_default(self):
        before = self.left()
        result = self.prune("--keep", "1", "--list")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.left(), before, "nothing deleted without --yes")
        self.assertIn("would delete 4 (3.9 KB)", result.stdout)
        self.assertIn("dry run: nothing was deleted", result.stdout)
        self.assertEqual(self.prune("--keep", "1", "--yes", "--dry-run").returncode, 0)
        self.assertEqual(self.left(), before, "--dry-run wins over --yes")
        self.assertNotEqual(self.prune().returncode, 0, "nothing to keep said: refused")
        self.assertNotEqual(self.prune("--keep", "1", "--lead", "../x").returncode, 0)

    def test_the_label_and_its_old_name(self):
        """--label (--lead: its old name), else WITNESS_LABEL, else WITNESS_LEAD names the home's subfolder."""
        env = {key: value for key, value in self.env.items() if key not in ("WITNESS_LEAD", "WITNESS_LABEL")}
        for args, extra in ((["--label", "lab"], {}), (["--lead", "lab"], {}), (["--label=lab"], {"WITNESS_LABEL": "x"}),
                            ([], {"WITNESS_LABEL": "lab"}), ([], {"WITNESS_LEAD": "lab"}), ([], {"WITNESS_LABEL": "lab", "WITNESS_LEAD": "x"})):
            result = subprocess.run([sys.executable, "-I", str(PRUNE), "--keep", "1", *args], capture_output=True, text=True,
                                    env=dict(env, **extra), timeout=60)
            self.assertIn("would delete 4", result.stdout, (args, extra, result.stderr))
        bad = subprocess.run([sys.executable, "-I", str(PRUNE), "--keep", "1", "--label", "../x"], capture_output=True, text=True,
                             env=env, timeout=60)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("--label must be a plain name", bad.stderr)

    def test_yes_deletes_only_unreferenced_old_runs(self):
        result = self.prune("--keep", "1", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("deleted 4", result.stdout)
        self.assertIn("2 kept that are referenced", result.stdout)
        self.assertEqual(self.left(), sorted([".dev", ".ledgers", "20261101-000000-link", "20261201-100001-scroll",
                                              "20261202-120000-back", self.recent]))
        self.assertTrue((self.tmp / "outside/20261101-000000-press/keep.png").exists(), "nothing outside runs/")
        self.assertTrue((self.runs / ".dev/20261101-000000-press").exists())
        self.assertTrue((self.lead / "usage.jsonl").exists())

    def test_older_than_and_keep_together(self):
        # (the newest 4 named runs are kept, and only runs older than a day may go)
        result = self.prune("--keep", "4", "--older-than", "1", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.left(), sorted([".dev", ".ledgers", "20261101-000000-link", "20261201-100001-scroll", "20261202-120000-back",
                                              "20261203-090000-press", "20261203-090000-press-2", "20261204-080000-swipe", self.recent]))
        self.assertIn("deleted 0", self.prune("--older-than", "100000", "--yes").stdout)

    def test_the_witness_prunes_by_itself_once_an_hour(self):
        phone = Phone("setUp")
        phone.setUp()
        self.addCleanup(phone.doCleanups)
        env = dict(WITNESS_FIELD=str(self.field), WITNESS_KEEP="1", WITNESS_APP=APP)
        result = phone.witness("press", "@e1", **env)
        self.assertEqual(result.stdout, "fake press: ok\n")
        self.assertTrue((self.runs / ".pruned").exists())
        log = self.runs / ".prune.log"
        for _ in range(100):
            if log.exists() and "witness-prune" in log.read_text():
                break
            time.sleep(0.1)
        self.assertIn("deleted 4", log.read_text())
        self.assertNotIn("20261201-100000-press", self.left())
        self.assertIn("20261201-100001-scroll", self.left(), "referenced: kept")
        (self.runs / "20261201-100000-press").mkdir()
        phone.witness("press", "@e1", **env)
        time.sleep(0.5)
        self.assertIn("20261201-100000-press", self.left(), "not again within the hour")


def load_session_module():
    sys.path.insert(0, str(LAB))
    import session
    return session


class Portable(unittest.TestCase):
    """The witness outside this lab: its home, the config file, the serial allow-list, adb's lookup, the gate."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="witness-portable-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.w = load_witness_module()
        self.session = load_session_module()
        saved = (self.session.SERIALS, self.session.GATE)
        self.addCleanup(lambda: (setattr(self.session, "SERIALS", saved[0]), setattr(self.session, "GATE", saved[1])))

    def setup(self, env, cwd=None):
        return self.w.Setup(dict(env), cwd=cwd or self.tmp)

    def test_the_default_home_is_dot_witness_in_the_current_folder(self):
        none = {"WITNESS_CONFIG": "none"}
        self.assertEqual(self.setup(none).home(""), (self.tmp / ".witness", "default (./.witness)"))
        self.assertEqual(self.setup(dict(none, WITNESS_LEAD="qa")).home("qa")[0], self.tmp / ".witness/qa")
        self.assertEqual(self.setup(dict(none, WITNESS_HOME="runs-here")).home("qa"), (self.tmp / "runs-here/qa", "WITNESS_HOME"))
        self.assertEqual(self.setup(dict(none, WITNESS_HOME=str(self.tmp / "abs"))).home(""), (self.tmp / "abs", "WITNESS_HOME"))
        self.assertEqual(self.setup(dict(none, WITNESS_FIELD=str(self.tmp / "old"))).home("qa"), (self.tmp / "old/qa", "WITNESS_FIELD"))
        self.assertIsNone(self.setup(none).home("../up")[0])
        self.assertIsNone(self.setup(none).home(".hidden")[0])

    def test_the_default_home_end_to_end(self):
        """No WITNESS_HOME, no label, no config: the state lands in ./.witness of the folder the agent works in."""
        phone = Phone("setUp")
        phone.setUp()
        self.addCleanup(phone.doCleanups)
        env = {key: value for key, value in phone.env.items() if key not in ("WITNESS_FIELD", "WITNESS_LEAD")}
        work = self.tmp / "project"
        work.mkdir()
        done = subprocess.run([str(WITNESS), "open", APP], capture_output=True, text=True, env=env, cwd=work, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads((work / ".witness/.witness-state.json").read_text())["app"], APP)
        done = subprocess.run([str(WITNESS), "open", APP], capture_output=True, text=True, env=dict(env, WITNESS_LEAD="qa"), cwd=work, timeout=60)
        self.assertEqual(json.loads((work / ".witness/qa/.witness-state.json").read_text())["app"], APP)
        self.assertFalse((LAB / ".witness").exists() and (LAB / ".witness").stat().st_mtime > time.time() - 60, "nothing in the tree")

    def test_a_config_file(self):
        folder = self.tmp / "conf"
        folder.mkdir()
        (folder / "w.conf").write_text("# a comment\n\nWITNESS_HOME.qa = homes/qa\nWITNESS_HOME=shared\n"
                                       "WITNESS_SERIALS=serials.txt\nWITNESS_GATE=~/gate --who me\nWITNESS_FAST=1\n")
        env = {"WITNESS_CONFIG": str(folder / "w.conf")}
        setup = self.setup(env)
        self.assertEqual(setup.home("qa")[0], folder / "homes/qa", "a label's own home is the folder itself")
        self.assertEqual(setup.home("other")[0], folder / "shared/other")
        self.assertEqual(setup.home("")[0], folder / "shared")
        self.assertEqual(setup.env["WITNESS_SERIALS"], str(folder / "serials.txt"))
        self.assertEqual(setup.env["WITNESS_GATE"], os.path.expanduser("~/gate") + " --who me")
        self.assertEqual(setup.env["WITNESS_FAST"], "1")
        self.assertEqual(self.setup(dict(env, WITNESS_FAST="0")).env["WITNESS_FAST"], "0", "the environment wins")
        self.assertEqual(self.setup(dict(env, WITNESS_GATE="")).env["WITNESS_GATE"], "", "even set empty")
        self.assertEqual(self.setup(dict(env, WITNESS_HOME="mine")).home("qa")[0], self.tmp / "mine/qa", "WITNESS_HOME wins")
        self.assertNotIn("WITNESS_HOME.qa", setup.env)
        (folder / "bad.conf").write_text("WITNESS_HOME.../x=y\n")
        bad = self.setup({"WITNESS_CONFIG": str(folder / "bad.conf")})
        self.assertIn("line 1", bad.problem)
        self.assertEqual(bad.home("qa")[0], self.tmp / ".witness/qa", "a config file that cannot be read counts as none")
        self.assertIsNotNone(self.setup({"WITNESS_CONFIG": str(folder / "missing.conf")}).problem)

    def test_the_serial_allow_list_is_optional(self):
        listing = self.tmp / "serials.txt"
        listing.write_text("# the lab's phones\nphone-one  # on USB\n")
        session = self.session
        session.configure({})
        self.assertIsNone(session.allowed_serials())
        self.assertTrue(session.approved("phone-two"), "no allow-list: any device")
        session.configure({"WITNESS_SERIALS": str(listing)})
        self.assertEqual(session.allowed_serials(), {"phone-one"})
        self.assertTrue(session.approved("phone-one"))
        self.assertTrue(session.approved("emulator-5556"), "emulators always")
        self.assertFalse(session.approved("phone-two"))
        session.configure({"WITNESS_SERIALS": str(self.tmp / "missing.txt")})
        self.assertFalse(session.approved("phone-one"), "a list that cannot be read lists none")

    def test_the_serial_allow_list_end_to_end(self):
        phone = Phone("setUp")
        phone.setUp()
        self.addCleanup(phone.doCleanups)
        listing = self.tmp / "serials.txt"
        listing.write_text("phone-one\n")
        off = f"[tape] off: phone-two is not an emulator or a phone listed in {listing} (WITNESS_SERIALS; actions are not recorded)"
        running = f"[tape] not recorded: {APP} is not running (open it first)"
        cases = (({"WITNESS_SERIALS": str(listing)}, off), ({}, running), ({"WITNESS_SERIALS": str(listing), "ANDROID_SERIAL": "phone-one"}, running))
        for env, line in cases:
            env = dict({"ANDROID_SERIAL": "phone-two", "WITNESS_APP": APP}, **env)
            result = phone.witness("press", "@e1", **env)
            self.assertEqual(result.stdout, "fake press: ok\n")
            self.assertEqual(phone.tape_lines(result), [line], env)

    def test_adb_is_found_in_order(self):
        def adb_in(folder):
            path = self.tmp / folder / "adb"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#!/bin/sh\n")
            path.chmod(0o755)
            return str(path)

        find = self.session.find_adb
        on_path = adb_in("bin")
        home = adb_in("home/platform-tools")
        root = adb_in("root/platform-tools")
        empty = self.tmp / "empty"
        empty.mkdir()
        full = {"LAB_ADB": "/x/lab-adb", "ADB": "/x/adb", "ANDROID_HOME": str(self.tmp / "home"),
                "ANDROID_SDK_ROOT": str(self.tmp / "root"), "PATH": str(self.tmp / "bin")}
        self.assertEqual(find(full), ("/x/lab-adb", "LAB_ADB"))
        del full["LAB_ADB"]
        self.assertEqual(find(full), ("/x/adb", "ADB"))
        del full["ADB"]
        self.assertEqual(find(full), (home, "ANDROID_HOME"))
        self.assertEqual(find(dict(full, ANDROID_HOME=str(self.tmp / "nothing"))), (root, "ANDROID_SDK_ROOT"), "an SDK without adb is passed over")
        del full["ANDROID_HOME"]
        self.assertEqual(find(full), (root, "ANDROID_SDK_ROOT"))
        del full["ANDROID_SDK_ROOT"]
        self.assertEqual(find(full), (on_path, "PATH"))
        self.assertEqual(find({"PATH": str(empty)}), (os.path.expanduser("~/Library/Android/sdk/platform-tools/adb"), "default"))
        self.assertEqual(find({"ADB": "~/sdk/adb"})[0], os.path.expanduser("~/sdk/adb"))

    def test_the_gate_command(self):
        gate = self.tmp / "my gate"
        gate.mkdir()
        program = gate / "check"
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)
        session = self.session
        for value, expected in ((None, None), ("", None), (f"'{program}' --who qa", [str(program), "--who", "qa"]),
                                (str(self.tmp / "missing"), None), ("sh -c true", [shutil.which("sh"), "-c", "true"]), ("'unclosed", None)):
            session.configure({} if value is None else {"WITNESS_GATE": value})
            self.assertEqual(session.gate_command(), expected, value)


class Doctor(Phone):
    """`witness doctor`: one line per check, a fix for each failure, exit 1 on a required failure, no device change."""

    def doctor(self, *args, **env):
        return self.witness("witness", "doctor", *args, **env)

    def lines(self, result):
        return {line.split(":", 1)[0].split()[-1]: line for line in result.stdout.splitlines() if not line.startswith("doctor:")}

    def test_ready(self):
        (self.phone / APP).mkdir()
        result = self.doctor("--package", APP)
        lines = self.lines(result)
        for name in ("python", "numpy", "pillow", "config", "home", "launcher", "platform", "adb", "devices", "serial", "allow-list",
                     "installed", "debuggable", "attach"):
            self.assertTrue(lines[name].startswith("ok "), lines.get(name))
        self.assertIn("Android Debug Bridge version 1.0.41 (", lines["adb"].replace(": Android", " Android") + " (")
        self.assertIn("(from LAB_ADB)", lines["adb"])
        self.assertIn("emulator-5554", lines["devices"])
        self.assertIn(f"{self.field / self.env['WITNESS_LEAD']} (WITNESS_FIELD), made at the first action", lines["home"])
        self.assertIn("possible (API 34, arm64)", lines["attach"])
        self.assertIn("not running", lines["attach"])
        self.assertIn("WITNESS_SERIALS not set: any device", lines["allow-list"])
        self.assertTrue(lines["ocr"].startswith(("ok ", "warn ")))
        if STAGED.exists():
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(result.stdout.splitlines()[-1], "doctor: ready")
            self.assertEqual(lines["prebuilt"], "ok    prebuilt: 3 files match android/prebuilt.sha256")
        else:
            self.assertTrue(lines["recorder"].startswith("FAIL"))
        # no device state changed: adb was only asked, the launcher only --version, no folder was made
        asked = self.calls("adb.log")
        self.assertEqual(sorted({" ".join(call[:2]) if call[0] != "shell" else " ".join(call[:3]) for call in asked}),
                         ["devices", "shell getprop ro.build.version.sdk", "shell getprop ro.product.cpu.abilist",
                          "shell pidof -s", "shell pm path", "shell run-as " + APP, "version"])
        self.assertEqual(self.calls("device.log"), [["--version"]])
        self.assertFalse(self.field.exists())

    def test_failures_each_with_a_fix(self):
        (self.phone / APP).mkdir()
        (self.phone / APP / "nodebug").touch()
        result = self.doctor("--package", APP, FAKE_SDK="26", FAKE_ABI="x86_64", AGENT_DEVICE_REAL="",
                             ANDROID_SERIAL="emulator-5556", FAKE_DEVICES="emulator-5554,phone-9:unauthorized")
        self.assertEqual(result.returncode, 1)
        lines = self.lines(result)
        for name in ("launcher", "serial", "debuggable", "attach"):
            self.assertTrue(lines[name].startswith("FAIL"), lines[name])
            self.assertIn("(fix: ", lines[name])
        self.assertIn("a release build is passed through unrecorded", lines["debuggable"])
        self.assertIn("API 26", lines["attach"])
        self.assertIn("an x86_64 device (an x86 emulator image?): only ARM recorders ship", lines["attach"])
        self.assertIn("ARM64 emulator", lines["attach"])
        self.assertIn("phone-9 (unauthorized)", lines["devices"])
        self.assertIn("launcher", result.stdout.splitlines()[-1])
        missing = self.doctor("--package", "com.example.absent")
        self.assertTrue(self.lines(missing)["installed"].startswith("FAIL"))

    def test_no_adb_no_devices_and_an_allow_list(self):
        listing = self.tmp / "serials.txt"
        listing.write_text("phone-one\n")
        result = self.doctor(LAB_ADB=str(self.tmp / "no-adb"))
        self.assertEqual(result.returncode, 1)
        self.assertTrue(self.lines(result)["adb"].startswith("FAIL"))
        self.assertIn("set ADB or ANDROID_HOME", self.lines(result)["adb"])
        result = self.doctor(FAKE_DEVICES="", ANDROID_SERIAL="")
        self.assertTrue(self.lines(result)["devices"].startswith("FAIL  devices: none ready"))
        self.assertTrue(self.lines(result)["serial"].startswith("FAIL"))
        result = self.doctor(ANDROID_SERIAL="phone-two", FAKE_DEVICES="phone-two", WITNESS_SERIALS=str(listing))
        self.assertTrue(self.lines(result)["allow-list"].startswith("FAIL"), result.stdout)
        result = self.doctor(ANDROID_SERIAL="phone-one", FAKE_DEVICES="phone-one", WITNESS_SERIALS=str(listing))
        self.assertTrue(self.lines(result)["allow-list"].startswith("ok"), result.stdout)

    def test_home_not_writable_and_a_bad_lead(self):
        locked = self.tmp / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        self.addCleanup(locked.chmod, 0o700)
        result = self.doctor(WITNESS_FIELD="", WITNESS_HOME=str(locked / "home"))
        self.assertTrue(self.lines(result)["home"].startswith("FAIL"), result.stdout)
        self.assertEqual(result.returncode, 1)
        result = self.doctor(WITNESS_LEAD="a/b")
        self.assertIn("WITNESS_LEAD must be a plain name", self.lines(result)["home"])


class TapeUsage(unittest.TestCase):
    def test_witness_tape_without_a_run_dir(self):
        tape = [sys.executable, "-I", str(LAB / "tape.py")]
        for args, code in (([], 2), (["a", "b"], 2), ([str(LAB / "tests/no-such-run")], 2), (["--help"], 0)):
            done = subprocess.run(tape + args, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, code, args)
            self.assertIn("usage: witness-tape <run dir>", done.stdout + done.stderr)
            self.assertNotIn("Traceback", done.stderr)


class Prebuilt(unittest.TestCase):
    """witness doctor's check of the prebuilt recorder files against android/prebuilt.sha256."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="witness-prebuilt-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.w = load_witness_module()
        self.w.LAB, self.w.PREBUILT = self.tmp, self.tmp / "android/prebuilt.sha256"
        (self.tmp / "android/.local/attach").mkdir(parents=True)
        (self.tmp / "android/.local/attach/a.so").write_bytes(b"one")
        (self.tmp / "android/.local/attach/b.jar").write_bytes(b"two")

    def check(self):
        said = []
        self.w.prebuilt(lambda status, name, text, fix=None: said.append((status, name, text, fix)))
        self.assertEqual(len(said), 1)
        return said[0]

    def write_list(self, **contents):
        import hashlib
        self.w.PREBUILT.write_text("# a comment\n" + "".join(f"{hashlib.sha256(data).hexdigest()}  android/.local/attach/{name}\n"
                                                             for name, data in contents.items()))

    def test_the_list(self):
        status, name, text, fix = self.check()
        self.assertEqual((status, name), ("warn", "prebuilt"))
        self.assertIn("no SHA-256 list", text)
        self.write_list(**{"a.so": b"one", "b.jar": b"two"})
        self.assertEqual(self.check()[:3], ("ok", "prebuilt", "2 files match android/prebuilt.sha256"))
        self.write_list(**{"a.so": b"one", "b.jar": b"rebuilt", "c.so": b"three"})
        status, name, text, fix = self.check()
        self.assertEqual((status, text), ("warn", "differ from prebuilt.sha256: b.jar; missing: c.so"))
        self.assertIn("rebuild of your own", fix)

    def test_the_lists_format(self):
        self.w.PREBUILT.write_text("# x\n" + "0" * 64 + " *android/x.so\nnot a line\n")
        self.assertEqual(self.w.prebuilt_list(), {"android/x.so": "0" * 64})


class OwnCommands(Phone):
    """doctor, last and prune: always as `witness <command>`; the word alone only when the real launcher has no such verb."""

    def verbs_asked(self):
        return [call for call in self.calls("device.log") if call not in (["help", "commands"], ["--help"], ["--version"])]

    def test_alone_when_the_launcher_has_no_such_verb(self):
        # (a launcher with a catalog of its own, like agent-device's: it has a doctor, but no last or prune)
        catalog = dict(FAKE_COMMANDS="open,press,doctor,snapshot")
        result = self.witness("doctor", **catalog)
        self.assertEqual((result.stdout, result.returncode), ("fake doctor: ok\n", 0), "the launcher's own doctor")
        self.assertEqual(self.verbs_asked(), [["doctor"]])
        result = self.witness("witness", "doctor", **catalog)
        self.assertTrue(result.stdout.splitlines()[-1].startswith("doctor: "), result.stdout)
        result = self.witness("last", **catalog)
        self.assertEqual((result.returncode, result.stderr), (1, "[tape] no step yet\n"))
        old = self.field / self.env["WITNESS_LEAD"] / "runs/20261101-000000-press"
        old.mkdir(parents=True)
        result = self.witness("prune", "--keep", "0", "--list", **catalog)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("would delete 1", result.stdout)
        self.assertIn(str(old), result.stdout)
        self.assertTrue(old.exists(), "a dry run")
        self.assertIn("would delete 1", self.witness("witness", "prune", "--keep", "0", **catalog).stdout)
        self.assertEqual(self.verbs_asked(), [["doctor"]], "last and prune never reached the launcher")

    def test_a_launcher_that_has_the_verb_keeps_it(self):
        result = self.witness("last", FAKE_COMMANDS="open,last")
        self.assertEqual((result.stdout, result.returncode), ("fake last: ok\n", 0))
        self.assertEqual(self.witness("witness", "last", FAKE_COMMANDS="open,last").returncode, 1, "the prefix is always the witness's")
        # (no catalog: its --help is searched for the word; the fake's says only "fake : ok")
        self.assertEqual(self.witness("last").returncode, 1)
        self.assertEqual(self.witness("last", FAKE_STDOUT="usage: last, first").stdout, "usage: last, first\n", "named in --help")
        # (not the first argument: the launcher's)
        self.assertEqual(self.witness("--json", "last").stdout, "fake last: ok\n")

    def test_help(self):
        """`witness witness help` (or --help, or `witness witness` alone) is always the witness's; `witness --help` and
        `witness help ...` are the real launcher's when one is set; without one, --help, -h or nothing at all is ours."""
        ours = self.witness("witness", "help")
        self.assertEqual(ours.returncode, 0)
        self.assertTrue(ours.stdout.startswith("witness: an agent-device launcher"), ours.stdout)
        for word in ("doctor", "last", "prune", "legend", "AGENT_DEVICE_REAL", "WITNESS_LABEL", "WITNESS_WAIT", "README.md"):
            self.assertIn(word, ours.stdout)
        for args in (["witness", "--help"], ["witness"], ["witness", "last", "-h"]):
            self.assertEqual(self.witness(*args).stdout, ours.stdout, args)
        self.assertPassedThrough(self.witness("--help"), "--help")
        self.assertPassedThrough(self.witness("help", "commands"), "help", "commands")
        for args in (["--help"], ["-h"], []):
            result = self.witness(*args, AGENT_DEVICE_REAL="")
            self.assertEqual((result.returncode, result.stdout), (0, ours.stdout), args)
        unknown = self.witness("witness", "bogus")
        self.assertEqual(unknown.returncode, 2)
        self.assertTrue(unknown.stderr.startswith("[tape] error: no witness command 'bogus'"), unknown.stderr)
        self.assertNotIn(["witness", "bogus"], self.calls("device.log"), "not passed to the launcher")

    def test_legend(self):
        legend = (LAB / "LEGEND.txt").read_text()
        result = self.witness("witness", "legend")
        self.assertEqual((result.returncode, result.stdout), (0, legend))
        self.assertEqual(self.witness("legend", FAKE_COMMANDS="open,press").stdout, legend, "alone: the launcher has no legend")
        self.assertEqual(self.witness("legend", AGENT_DEVICE_REAL="").stdout, legend)

    def test_prune_by_label(self):
        old = self.field / "other/runs/20261101-000000-press"
        old.mkdir(parents=True)
        for option in ("--label", "--lead"):
            result = self.witness("witness", "prune", option, "other", "--keep", "0", "--list")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(old), result.stdout, option)
        self.assertTrue(old.exists(), "a dry run")

    def test_no_launcher_set(self):
        result = self.witness("last", AGENT_DEVICE_REAL="")
        self.assertEqual((result.returncode, result.stderr), (1, "[tape] no step yet\n"))
        self.assertEqual(self.witness("snapshot", AGENT_DEVICE_REAL="").returncode, 127)


if __name__ == "__main__":
    unittest.main()
