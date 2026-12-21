"""The QA summary (TAPE_QA=1) on small synthetic ledgers: the findings of the review of 2026-12-13 (tape.py side).

Each test writes a ledger in a temporary folder, runs tape.py on it as session.py and bin/witness do, and checks the
summary's lines. Run from the repository: python3 -I -m unittest tests.test_tape_qa_review
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
T0 = 1000.0
FPS = 60


def layer(identifier, name, parent=None, depth=0, x=0, y=0, w=360, h=740, a=1, o=0, v=1, **more):
    box = {"id": identifier, "name": name, "depth": depth, "x": x, "y": y, "w": w, "h": h, "a": a, "s": 1, "r": 0, "o": o, "v": v}
    if parent is not None:
        box["parent"] = parent
    box.update(more)
    return box


def screen():
    """A plain Android screen: a window, its content, a home screen and its title."""
    return [layer(1, "com.android.internal.policy.DecorView", bg="fafafa"),
            layer(2, "content", 1, 1, h=692),
            layer(3, "home", 2, 2, h=692, bg="f2f4f9", op=1),
            layer(4, "android.widget.TextView", 3, 3, x=20, y=72, w=320, h=50, txt="Inbox", font="30 regular", tc="172236")]


def banner(identifier, parent=3, y=600, text="Payment failed", **more):
    return layer(identifier, "errorBanner", parent, 3, **dict(dict(x=20, y=y, w=320, h=40, o=5, bg="cc0000", op=1, txt=text, font="14 regular",
                                                                  tc="ffffff"), **more))


class Ledger:
    """Builds a ledger as the Android recorder writes it (frames at 60 Hz from T0)."""

    def __init__(self):
        self.rows = [{"hdr": {"v": 2, "platform": "android", "screen": [360, 740], "scale": 2, "fps": FPS, "t0": T0, "wall": 1.79e9}}]

    @staticmethod
    def t(frame):
        return T0 + frame / FPS

    def tick(self, frame, new=None, ch=None, gone=None, key=False, t=None):
        row = {"f": frame, "t": self.t(frame) if t is None else t}
        if key:
            row["key"] = 1
        if new:
            row["new"] = new
        if ch:
            row["ch"] = {str(identifier): change for identifier, change in ch.items()}
        if gone:
            row["gone"] = gone
        self.rows.append(row)

    def event(self, t, kind, **more):
        self.rows.append({"ev": dict(more, kind=kind, t=t)})

    def tap(self, t, x=180, y=400, to=None, held=0.05):
        self.event(t, "touch", phase="down", at=[x, y])
        self.event(t + held, "touch", phase="up", at=to or [x, y])

    def stall(self, begin, end):
        self.rows.append({"stall": {"from": begin, "to": end, "ms": (end - begin) * 1000}})

    def perf(self, t):
        self.rows.append({"perf": {"t": t, "elements": 5, "frames": 0, "rested": 60}})


class Summary(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tape-qa-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def summary(self, ledger, action_txt=None, truth=None, before_t=None, pictures=None):
        """The summary's lines, and the tape written beside them."""
        run = self.tmp / f"run{len(list(self.tmp.iterdir()))}"
        run.mkdir()
        (run / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in ledger.rows))
        if action_txt:
            (run / "action.txt").write_text(action_txt + "\n")
        if truth:
            (run / "truth.json").write_text(json.dumps(truth))
        if before_t is not None:
            (run / "before.t").write_text(f"{before_t:.4f}\n")
        if pictures:
            for name, picture in pictures.items():
                picture.save(run / name)
        env = {"TAPE_QA": "1", "PATH": "/usr/bin:/bin"}
        done = subprocess.run([sys.executable, "-I", str(LAB / "tape.py"), str(run)], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("no QA summary", done.stderr)
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        self.assertTrue(lines)
        for line in lines:
            self.assertLessEqual(len(line), 160, line)
        return lines, (run / "tape.txt").read_text()

    def assertSays(self, lines, *words):
        self.assertTrue(any(all(word in line for word in words) for line in lines), f"no line with {words}: {lines}")

    def assertNever(self, lines, *words):
        self.assertFalse(any(all(word in line for word in words) for line in lines), f"a line with {words}: {lines}")


class Keyframe(Summary):
    """#1: a keyframe ("key": 1) is the state at the marker, never a change."""

    def test_no_op_back_after_a_keyframe_has_no_visible_effect(self):
        for lead in (0.008, 0.040):
            led = Ledger()
            act = led.t(600) + 0.004
            led.tick(600, new=screen(), key=True, t=act - lead)  # the recorder stamps it with the last refresh
            led.event(act, "action", what="back")
            for k in range(1, 4):
                led.perf(act + k)
            lines, tape = self.summary(led, action_txt="back")
            self.assertEqual(len(lines), 1, lines)
            self.assertSays(lines, "no visible effect")
            self.assertIn("No layer of the app changed after the action.", tape)
            self.assertIn('Before: the screen showed text "Inbox"', tape)

    def test_dialog_already_showing_is_not_told_as_shown_and_gone(self):
        # from a field run: the dialog in the "before" picture closes 450 ms after the marker
        dialog = [layer(50, "com.android.internal.policy.DecorView", None, 0, x=25, y=267, w=310, h=157, o=1, bg="ffffff"),
                  layer(51, "alertTitle", 50, 1, x=49, y=290, w=260, h=30, txt="Delete item?", font="20 medium", tc="212121"),
                  layer(52, "button2", 50, 1, x=170, y=370, w=70, h=40, txt="Cancel", font="14 medium", tc="009688")]
        led = Ledger()
        act = led.t(600) + 0.008
        led.tick(600, new=screen() + dialog, key=True)
        led.event(act, "action", what="press @e7")
        led.tick(627, gone=[50, 51, 52])
        for k in range(1, 3):
            led.perf(act + k)
        lines, tape = self.summary(led, action_txt="press @e7")
        self.assertNever(lines, "appeared")
        self.assertNever(lines, "Delete item?")
        self.assertNotIn("appears @", tape)

    def test_slow_back_after_a_keyframe_is_late_from_the_marker(self):
        led = Ledger()
        act = led.t(600) + 0.004
        led.tick(600, new=screen(), key=True, t=act - 0.010)
        led.event(act, "action", what="back")
        led.tick(720, new=[layer(40, "detail", 2, 2, h=692, o=3, bg="ffffff", op=1),
                           layer(41, "android.widget.TextView", 40, 3, x=20, y=72, w=320, h=50, txt="Order #1182", font="30 regular", tc="172236")])
        for k in range(3, 5):
            led.perf(act + k)
        lines, _ = self.summary(led, action_txt="back")
        self.assertSays(lines, "first change came only 1996 ms after the driver's marker")
        self.assertNever(lines, "content arrived late")

    def test_changes_before_the_keyframe_name_a_loop_running_before_the_action(self):
        # session.py fetches from a few seconds before the marker: changes to elements not yet listed, then the keyframe
        dot = layer(9, "liveDot", 3, 3, x=300, y=80, w=24, h=24, o=7, bg="00aa55")
        pulse = lambda frame: round(0.6 + 0.4 * math.sin(2 * math.pi * frame / 60), 3)
        led = Ledger()
        marker = 870
        for frame in range(marker - 240, marker + 240):
            if frame == marker:
                led.tick(frame - 1, new=screen() + [dict(dot, a=pulse(frame - 1))], key=True)
                led.event(led.t(frame - 1) + 0.006, "action", what="press 180 400")
            led.tick(frame, ch={9: {"a": pulse(frame)}})
            if frame == marker + 30:
                led.tap(led.t(frame) + 0.003)
        lines, _ = self.summary(led, action_txt="press 180 400")
        self.assertSays(lines, "no visible effect")

    def test_keyframe_is_the_state_at_the_marker(self):
        # a line lost to a tear left an element in the ledger that the keyframe no longer lists: it is gone by then
        led = Ledger()
        led.tick(0, new=screen() + [banner(10)])
        act = led.t(600) + 0.008
        led.tick(600, new=screen(), key=True)
        led.event(act, "action", what="press 180 400")
        led.tap(act + 0.3)
        led.tick(625, ch={4: {"txt": "Inbox (1)"}})
        led.perf(act + 2)
        lines, tape = self.summary(led, action_txt="press 180 400")
        self.assertNotIn("Payment failed", tape.split("Screen now")[1])
        self.assertNever(lines, "Payment failed")


class MidLife(Summary):
    """A ledger fetched from a few seconds before the marker begins mid-life: it names holders it never lists (created
    before the history began), some of them gone before the keyframe. Every walk up the tree ends there."""

    def history(self):
        led = Ledger()
        # (no "new" for 50, 51 or 52: they were made before the history begins)
        led.tick(560, ch={50: {"a": 0.7}, 4: {"tc": "172237"}})
        led.tick(561, new=[layer(60, "SemanticsNode", 50, 4, x=20, y=300, w=200, h=40, txt="Old toast", font="14 regular", tc="000000"),
                           layer(63, "android.view.View", 52, 4, x=20, y=400, w=200, h=40, bg="dddddd")])
        led.tick(562, ch={60: {"x": 22, "v": 0.5}, 50: {"a": 0.3}, 63: {"y": 402}})
        led.tick(570, gone=[60, 63, 50, 52])                        # the children and their unlisted holders go before the keyframe
        led.tick(575, new=[layer(61, "SemanticsNode", 51, 4, x=20, y=200, w=320, h=40, txt="Hello", font="16 regular", tc="172236")])
        act = led.t(600) + 0.008
        led.tick(600, new=screen() + [layer(61, "SemanticsNode", 51, 4, x=20, y=200, w=320, h=40, txt="Hello", font="16 regular", tc="172236")],
                 key=True)
        led.event(act, "action", what="press 180 400")
        led.tap(act + 0.3)
        return led, act

    def test_children_of_holders_the_history_never_listed(self):
        led, act = self.history()
        led.tick(620, ch={61: {"txt": "Hello there", "y": 210}})       # a child of an unlisted holder changes after the action
        led.tick(622, new=[layer(62, "SemanticsNode", 51, 4, x=20, y=500, w=320, h=40, txt="Saved", font="14 regular", tc="ffffff",
                                 bg="333333")])
        led.tick(652, gone=[62])
        led.tick(653, ch={61: {"x": 40}})
        led.perf(act + 3)
        lines, tape = self.summary(led, action_txt="press 180 400")   # (before the fix: "recording unusable: 51", a KeyError)
        self.assertNever(lines, "recording unusable")
        self.assertNever(lines, "Old toast")
        self.assertIn('"Saved" appears @', tape)
        self.assertIn('"Hello there"', tape)
        run = sorted(self.tmp.iterdir())[-1]
        done = subprocess.run([sys.executable, "-I", str(LAB / "tape.py"), str(run)], capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin"}, timeout=120)  # (the plain tape too)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_a_ledger_without_frames(self):
        led = Ledger()
        led.event(Ledger.t(600), "action", what="press 180 400")
        led.perf(Ledger.t(700))
        run = self.tmp / "empty"
        run.mkdir()
        (run / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in led.rows))
        done = subprocess.run([sys.executable, "-I", str(LAB / "tape.py"), str(run)], capture_output=True, text=True,
                              env={"TAPE_QA": "1", "PATH": "/usr/bin:/bin"}, timeout=120)
        self.assertEqual(done.stdout.strip(), "recording unusable: the recorder wrote no frame of the app (attach the recorder, then repeat the step)")
        self.assertNotIn("Traceback", done.stderr)

    def test_a_quiet_step_after_such_history(self):
        led, act = self.history()
        led.perf(act + 2)
        lines, _ = self.summary(led, action_txt="press 180 400")
        self.assertSays(lines, "no visible effect")


class Untouched(Summary):
    """#3: an action the app received no touch for is timed from the driver's marker."""

    def test_short_pressed_colour_without_a_recorded_touch_is_no_flicker(self):
        dialog = [layer(50, "content", None, 0, x=25, y=267, w=310, h=157, o=1, bg="ffffff", op=1),
                  layer(51, "android.widget.TextView", 50, 1, x=49, y=290, w=260, h=30, txt="Delete item?", font="20 medium", tc="212121"),
                  layer(52, "button2", 50, 1, x=170, y=370, w=70, h=40, o=1, bg="ffffff", txt="CANCEL", font="14 medium", tc="009688")]
        led = Ledger()
        led.tick(0, new=screen() + dialog)
        act = led.t(600)
        led.event(act, "action", what="press @e7")
        led.tick(619, ch={52: {"bg": "d9d9d9"}})
        led.tick(625, ch={52: {"bg": "ffffff"}})
        led.tick(640, gone=[50, 51, 52])
        for k in range(2, 4):
            led.perf(act + k)
        lines, _ = self.summary(led, action_txt="press @e7")
        self.assertNever(lines, "flickered")

    def test_content_after_an_untouched_action_is_late_from_the_first_change(self):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.event(act, "action", what="back")
        led.tick(627, ch={3: {"bg": "e0e0e0"}})           # the app answers 450 ms after the marker (the driver's delay)
        led.tick(660, new=[banner(10, y=300)])            # 1000 ms after the marker: 550 ms after its first change
        led.perf(act + 3)
        lines, _ = self.summary(led, action_txt="back")
        self.assertSays(lines, "arrived late", "Payment failed", "after the app's first change")
        led = Ledger()
        led.tick(0, new=screen())
        led.event(act, "action", what="back")
        led.tick(627, ch={3: {"bg": "e0e0e0"}})
        led.tick(650, new=[banner(10, y=300)])            # 383 ms after its first change: not late
        led.perf(act + 3)
        lines, _ = self.summary(led, action_txt="back")
        self.assertNever(lines, "late")
        self.assertNever(lines, "first change came only")


    def test_a_key_the_app_received_is_the_action(self):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.event(act, "action", what="back")
        led.event(act + 0.45, "key", phase="down", key="back")
        led.event(act + 0.50, "key", phase="up", key="back")
        led.tick(633, ch={3: {"bg": "e0e0e0"}})            # 100 ms after the key
        led.tick(690, new=[banner(10, y=300)])              # 1050 ms after the key
        led.perf(act + 3)
        lines, tape = self.summary(led, action_txt="back")
        self.assertIn('Action: the key "back", as the app received it, 450 ms after the driver announced it ("back")', tape)
        self.assertSays(lines, "content arrived late", "Payment failed", "at 1050 ms")
        self.assertNever(lines, "driver's marker")


    def test_key_events_do_not_hide_no_visible_effect(self):
        for key, what in (("back", "back"), ("text", "type hi"), ("enter", "press enter")):
            led = Ledger()
            led.tick(0, new=screen())
            act = led.t(600)
            led.event(act, "action", what=what)
            for n in range(2):
                led.event(act + 0.4 + 0.1 * n, "key", phase="down", key=key)
                led.event(act + 0.45 + 0.1 * n, "key", phase="up", key=key)
            led.event(act + 0.7, "key", phase="cancel", key=key)
            led.perf(act + 2)
            lines, tape = self.summary(led, action_txt=what)
            self.assertEqual(len(lines), 1, lines)
            self.assertSays(lines, "no visible effect", "1600 ms observed")
            self.assertNotIn("Event ", tape)


class Scroll(Summary):
    """#4: only content that moved with a scroll or a drag passed through the view."""

    @staticmethod
    def scene():
        return screen() + [layer(5, "list", 3, 3, y=130, h=560, o=2)] + [
            layer(20 + n, "android.widget.TextView", 5, 4, x=20, y=140 + 60 * n, w=320, h=40, o=n, txt=text, font="16 regular", tc="172236")
            for n, text in enumerate(("Alice", "Bob", "Carol"))]

    def test_a_scroll_nudge_does_not_hide_a_banner_that_jumped_away(self):
        led = Ledger()
        led.tick(0, new=self.scene())
        led.tap(led.t(600))
        led.tick(610, new=[banner(10, 5)])
        led.tick(620, ch={5: {"oy": 2}, 20: {"y": 138}, 21: {"y": 198}, 22: {"y": 258}, 10: {"y": 598}})
        led.tick(640, ch={10: {"x": -400}})
        for k in range(1, 3):
            led.perf(led.t(640) + k)
        lines, _ = self.summary(led)
        self.assertSays(lines, "Payment failed", "appeared")

    def test_a_banner_outside_the_list_is_not_carried_by_a_swipe(self):
        led = Ledger()
        led.tick(0, new=self.scene())
        led.tap(led.t(600), 180, 600, to=[180, 300], held=0.2)
        led.tick(630, new=[banner(10, 3)])
        led.tick(654, ch={10: {"y": -60}})
        for k in range(1, 3):
            led.perf(led.t(654) + k)
        lines, _ = self.summary(led)
        self.assertSays(lines, "Payment failed", "appeared")

    def test_rows_scrolled_through_by_a_swipe_are_still_not_told(self):
        led = Ledger()
        led.tick(0, new=self.scene())
        led.tap(led.t(600), 180, 600, to=[180, 300], held=0.2)
        led.tick(612, new=[layer(30, "android.widget.TextView", 5, 4, x=20, y=700, w=320, h=40, o=4, txt="Dave", font="16 regular", tc="172236")])
        for step in range(1, 40):
            led.tick(612 + step, ch={5: {"oy": 25 * step}, **{n: {"y": base - 25 * step} for n, base in ((20, 140), (21, 200), (22, 260), (30, 700))}})
        for k in range(1, 3):
            led.perf(led.t(652) + k)
        lines, _ = self.summary(led)
        self.assertNever(lines, "Dave")


class Remount(Summary):
    """#5: content remade under new ids after a blank is a blank, not late content."""

    def test_a_banner_remade_after_a_blank_vanished_and_came_back(self):
        for gap in (1, 2):
            led = Ledger()
            led.tick(0, new=screen())
            led.tap(led.t(600))
            led.tick(610, new=[banner(10)])
            led.tick(640, gone=[10])
            led.tick(640 + gap, new=[banner(11)])
            for k in range(1, 3):
                led.perf(led.t(640) + k)
            lines, _ = self.summary(led)
            self.assertNever(lines, "late")
            self.assertSays(lines, "Payment failed", "vanished and came back", f"gone {round(gap * 1000 / 60)} ms")

    def test_rows_refreshed_after_a_blank_vanished_and_came_back(self):
        row = lambda identifier, n, text: layer(identifier, "android.widget.TextView", 3, 3, x=20, y=140 + 60 * n, w=320, h=40, o=n + 1,
                                                txt=text, font="16 regular", tc="172236")
        names = ("Alice", "Bob", "Carol")
        for gap in (0, 1, 2):
            led = Ledger()
            led.tick(0, new=screen() + [row(20 + n, n, text) for n, text in enumerate(names)])
            led.tap(led.t(600))
            led.tick(601, ch={4: {"txt": "Inbox (3)"}})
            led.tick(660, gone=[20, 21, 22])
            led.tick(660 + gap, new=[row(30 + n, n, text) for n, text in enumerate(names)])
            for k in range(1, 3):
                led.perf(led.t(662) + k)
            lines, _ = self.summary(led)
            self.assertNever(lines, "late")
            if gap:
                self.assertSays(lines, "Alice", "vanished and came back")
            else:
                self.assertEqual(lines, ["nothing a screenshot would miss"])


class RecorderError(Summary):
    """#6: a recorder that failed says so."""

    def test_recorder_error_after_the_tap(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.event(led.t(601), "recorder_error", where="sample", error="IllegalStateException: not attached")
        lines, _ = self.summary(led)
        self.assertSays(lines, "recording is partial", "17 ms after the action", "sample")
        self.assertNever(lines, "nothing a screenshot would miss")
        self.assertNever(lines, "no visible effect")


    def test_recorder_that_stopped(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.event(led.t(500), "recorder_error", where="compose", error="NoSuchMethodError: x")
        led.tap(led.t(600))
        led.event(led.t(603), "recorder_error", where="sample", error="IllegalStateException: y", stopped=1)
        lines, _ = self.summary(led)
        self.assertSays(lines, "the recorder stopped 50 ms after the action", "nothing later was recorded")
        self.assertEqual(len(lines), 1, lines)


class Away(Summary):
    """#8: no freeze, nor late content, while the app was not in front."""

    def test_stall_while_another_app_was_in_front(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.tick(602, ch={4: {"tc": "888888"}})
        led.event(led.t(604), "inactive")
        led.stall(led.t(604), led.t(784))
        led.event(led.t(784), "active")
        led.tick(784, ch={4: {"tc": "172236", "txt": "Inbox (1)"}})
        for k in range(4, 6):
            led.perf(led.t(600) + k)
        lines, _ = self.summary(led)
        self.assertNever(lines, "main thread")
        self.assertNever(lines, "late")
        self.assertSays(lines, "not in front", "67 ms")

    def test_a_freeze_in_front_is_still_told(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.tick(602, new=[banner(10, y=300)])
        led.tick(603, ch={10: {"y": 310}})
        led.stall(led.t(603), led.t(648))
        led.tick(648, ch={10: {"y": 320}})
        led.perf(led.t(600) + 3)
        lines, _ = self.summary(led)
        self.assertSays(lines, "the main thread ran no frame for 750 ms")


class Gestures(Summary):
    """#9: of a command with several gestures, the first one after the marker is the action."""

    def test_the_first_gesture_after_the_marker_is_the_action(self):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.event(act, "action", what="batch press 180 400 ; press 60 60")
        led.tap(act + 0.4)
        led.tick(630, new=[banner(10)])
        led.tick(660, gone=[10])
        led.tap(act + 1.9, 60, 60)
        for k in range(3, 5):
            led.perf(act + k)
        lines, tape = self.summary(led, action_txt="batch press 180 400 ; press 60 60")
        self.assertSays(lines, "Payment failed", "appeared")
        self.assertIn("Action: touch at 180,400", tape)


class Stale(Summary):
    """#10: a "before" picture taken before the layers last changed does not blame the action for that change."""

    def test_pixels_of_a_change_before_the_action_are_not_the_actions(self):
        from PIL import Image, ImageDraw
        before, final = Image.new("RGB", (720, 1480), (242, 244, 249)), Image.new("RGB", (720, 1480), (242, 244, 249))
        ImageDraw.Draw(before).rectangle((40, 1200, 680, 1280), fill=(255, 255, 255))   # the banner, still there when the picture was taken
        led = Ledger()
        led.tick(0, new=screen() + [banner(10, y=600, bg="ffffff")])
        taken = led.t(300)
        led.tick(400, gone=[10])                                                       # it goes before the action
        act = led.t(600)
        led.tap(act)
        for k in range(1, 3):
            led.perf(act + k)
        lines, tape = self.summary(led, before_t=taken, pictures={"before.png": before, "final.png": final})
        self.assertIn('the "before" picture was taken', tape)
        self.assertSays(lines, "no visible effect")
        self.assertNever(lines, "screenshots differ")


class CaptureEnd(Summary):
    """#12: "still changing" only when the recorder saw a change after the capture ended."""

    def test_capture_end_after_the_last_change(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.tick(606, ch={4: {"txt": "Inbox (1)"}})
        led.perf(led.t(606) + 0.2)
        lines, _ = self.summary(led, truth={"t1": led.t(606) + 0.08})
        self.assertNever(lines, "still changing")

    def test_a_change_after_the_capture_ended(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.tick(606, ch={4: {"txt": "Inbox (1)"}})
        led.tick(630, ch={4: {"y": 120}})
        led.perf(led.t(630) + 0.2)
        lines, _ = self.summary(led, truth={"t1": led.t(612)})
        self.assertSays(lines, "still changing when the capture ended")


class NoEffect(Summary):
    """#13: "no visible effect" says how long the recorder looked."""

    def test_the_observed_window_is_stated(self):
        led = Ledger()
        led.tick(0, new=screen())
        led.tap(led.t(600))
        led.perf(led.t(600) + 1.5)
        lines, _ = self.summary(led)
        self.assertEqual(lines, ["the action had no visible effect: nothing in the app changed in the 1500 ms observed after it"])


class Typing(Summary):
    """#21: in a type or fill step only the typed text and its echo are not told as late."""

    @staticmethod
    def form():
        return screen() + [layer(30, "email", 3, 3, x=20, y=200, w=320, h=48, txt="", font="16 regular", tc="172236"),
                           layer(31, "emailError", 3, 3, x=20, y=252, w=320, h=20, txt="", font="12 regular", tc="cc0000")]

    def test_a_late_validation_error_is_told(self):
        led = Ledger()
        led.tick(0, new=self.form())
        act = led.t(600)
        led.event(act, "action", what="fill @e3 bob@example")
        led.tap(act + 0.1, 180, 224)
        led.tick(620, ch={30: {"txt": "bob@example"}})
        led.tick(700, ch={31: {"txt": "Enter a valid email"}})
        led.perf(act + 3)
        lines, _ = self.summary(led, action_txt="fill @e3 bob@example")
        self.assertSays(lines, "arrived late", "Enter a valid email")
        self.assertNever(lines, "bob@example")

    def test_the_typed_text_is_no_late_content(self):
        led = Ledger()
        led.tick(0, new=self.form())
        act = led.t(600)
        led.event(act, "action", what="type hello")
        led.tap(act + 0.05, 180, 224)
        led.tick(650, ch={30: {"txt": "hello"}})
        led.perf(act + 3)
        lines, _ = self.summary(led, action_txt="type hello")
        self.assertNever(lines, "late")


if __name__ == "__main__":
    unittest.main()
