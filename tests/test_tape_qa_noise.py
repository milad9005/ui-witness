"""The QA summary (TAPE_QA=1) leaves late content and short main-thread gaps to the tape, unless they matter to the step.

Late content is told when the screen the action opened was still (mostly) empty QA_EMPTY after it, or when what came
late is an error; a spell without frames is told from QA_FREEZE_TOLD. "never settled" is told only for a swing that turns
back again and again, not for a pull one way and back once under the finger. The tape body keeps every one of these facts.
Synthetic ledgers only. Run from the repository: python3 -I -m unittest tests.test_tape_qa_noise
"""
import math
import unittest

from tests import test_tape_qa_review as base

Ledger, layer, screen, banner = base.Ledger, base.layer, base.screen, base.banner


def text(identifier, parent, y, words, depth=4):
    return layer(identifier, "android.widget.TextView", parent, depth, x=20, y=y, w=300, h=20, txt=words, font="16 regular", tc="172236")


def rows(first, parent, top, *words):
    return [text(first + k, parent, top + 40 * k, said) for k, said in enumerate(words)]


class LateContent(base.Summary):

    def tab(self, picture_at, list_at=606, error_at=None):
        """A tap on a tab: its screen comes at once with a title and rows (or only a frame, the rows coming at list_at);
        a picture loads into it at picture_at; an error banner may come at error_at."""
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.tap(act)
        holder = layer(10, "feed", 3, 3, y=130, h=560, bg="ffffff", op=1)
        avatar = layer(20, "avatar", 10, 4, x=300, y=140, w=40, h=40)
        listed = rows(11, 10, 200, "Morning walk", "Lunch notes", "Weekly plan", "Garden list")
        if list_at == 606:
            led.tick(606, new=[holder, text(19, 10, 140, "Notes"), avatar] + listed)
        else:
            led.tick(606, new=[holder, avatar])
            led.tick(list_at, new=[text(19, 10, 140, "Notes")] + listed)
        if picture_at is not None:
            led.tick(picture_at, ch={20: {"img": "80x80#5a3c"}})
        if error_at is not None:
            led.tick(error_at, new=[banner(30, parent=10, y=640, text="Something went wrong")])
        led.perf(act + 3)
        return self.summary(led)

    def test_a_picture_late_on_a_screen_that_came_in_time_is_left_to_the_tape(self):
        lines, tape = self.tab(picture_at=690)                         # 1500 ms: 1 of 6 texts and pictures
        self.assertNever(lines, "late")
        self.assertIn("avatar image set @5 (80x80 px)", tape)            # (the tape still has the picture coming)

    def test_rows_on_a_screen_still_empty_after_a_second_are_told(self):
        lines, _ = self.tab(picture_at=None, list_at=690)               # the screen stood empty for 1.5 s
        self.assertSays(lines, "content arrived late", '"Morning walk"', "at 1500 ms")

    def test_rows_that_came_before_a_second_are_left_to_the_tape(self):
        lines, tape = self.tab(picture_at=None, list_at=648)            # 800 ms: late, but the screen was not empty long
        self.assertNever(lines, "late")
        self.assertIn('"Morning walk"', tape)

    def test_a_late_error_is_told_whatever_came_before_it(self):
        lines, _ = self.tab(picture_at=None, error_at=660)              # 1000 ms
        self.assertSays(lines, "content arrived late", "Something went wrong", "at 1000 ms")

    def test_what_replaced_a_screen_that_went_is_told(self):
        # a viewer shows one item, closes it at 5.5 s and shows the next one: what the final screen shows came late
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.tap(act)
        led.tick(614, new=[layer(40, "viewer", 3, 3, y=0, h=740, o=9, bg="000000", op=1), text(41, 40, 600, "First item", depth=4)])
        led.tick(930, gone=[41])
        led.tick(940, new=[text(42, 40, 600, "Second item", depth=4)])
        led.perf(act + 7)
        lines, _ = self.summary(led)
        self.assertSays(lines, "content arrived late", '"Second item"')

    def test_a_late_first_change_is_still_told(self):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.tap(act)
        led.tick(660, ch={4: {"txt": "Inbox (2)"}})                    # nothing at all for 1 s
        led.perf(act + 3)
        lines, _ = self.summary(led)
        self.assertSays(lines, "the app's first change came only 1000 ms after the action")


class MainThread(base.Summary):

    def gap(self, frames):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.tap(act)
        led.tick(602, new=[banner(10, y=300)])
        led.tick(603, ch={10: {"y": 310}})
        led.stall(led.t(603), led.t(603 + frames))
        led.tick(603 + frames, ch={10: {"y": 320}})
        led.perf(act + 3)
        return self.summary(led)

    def test_a_gap_under_the_threshold_is_left_to_the_tape(self):
        for frames in (16, 24, 36, 41):                                  # 267, 400, 600 and 683 ms
            lines, tape = self.gap(frames)
            self.assertNever(lines, "main thread")
            self.assertIn("Main thread did not run", tape)

    def test_a_frozen_frame_is_told(self):
        lines, _ = self.gap(45)                                          # 750 ms
        self.assertSays(lines, "the main thread ran no frame for 750 ms from 50 ms")
        self.assertNever(lines, "hitch")


class NeverSettled(base.Summary):
    """From a field run: a bottom sheet pulled down and back up under a slow finger, in steps with small steps back
    between them (that the loop finder counts as reversals), then let go: it drops back shut and rests."""

    def pull(self, swing):
        led = Ledger()
        led.tick(0, new=screen())
        act = led.t(600)
        led.event(act, "action", what="gesture")
        led.tap(act, x=180, y=150, to=[180, 400], held=7.0)
        title = layer(10, "sheetTitle", 3, 3, x=20, y=100, w=200, h=20, txt="Your notes", font="16 regular", tc="172236")
        led.tick(602, new=[title])
        frame, y = 602, 100.0
        if swing:   # an element the app keeps swinging up and down, about 60 pt every 600 ms (unevenly), to the end
            while frame < 1100:
                frame += 2
                y = 130 - (30 + 6 * math.sin((frame - 602) / 37)) * math.cos(2 * math.pi * (frame - 602) / 36)
                led.tick(frame, ch={10: {"y": round(y, 1)}})
        else:       # down 200 pt and up 100 pt in steps of +6 +5 +5 -1.5 (the other way round on the way up), all within
                    # one burst; let go, it drops back down where the pull ended and rests there
            for steps, sign in ((14, 1), (7, -1)):
                for _ in range(steps):
                    for step in (6, 5, 5, -1.5):
                        frame += 2
                        y += sign * step
                        led.tick(frame, ch={10: {"y": round(y, 1)}})
            for y in (240, 280, 296, 302, 303.4):
                frame += 2
                led.tick(frame, ch={10: {"y": y}})
            led.tick(frame + 8, ch={10: {"y": 303.1}})   # (a fraction of a point at the last frame: at rest)
        led.perf(led.t(frame) + 1)
        return self.summary(led)

    def test_a_pull_down_and_back_up_that_came_to_rest_is_not_a_swing(self):
        lines, tape = self.pull(swing=False)
        self.assertNever(lines, "never settled")
        self.assertIn("keeps changing back and forth", tape)                  # (the tape body is unchanged)

    def test_a_swing_to_the_end_is_still_told(self):
        lines, _ = self.pull(swing=True)
        self.assertSays(lines, "sheetTitle", "never settled", "moving back and forth (y by about")


if __name__ == "__main__":
    unittest.main()
