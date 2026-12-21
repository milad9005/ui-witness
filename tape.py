"""Turns a motion ledger (ledger.jsonl from the injected dylib) into the compact tape an agent reads.
Usage: python3 -I tape.py runs/<scene>
(TAPE_QA=1: writes tape.txt the same, but prints only a short summary of what a screenshot would miss: see qa_summary.)

Motion: one track per element that moved, faded, resized or reordered, written by the benchmark's
threshold-tape encoder. Layers that only ride along with a parent are folded into it.
Content: text, image, color, stroke and clipping changes are written with their actual values.
Time: every burst of change after the action is reported, so content that arrives late is kept;
endless animations are named once instead of filling the tape.
"""
import json
import os
import math
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
if str(LAB) not in sys.path:
    sys.path.append(str(LAB))  # (python3 -I tape.py leaves the script's own folder off the path)
import witness_encode as encoder  # noqa: E402  the threshold-tape encoder and its cohort form
# A value that creeps along a pixel at a time with rests between the steps (an ambient drift) is one
# slow row, not a row per step: at most this much travel in the 7 frames either side of a rest.
encoder.CREEP = (1.0, 1.0, 1.0, 1.0, 0.008, 0.008)

GEOMETRY = ("x", "y", "w", "h")
CONTENT = ("txt", "img", "bg", "se", "v", "r", "mir", "ox", "oy", "op", "surf", "sv", "d3", "st")
ALIASES = {"rd": "sv", "fx": "mir", "t3": "d3"}  # names used by the first iOS recorder
SCREEN_NOW = not __import__("os").environ.get("TAPE_NO_SCREEN")  # the "Screen now" section (TAPE_NO_SCREEN=1 leaves it out)
REST_FRAMES = 5       # resting frames kept before the first change and after the last
QUIET_SECONDS = 0.35  # a pause this long separates two bursts
MAX_BURSTS = 4
MAX_BURST_SECONDS = 4.0
LOOP_TURNS = 8        # this many reversals in one track is treated as a loop, not a transition
BEZIERS = {(0, 0, 1, 1): "linear", (0.42, 0, 1, 1): "ease-in", (0, 0, 0.58, 1): "ease-out",
           (0.42, 0, 0.58, 1): "ease-in-out", (0.25, 0.1, 0.25, 1): "ease(default)"}
FRAMEWORK = ("UI", "_UI", "CA", "RCT", "RNS", "RNC", "_Tt", "WK", "SwiftUI.", "UIKit.", "android.", "androidx.", "blur-region",
             "DecorView", "SemanticsNode", "AndroidComposeView", "AndroidViewsHandler", "com.android.", "com.google.android.material.")


COLOUR_KEYS = ("bg", "tc", "bc", "sc", "sf", "oc")
HEX = __import__("re").compile(r"^[0-9a-f]{6}([0-9a-f]{2})?$")


def unique_rows(rows, return_inverse=False, return_counts=False):
    """np.unique(rows, axis=0, ...) for colours (rows of three integers from 0 to 255), without NumPy's slow sort of
    rows: each row is packed into one integer, whose order is the rows' order. The same values (and dtype), order,
    inverse and counts. Anything else goes to np.unique itself."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 3 or len(rows) == 0 or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() > 255:
        return np.unique(rows, axis=0, return_inverse=return_inverse, return_counts=return_counts)
    wide = rows.astype(np.int64)
    found = np.unique((wide[:, 0] << 16) | (wide[:, 1] << 8) | wide[:, 2], return_inverse=return_inverse, return_counts=return_counts)
    keys = found[0] if isinstance(found, tuple) else found
    values = np.stack([keys >> 16, (keys >> 8) & 255, keys & 255], axis=1).astype(rows.dtype)
    return (values, *found[1:]) if isinstance(found, tuple) else values


def plain_colours(layer):
    """A colour the recorder could not turn into rrggbb[aa] (an older web recorder kept lab() or oklab() as written,
    cut short) is dropped rather than misread: the element keeps everything else it says."""
    for key in COLOUR_KEYS:
        value = layer.get(key)
        if isinstance(value, str) and value and not HEX.match(value.lower()):
            layer[key] = ""
        elif isinstance(value, str):
            layer[key] = value.lower()
    shadow = layer.get("sh")
    if isinstance(shadow, list) and shadow and isinstance(shadow[0], str) and not HEX.match(shadow[0].lower()[:6]):
        layer["sh"] = None


def stacking_key(box):
    """Where a web recorder says the element is painted (`pz`, its key through the stacking contexts it belongs to),
    compared as is: CSS paints by stacking context, so a fixed or z-indexed element deep inside the tree is painted
    over later siblings of its ancestors, which the `o` of each layer along the tree cannot say. None without it."""
    key = box.get("pz")
    return tuple(key) if isinstance(key, list) else None


def load(path):
    header, declared, ticks, stalls, events, perf = None, [], [], [], [], []
    for line in open(path):
        try:
            record = json.loads(line)
        except ValueError:
            continue  # a torn line must not make the whole ledger unreadable
        if not isinstance(record, dict):
            continue  # (nor a line that is no record at all)
        if "hdr" in record:
            if header is not None and any(event.get("kind") == "action" for event in events):
                # A page that loads a new document after the action starts its clock again: the report ends
                # where the new document began, instead of mixing two clocks.
                last = max([tick["t"] for tick in ticks] + [event["t"] for event in events if "t" in event], default=0)
                events.append({"kind": "reloaded", "t": last})
                break
            if header is not None:
                # (a new document before the action, a setup step that reloaded the page: only the last counts)
                declared, ticks, stalls, events, perf = [], [], [], [], []
            header = record["hdr"]
        elif "decl" in record:
            declared.append(record["decl"])
        elif "stall" in record:
            stalls.append(record["stall"])
        elif "ev" in record:
            events.append(record["ev"])
        elif "perf" in record:
            perf.append(record["perf"])
        elif "f" in record:
            for layer in list(record.get("new", [])) + list((record.get("ch") or {}).values()):
                if isinstance(layer, dict):
                    plain_colours(layer)
            ticks.append(record)
    if not isinstance(header, dict):
        raise SystemExit(f"{path}: the ledger has no header line (its start is missing): no tape can be made from it")
    return header, declared, ticks, stalls, events, perf


def listed_parent(layers, identifier):
    """The layer's parent, or None at the top of the tree or where the ledger never listed the parent (a ledger that
    begins mid-life, fetched from a little before the marker, can name a holder gone before its keyframe): a chain of
    holders ends there, as Ledger.ancestors does."""
    parent = layers.get(identifier, {}).get("parent")
    return parent if parent in layers else None


def changed_ids(tick):
    if tick.get("key"):
        return set()  # (a keyframe restates every element as it already was: state, never a change)
    return {int(key) for key in tick.get("ch", {})} | {layer["id"] for layer in tick.get("new", [])} | set(tick.get("gone", []))


def find_bursts(ticks, action, stalls, ignore):
    """Bursts of change at or after the action. A gap that is a main-thread stall does not split a burst."""
    # (A refresh stamp can lie up to a frame before the change read in it, hence the 20 ms; but a
    # sample that was READ before the action cannot hold anything the action did.)
    busy = [tick["t"] for tick in ticks if tick["t"] >= action - 0.02 and tick.get("now", action) >= action - 1e-6 and changed_ids(tick) - ignore]
    bursts = []
    for time in busy:
        stalled = bursts and any(stall["from"] <= bursts[-1][1] + 0.02 and stall["to"] >= time - 0.02 for stall in stalls)
        if bursts and (time - bursts[-1][1] <= QUIET_SECONDS or stalled) and time - bursts[-1][0] <= MAX_BURST_SECONDS:
            bursts[-1][1] = time
        else:
            bursts.append([time, time])
    return bursts


def informative(name):
    return not name.startswith(FRAMEWORK) and name not in ("Text", "Image")  # untagged Compose or SwiftUI text and picture nodes


def solid(box):
    """Hides what lies under it: a box painted whole, or a picture."""
    if box.get("op") or box.get("bl"):
        return True  # (`bl`: a region the runtime blurs: what lies under it cannot be read)
    picture = str(box.get("img") or "")
    if "#~" not in picture:
        return False  # where the recorder can read a bitmap it also says whether it is opaque (`op`)
    size = picture.split("#")[0].split("x")
    return len(size) == 2 and all(part.isdigit() for part in size) and min(int(size[0]), int(size[1])) >= 24


def plain_class(name):
    """A Swift class name as the runtime mangles it (`_TtCC7SwiftUI17HostingScrollView22PlatformGroupContainer`)
    read back as its nested type names (`HostingScrollView.PlatformGroupContainer`); other names as they are."""
    import re
    if not name.startswith("_Tt"):
        # a Java or Swift class with its package or module (androidx.compose.ui.platform.AndroidComposeView): the class
        last = name.rsplit(".", 1)[-1]
        return last if "." in name and last[:1].isupper() and re.fullmatch(r"[\w.$]+", name) else name
    rest, parts = name[3:].lstrip("GCVOSs_"), []
    while True:
        private = bool(re.match(r"P\d", rest))  # a private type's discriminator comes before its name
        counted = re.match(r"(\d+)", rest[1:] if private else rest)
        if not counted:
            break
        begin = len(counted.group(1)) + private
        size = int(counted.group(1))
        if len(rest) < begin + size:
            break
        if not private:
            parts.append(rest[begin:begin + size])
        rest = rest[begin + size:]
    parts = [part for part in parts if not part.startswith("$")]
    return ".".join(parts[1:] if len(parts) > 1 else parts) or name


def core(box):
    """The part of a cover that hides for sure, as left, top, right, bottom: an opaque box with rounded
    corners (`rad`) leaves its corners open, so it is taken in by 0.3 of the radius on every side."""
    inset = 0.3 * (box.get("rad") or 0)
    return box["x"] + inset, box["y"] + inset, box["x"] + box["w"] - inset, box["y"] + box["h"] - inset


def corner_radius(box):
    """The corner radius as drawn (no more than half the shorter side)."""
    return max(0.0, min(float(box.get("rad") or 0), box["w"] / 2, box["h"] / 2))


def in_rounded(left, top, right, bottom, rad, x, y, slack=0.0):
    """Whether a point lies inside a rectangle with rounded corners (to within `slack`)."""
    if not (left - slack <= x <= right + slack and top - slack <= y <= bottom + slack):
        return False
    cx = min(max(x, left + rad), right - rad)
    cy = min(max(y, top + rad), bottom - rad)
    return (x - cx) ** 2 + (y - cy) ** 2 <= (rad + slack) ** 2


def covers(cover, box, slack=0.05):
    """Whether the cover (an opaque box, its corners rounded by `rad`) contains the whole box (its own
    corners rounded by its `rad`). Both are convex: the box lies inside when the corners of its inner
    rectangle (taken in by its radius) lie inside the cover taken in by that same radius.
    (To the precision of the ledger by default: a strip of 0.2 units left open is not covered. To say
    that something has come INTO view the opposite care is due: `slack` 1 asks for a unit of it to show.)"""
    mine, theirs = corner_radius(box), corner_radius(cover)
    inner = (box["x"] + mine + slack, box["y"] + mine + slack, box["x"] + box["w"] - mine - slack, box["y"] + box["h"] - mine - slack)
    left, top, right, bottom = cover["x"] + mine, cover["y"] + mine, cover["x"] + cover["w"] - mine, cover["y"] + cover["h"] - mine
    if right < left or bottom < top:
        return False
    rest = max(0.0, min(theirs - mine, (right - left) / 2, (bottom - top) / 2))
    xs, ys = (inner[0], max(inner[0], inner[2])), (inner[1], max(inner[1], inner[3]))
    return all(in_rounded(left, top, right, bottom, rest, x, y, 1e-6) for x in xs for y in ys)


def overlap(cover, left, top, right, bottom):
    """The area of a rectangle that lies under the cover (its corners rounded by `rad`)."""
    c_left, c_top, c_right, c_bottom = cover["x"], cover["y"], cover["x"] + cover["w"], cover["y"] + cover["h"]
    x0, y0, x1, y1 = max(left, c_left), max(top, c_top), min(right, c_right), min(bottom, c_bottom)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = (x1 - x0) * (y1 - y0)
    rad = corner_radius(cover)
    if rad <= 0:
        return area
    for sx0, sx1, cx in ((c_left, c_left + rad, c_left + rad), (c_right - rad, c_right, c_right - rad)):
        for sy0, sy1, cy in ((c_top, c_top + rad, c_top + rad), (c_bottom - rad, c_bottom, c_bottom - rad)):
            a0, b0, a1, b1 = max(x0, sx0), max(y0, sy0), min(x1, sx1), min(y1, sy1)
            if a1 <= a0 or b1 <= b0:
                continue
            steps = 16
            xs = a0 + (np.arange(steps) + 0.5) * (a1 - a0) / steps
            ys = b0 + (np.arange(steps) + 0.5) * (b1 - b0) / steps
            outside = ((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2 > rad ** 2).mean()
            area -= outside * (a1 - a0) * (b1 - b0)
    return area


cover_overlap = overlap  # (for a scope that has an `overlap` of its own: qa_findings)


def flat_tiles(region, scale, left, top):
    """When a picture (or a drawing) is made of flat colour tiles in a grid, the grid as text: its column and
    row edges in points and each tile's colour (a crop that small blurs which tile is which). None otherwise."""
    if region.shape[0] < 12 or region.shape[1] < 12:
        return None
    data = region.astype(np.int16)

    def edges(along):
        jumps = np.abs(np.diff(data, axis=along)).max(axis=2) > 40
        share = jumps.mean(axis=1 - along) if along == 1 else jumps.mean(axis=1)
        found = []
        for index in np.nonzero(share > 0.4)[0] + 1:
            if found and index - found[-1][-1] <= 3:
                found[-1].append(index)
            else:
                found.append([index])
        return [int(round(sum(group) / len(group))) for group in found]
    columns, rows = edges(1), edges(0)
    xs, ys = [0] + columns + [data.shape[1]], [0] + rows + [data.shape[0]]
    if len(xs) - 1 < 2 and len(ys) - 1 < 2 or (len(xs) - 1) * (len(ys) - 1) > 64:
        return None
    if min(np.diff(xs)) < 6 or min(np.diff(ys)) < 6:
        return None
    grid = []
    for y0, y1 in zip(ys, ys[1:]):
        line = []
        for x0, x1 in zip(xs, xs[1:]):
            inner = data[y0 + (y1 - y0) // 4:y1 - (y1 - y0) // 4, x0 + (x1 - x0) // 4:x1 - (x1 - x0) // 4].reshape(-1, 3)
            colour = np.median(inner, axis=0)
            if (np.abs(inner - colour).max(axis=1) <= 24).mean() < 0.9:
                return None
            line.append("%02x%02x%02x" % tuple(int(v) for v in colour))
        grid.append(line)
    if len({colour for line in grid for colour in line}) < 2:
        return None
    at = lambda values, origin: ", ".join(f"{origin + value / scale:.0f}" for value in values[1:-1])
    return (f"drawn as flat tiles, {len(xs) - 1} across x {len(ys) - 1} down" + (f" (column edges at x {at(xs, left)}" if len(xs) > 2 else " (")
            + (f"; row edges at y {at(ys, top)})" if len(ys) > 2 else ")") + ", rows top to bottom, each left to right: "
            + " / ".join(" ".join(line) for line in grid))


def drawn_shape(region, ground, scale, left, top):
    """What a self-drawn shape looks like, from its pixels: its main colour (the commonest colour well apart from the
    ground), where that paint spans, which quarters of that span it fills (a ring with a gap, a pie), and the
    thickness of its strokes (the commonest length of a run of paint along rows and columns). None when nothing shows."""
    data = region.astype(np.int16)
    apart = np.abs(data - ground).max(axis=2) > 40
    if apart.sum() < 30:
        return None
    values, counts = unique_rows((data[apart] // 8) * 8, return_counts=True)
    main = values[int(np.argmax(counts))] + 4
    mask = np.abs(data - main).max(axis=2) <= 28
    if mask.sum() < 30:
        return None
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    quarters = {"top-left": (ys < cy) & (xs < cx), "top-right": (ys < cy) & (xs >= cx),
                "bottom-left": (ys >= cy) & (xs < cx), "bottom-right": (ys >= cy) & (xs >= cx)}
    share = {name: chosen.sum() for name, chosen in quarters.items()}
    most = max(share.values())
    empty = [name for name, count in share.items() if count < 0.15 * most]
    # (a thin stroke's area is about its length times its width, and its outline about twice its length)
    padded = np.pad(mask, 1)
    inner = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    outline = int(mask.sum() - inner.sum())
    stroke = 2 * mask.sum() / outline / scale if outline else None
    text = (f"its paint {'%02x%02x%02x' % tuple(int(v) for v in main)} spans {left + x0 / scale:.0f},{top + y0 / scale:.0f}-"
            f"{left + x1 / scale:.0f},{top + y1 / scale:.0f} ({(x1 - x0) / scale:.0f}x{(y1 - y0) / scale:.0f})")
    if empty and len(empty) < 4:
        text += ", leaving the " + " and ".join(empty) + " quarter" + ("s" if len(empty) > 1 else "") + " of that span empty"
    if stroke and stroke < 0.3 * min(x1 - x0, y1 - y0) / scale:
        text += f", drawn with strokes about {stroke:.0f} wide"
    return text + " (from the pixels)"


def spoken(text):
    """A short, plain form of a text, to name the unnamed element that shows it."""
    import re
    words = re.sub(r"[^\w ]+", " ", text, flags=re.UNICODE).split()
    short = " ".join(words)[:18].rstrip()
    return f'"{short}"' if short else None


class Ledger:
    def __init__(self, run):
        self.run = run
        self.header, self.declared, self.ticks, self.stalls, self.events, self.perf = load(run / "ledger.jsonl")
        self.fps = self.header["fps"]
        # A sample from the second thread is only what the screen showed if the main thread had handed
        # nothing new to the system since it last finished a turn: an animation declared in the very
        # turn that is blocked has not reached the screen, and the layers already hold its end values.
        # (Recorders written after this was found do not take such samples; older ledgers have them.)
        import bisect
        finished = sorted(tick["now"] for tick in self.ticks if not tick.get("off") and tick.get("now") is not None)
        handed = sorted(decl["at"] for decl in self.declared if decl.get("at") is not None)

        def ahead_of_the_screen(tick):
            read = tick.get("now", tick["t"])
            turn = bisect.bisect_right(finished, read)
            last = bisect.bisect_right(handed, read)
            return last > 0 and handed[last - 1] > (finished[turn - 1] if turn else float("-inf"))
        kept = [tick for tick in self.ticks if not (tick.get("off") and ahead_of_the_screen(tick))]
        self.off_dropped = len(self.ticks) - len(kept)
        self.ticks = kept
        # A keyframe ("key": 1, written just before an action's marker) is every element as the last sample left
        # it: the state at that moment, never a change (see changed_ids and build). It is the authority on what is
        # there: an element the ledger still holds that it does not list is gone by then (a line lost to a tear).
        # (A ledger fetched from a little before the marker begins with changes to elements it has not listed
        # yet: the keyframe lists them.)
        present = set()
        for tick in self.ticks:
            listed = {layer["id"] for layer in tick.get("new", [])}
            if tick.get("key"):
                if present - listed:
                    tick["gone"] = sorted(set(tick.get("gone", [])) | (present - listed))
                present = listed
            else:
                present = (present | listed) - set(tick.get("gone", []))
        # A text in a box of a unit or less is not drawn: a label for screen readers clipped to nothing (sr-only).
        # It is kept, fully transparent while so small, so that nothing lists it as on the screen.
        raw, zeroed = {}, set()

        def unseen(key, record):
            box = raw.get(key, {})
            tiny = bool(box.get("txt")) and box.get("w", 9) <= 1.5 and box.get("h", 9) <= 1.5
            if tiny and (box.get("a") or 0) > 0:
                record["a"] = 0
                zeroed.add(key)
            elif not tiny and key in zeroed:
                record["a"] = box.get("a", 1)
                zeroed.discard(key)
        for tick in self.ticks:
            for layer in tick.get("new", []):
                raw[str(layer["id"])] = dict(layer)
                unseen(str(layer["id"]), layer)
            for key, change in tick.get("ch", {}).items():
                if key in raw:
                    raw[key].update(change)
                    unseen(key, change)
        # A group is its members: each is listed as a declaration of its own. A member that keeps a
        # value where it is for an unbounded time is the group's placeholder, not an animation, and
        # UIKit's "fractional progress" pacing animation moves nothing by itself.
        flat = []
        for decl in self.declared:
            members = [dict(child, layer=decl["layer"], name=decl["name"], at=decl["at"], animKey=decl.get("animKey", ""), begin=0)
                       for child in decl.get("group", []) if child.get("key")
                       and not ((child.get("dur") or 0) >= 3600 and child.get("from") == child.get("to"))]
            flat += members if "group" in decl else [decl]
        self.declared = [decl for decl in flat if decl.get("key") != "uiFractionalProgress"]
        # A variable-refresh display changes its rate while the app runs (120 Hz while touched,
        # 60 Hz at rest): the recorder says when. Each burst is counted on the fastest rate in
        # force during it (see clock), so two samples never share a frame.
        self.rates = [(float("-inf"), self.fps)] + sorted((event["t"], event["fps"]) for event in self.events
                                                          if event["kind"] == "rate" and event.get("fps"))
        self.events = [event for event in self.events if event["kind"] != "rate"]
        # Touches as the app received them. A gesture runs from the first finger down to the last one up.
        self.gestures, fingers = [], 0
        for event in sorted((event for event in self.events if event["kind"] == "touch"), key=lambda event: event["t"]):
            if event.get("phase") == "down":
                if fingers == 0:
                    self.gestures.append({"t": event["t"], "at": event.get("at"), "up": None, "to": None, "cancelled": False})
                fingers += 1
            elif fingers:
                fingers -= 1
                if fingers == 0:
                    cancelled = event.get("phase") == "cancel"
                    # (a browser gives a cancelled pointer the position 0,0: no place at all)
                    to = None if cancelled and list(event.get("at") or [0, 0]) == [0, 0] else event.get("at")
                    self.gestures[-1].update(up=event["t"], to=to, cancelled=cancelled)
        self.events = [event for event in self.events if event["kind"] != "touch"]
        self.gesture = None  # the gesture taken as the action, once render has chosen it
        # Keys as the app's windows received them (back, enter, a key that types): the first one pressed after the
        # driver's mark is the action when no touch came before it.
        self.keys = sorted((event for event in self.events if event["kind"] == "key"), key=lambda event: event["t"])
        self.events = [event for event in self.events if event["kind"] != "key"]
        self.key = None  # the key taken as the action, once render has chosen it
        if len(self.rates) > 1:
            # a refresh interval of the slower rate is not a missed refresh
            self.stalls = [stall for stall in self.stalls
                           if stall["to"] - stall["from"] > 1.6 / min(self.rate_at(stall["from"]), self.rate_at(stall["to"]))]
        # A frame is stamped with its refresh time, but when the main thread was busy the sample was
        # taken much later: place such a frame where it was really committed.
        # (A sample normally follows its refresh time by about one frame; only one that is more than
        # two frames behind was held up. It never moves onto or past the sample after it: two samples
        # in one frame slot would hide whatever the first one saw, such as a one-frame flash.)
        # (Only then: on a machine that is merely slow every sample lags its refresh by a few
        # frames while the values in it still belong to that refresh, as an animation computes
        # them for the frame's own timestamp. A sample is out of place when a stall record begins
        # at its refresh: the block that delayed it ran before it was taken.)
        blocked_after = {round(stall["from"], 4) for stall in self.stalls}
        moved, following = {}, None
        for tick in reversed(self.ticks):
            if tick.get("now") and tick["now"] - tick["t"] > 2 / self.fps and round(tick["t"], 4) in blocked_after:
                placed = tick["now"] - 1 / self.fps
                if following is not None:
                    placed = min(placed, following - 1 / self.fps)
                if placed > tick["t"]:
                    moved[round(tick["t"], 4)] = placed
                    tick["t"] = placed
            following = tick["t"]
        # A stall runs from one served refresh to the next. A sample that was itself taken late
        # (moved above) sits inside the stall recorded after it, or past the end of the one before
        # it: cut the stalls there, so that no stall claims a moment at which a sample exists.
        # A stall is kept as the recorder reported it: from one served refresh to the next, none
        # in between. (A sample that was taken late is placed where it was taken, which can be
        # inside such a gap; the legend says so.)
        self.stalls = [dict(stall) for stall in self.stalls]
        self.truth = json.load(open(run / "truth.json", encoding="utf-8")) if (run / "truth.json").exists() else {}
        # The bands the system keeps for its own bars (top, left, bottom, right), when the recorder says.
        bands = [event["to"] for event in self.events if event["kind"] == "safe"]
        self.safe = tuple(bands[-1]) if bands else (tuple(self.header["safe"]) if self.header.get("safe") else None)
        self.events = [event for event in self.events if event["kind"] != "safe"]
        self.layers = {}
        self.adopted = {}  # id -> [(time, parent), ...]: a layer can be handed to another parent while it lives
        for tick in self.ticks:
            for layer in tick.get("new", []):
                self.layers[layer["id"]] = {"name": layer["name"], "parent": layer.get("p", layer.get("parent")), "txt": layer.get("txt")}
                self.adopted.setdefault(layer["id"], []).append((tick["t"], layer.get("p", layer.get("parent"))))
            for key, delta in tick.get("ch", {}).items():
                if "p" in delta and int(key) in self.layers and delta["p"] is not None:
                    self.layers[int(key)]["parent"] = delta["p"]
                    self.adopted[int(key)].append((tick["t"], delta["p"]))
        self.adopted = {identifier: moves for identifier, moves in self.adopted.items() if len({parent for _, parent in moves}) > 1}
        self.last_change = {}
        for tick in self.ticks:
            for identifier in changed_ids(tick):
                self.last_change[identifier] = tick["t"]
        self.gone_at = {}
        for tick in self.ticks:
            for identifier in tick.get("gone", []):
                self.gone_at[identifier] = tick["t"]
            for layer in tick.get("new", []):
                self.gone_at.pop(layer["id"], None)
        # SwiftUI reports, for a node, a frame that takes in whatever is drawn over or inside it: a sheen
        # sweeping across a button stretches the button's frame out and back, again and again. Such a
        # frame is not the element's place. Where an edge of a node's frame keeps coming back (it
        # reverses at least twice, by 20 units or more) around a part that every sample contains, that
        # part stands for the element: id -> (the part, the range of each edge that moved).
        self.swept = {}
        if str(self.header.get("platform", "")).startswith("ios"):
            reported, boxes = {}, {}
            for tick in self.ticks:
                for layer in tick.get("new", []):
                    if (layer.get("o") or 0) >= 1000:
                        boxes[layer["id"]] = {key: layer[key] for key in "xywh"}
                        reported.setdefault(layer["id"], []).append(dict(boxes[layer["id"]], t=tick["t"]))
                for key, delta in tick.get("ch", {}).items():
                    if int(key) in boxes and any(field in delta for field in "xywh"):
                        boxes[int(key)].update({field: delta[field] for field in "xywh" if field in delta})
                        reported[int(key)].append(dict(boxes[int(key)], t=tick["t"]))
            for identifier, series in reported.items():
                series = [box for box in series if box["w"] >= 1 and box["h"] >= 1]
                if len(series) < 6:
                    continue
                edges = {"left": [box["x"] for box in series], "right": [box["x"] + box["w"] for box in series],
                         "top": [box["y"] for box in series], "bottom": [box["y"] + box["h"] for box in series]}

                def reversals(values, least=20):
                    count, anchor, direction = 0, values[0], 0
                    for value in values[1:]:
                        if direction >= 0 and value <= anchor - least:
                            count, direction, anchor = count + (direction > 0), -1, value
                        elif direction <= 0 and value >= anchor + least:
                            count, direction, anchor = count + (direction < 0), 1, value
                        elif (direction > 0 and value > anchor) or (direction < 0 and value < anchor):
                            anchor = value
                    return count
                if max(reversals(values) for values in edges.values()) < 2:
                    continue
                left, right = max(edges["left"]), min(edges["right"])
                top, bottom = max(edges["top"]), min(edges["bottom"])
                smallest = min(box["w"] * box["h"] for box in series)
                if right - left >= 8 and bottom - top >= 8 and (right - left) * (bottom - top) >= 0.25 * smallest:
                    # (the steady part is taken over all that was recorded of the node; how far each edge
                    # went is told burst by burst, from the samples of that burst: see `ranges` in render_burst)
                    self.swept[identifier] = ({"x": round(left, 1), "y": round(top, 1), "w": round(right - left, 1), "h": round(bottom - top, 1)}, series)
        # Layers under an animation declared to repeat forever never settle, so they are set aside.
        endless = {d["layer"] for d in self.declared if d.get("repeat", 0) < 0 or d.get("repeat", 0) > 20}
        self.loops = {identifier for identifier in self.layers if self.ancestors(identifier) & endless}

    def tree_at(self, moment):
        """Sets every layer's parent to the one it had at a given time (for a layer made later: its
        first). Names and ancestry are then those of that moment, not of the end of the recording."""
        for identifier, moves in self.adopted.items():
            earlier = [parent for when, parent in moves if when <= moment + 1e-6]
            self.layers[identifier]["parent"] = earlier[-1] if earlier else moves[0][1]

    def shown_at(self, identifier, moment):
        """Whether a layer, as last sampled up to a given time, was on the screen and not transparent."""
        state = None
        for tick in self.ticks:
            if tick["t"] > moment + 1e-6:
                break
            for layer in tick.get("new", []):
                if layer["id"] == identifier:
                    state = dict(layer)
            if state is not None and str(identifier) in tick.get("ch", {}):
                state.update(tick["ch"][str(identifier)])
            if identifier in tick.get("gone", []):
                state = None
        if state is None or (state.get("a") or 0) <= 0.02:
            return False
        width, height = self.header["screen"]
        return state["x"] < width and state["y"] < height and state["x"] + state["w"] > 0 and state["y"] + state["h"] > 0

    def rate_at(self, moment):
        """The display's refresh rate in force at a given time."""
        return [rate for since, rate in self.rates if since <= moment][-1]

    def rate_spans(self, low, high):
        """The stretches of [low, high] at one refresh rate each: (from, to, rate)."""
        edges = [low] + [since for since, _ in self.rates if low < since < high] + [high]
        spans = []
        for begin, end in zip(edges, edges[1:]):
            rate = self.rate_at(begin)
            if spans and spans[-1][2] == rate:
                spans[-1] = (spans[-1][0], end, rate)
            else:
                spans.append((begin, end, rate))
        return spans

    def names_at(self, moment):
        """Names of what is on screen and visible at a given time: every sample up to it applied."""
        if True:
            state = {}
            for tick in self.ticks:
                if tick["t"] > moment:
                    break
                for layer in tick.get("new", []):
                    state[layer["id"]] = dict(layer)
                for key, delta in tick.get("ch", {}).items():
                    if int(key) in state:
                        state[int(key)].update(delta)
                for gone in tick.get("gone", []):
                    state.pop(gone, None)
            return {str(box.get("name") or "").split(".")[0] for box in state.values() if (box.get("a") or 0) > 0.02}

    def ancestors(self, identifier):
        chain = set()
        while identifier is not None and identifier not in chain:  # (a damaged ledger can name a layer as its own ancestor)
            chain.add(identifier)
            identifier = self.layers.get(identifier, {}).get("parent")
            if identifier not in self.layers:
                break  # (a ledger that begins at a keyframe can name a parent it never listed: the chain ends there)
        return chain

    def label(self, identifier):
        """The nearest name a developer would recognise, plus the layer's own class when it differs."""
        own = self.layers[identifier]["name"]
        if informative(own):
            return own
        own = plain_class(own)
        if own.startswith(("android.", "androidx.", "com.android.", "com.google.android.material.")):
            own = own.rsplit(".", 1)[-1]  # the recorder writes framework classes in full, to tell them from identifiers
        parent = listed_parent(self.layers, identifier)
        while parent is not None and not informative(self.layers[parent]["name"]):
            parent = listed_parent(self.layers, parent)
        # an unnamed element that shows text is best known by its words
        said = spoken(self.layers[identifier].get("txt") or "") if own in ("Text", "SemanticsNode", "Image") else None
        if said:
            return f"{self.layers[parent]['name']}>{said}" if parent is not None else said
        return f"{self.layers[parent]['name']}>{own}" if parent is not None else f"{own}#{identifier}"


def build(ledger, first, last, lead=REST_FRAMES, tail=REST_FRAMES):
    ledger.tree_at(last)  # who holds whom, and so every name, as the tree stands when this burst ends
    fps, layers = ledger.fps, ledger.layers
    start = first - lead / fps
    count = round((last - start) * fps) + 1 + tail
    state, changed, removed, born, returned = {}, set(), {}, {}, {}
    width, height = ledger.header["screen"]
    swept_here = set()  # frames that something sweeps across (Ledger.swept) and that did so in this burst
    flat_scale = {}  # id -> the scale a layer had when it was last flat on the screen
    snapshots = [None] * count
    # (and a web recorder's paint key through stacking contexts, and whether a picture has loaded)
    keys = (*GEOMETRY, "a", "s", "o", "name", *CONTENT, "bl", "rad", "pz", "il")

    def canonical(values):
        return {ALIASES.get(key, key): value for key, value in values.items()}

    def apply(tick, slot):
        if tick.get("key"):
            # (a keyframe: every element as it is, state only; nothing in it arrives, changes or goes)
            for layer in tick.get("new", []):
                layer = canonical(layer)
                state[layer["id"]] = dict({key: layer.get(key) for key in keys}, p=layer.get("p", layer.get("parent")))
                if layer["id"] in ledger.swept:
                    state[layer["id"]].update(ledger.swept[layer["id"]][0], v=None)
            for gone in tick.get("gone", []):
                if gone in state:
                    state[gone]["gone"] = True
            return
        for layer in tick.get("new", []):
            layer = canonical(layer)
            fresh = layer["id"] not in state or state[layer["id"]].get("gone")
            state[layer["id"]] = {key: layer.get(key) for key in keys}
            # who holds it at this moment (a recycled cell's parts change hands as the list scrolls)
            state[layer["id"]]["p"] = layer.get("p", layer.get("parent"))
            if layer["id"] in ledger.swept:
                state[layer["id"]].update(ledger.swept[layer["id"]][0], v=None)
            if slot is not None:
                changed.add(layer["id"])
                if layer["id"] in removed:
                    # taken away earlier in this burst and now back: one life with a break in it
                    returned.setdefault(layer["id"], []).append((removed.pop(layer["id"]), slot))
                elif fresh:
                    born[layer["id"]] = slot
        for key, delta in tick.get("ch", {}).items():
            if int(key) in state:
                before_turn = state[int(key)].get("s")
                if tick.get("off") and state[int(key)].get("v") is not None and "v" not in delta:
                    # A sample from the second thread gives place and opacity, not the share left visible
                    # (`v`): where only the screen's edge cut the layer, that share follows from the new
                    # box; where something else clipped it, it is not known until the main thread says.
                    was = state[int(key)]
                    share = lambda box: (max(0.0, min(box["x"] + box["w"], width) - max(box["x"], 0)) * max(0.0, min(box["y"] + box["h"], height) - max(box["y"], 0))
                                         / (box["w"] * box["h"])) if box["w"] * box["h"] > 0 else 1.0
                    moved_box = dict(was, **{field: delta[field] for field in "xywh" if field in delta})
                    state[int(key)]["v"] = round(share(moved_box), 2) if abs(was["v"] - share(was)) < 0.04 else None
                state[int(key)].update(canonical(delta))
                if state[int(key)].get("d3") and "s" in delta and before_turn is not None:
                    # (while a layer is turned out of the screen plane, a recorder that derives `s` from the
                    # flat projection reports the foreshortening as scale: the scale it had before stands)
                    state[int(key)]["s"] = flat_scale.setdefault(int(key), before_turn)
                elif not state[int(key)].get("d3"):
                    flat_scale.pop(int(key), None)
                if int(key) in ledger.swept:
                    # (a frame that something sweeps across: its steady part is the element's place)
                    state[int(key)].update(ledger.swept[int(key)][0], v=None)
                    if slot is not None and any(field in delta for field in "xywh"):
                        swept_here.add(int(key))
                    if set(delta) <= {"x", "y", "w", "h", "v"}:
                        continue
                # (a paint key that moved only because a sibling of an ancestor came or went is no change of its own)
                if slot is not None and not (delta and set(delta) <= {"pz", "il"}):
                    changed.add(int(key))
        for gone in tick.get("gone", []):
            if gone in state:
                state[gone]["gone"] = True
                if slot is not None:
                    removed[gone] = slot
                    changed.add(gone)

    slots = {}
    for tick in ledger.ticks:
        # (a keyframe up to the burst's first change is the state it starts from, even within the lead frames)
        if tick["t"] < first - 0.5 / fps or (tick.get("key") and tick["t"] < first + 0.5 / fps):
            apply(tick, None)
        elif tick["t"] <= last + 0.5 / fps:
            slots.setdefault(round((tick["t"] - start) * fps), []).append(tick)
    snapshots_before = {identifier for identifier, values in state.items() if not values.get("gone")}  # what existed just before this burst
    for slot in range(count):
        for tick in slots.get(slot, []):
            apply(tick, slot)
        snapshots[slot] = {identifier: dict(values) for identifier, values in state.items()}
    # A thousandth of opacity that leads nowhere (it goes back to none, or nothing follows it) is the
    # tail of a fade's arithmetic, not something shown: without this a fade that ended long ago would
    # be given the frame of that last tick as its end. (The same value at the start of a fade-in is
    # followed by more, and stays.)
    for identifier in changed:
        faint = [slot for slot in range(count) if identifier in snapshots[slot] and 0 < (snapshots[slot][identifier].get("a") or 0) < 0.002]
        for slot in faint:
            later = next((snapshots[other][identifier]["a"] for other in range(slot + 1, count)
                          if identifier in snapshots[other] and not 0 < (snapshots[other][identifier].get("a") or 0) < 0.002), 0)
            if not later:
                snapshots[slot][identifier]["a"] = 0
    touched = set(changed)  # everything with any record in this burst, endless animations included
    changed -= ledger.loops
    # A layer created mid-burst has no earlier state: present but invisible until it appears.
    for slot in range(count):
        for identifier in changed:
            if identifier not in snapshots[slot] or (slot < born.get(identifier, 0) and snapshots[slot][identifier].get("gone")):
                later = next((s[identifier] for s in snapshots[max(slot, born.get(identifier, 0)):] if identifier in s), None)
                if later is not None:
                    snapshots[slot][identifier] = {**later, "a": 0}
    changed = {identifier for identifier in changed if all(identifier in shot for shot in snapshots)}
    # Zero-size layers with no content are bookkeeping, not something on screen.
    changed = {identifier for identifier in changed
               if any(shot[identifier]["w"] >= 1 and shot[identifier]["h"] >= 1 for shot in snapshots)
               or any(shot[identifier].get(key) for shot in snapshots for key in ("txt", "img", "se"))}

    width, height = ledger.header["screen"]

    # An element whose every recorded change is a shimmer below what an eye could see (a tenth of
    # a point back and forth, a hair of scale) did not change in any sense a reader cares about.
    def shimmer_only(identifier):
        if born.get(identifier, 0) > 0 or identifier in removed:
            return False
        shots = [shot[identifier] for shot in snapshots]
        if any(len({str(shot.get(key)) for shot in shots}) > 1 for key in ("txt", "img", "bg", "se", "surf", "sv", "mir", "d3", "gone", "st")):
            return False
        span = lambda key, default=0: max((shot.get(key) if shot.get(key) is not None else default) for shot in shots) - min(
            (shot.get(key) if shot.get(key) is not None else default) for shot in shots)
        return (all(span(key) < 0.75 for key in (*GEOMETRY, "ox", "oy")) and span("a") < 0.015 and span("s", 1) < 0.01
                and span("r") < 0.5 and span("v", 1) < 0.02)

    trembling = {identifier for identifier in changed if shimmer_only(identifier)}
    changed = {identifier for identifier in changed if not shimmer_only(identifier)}
    moving_at = lambda group: [slot for slot in range(1, count) if any(snapshots[slot][i] != snapshots[slot - 1][i] for i in group
                                                                        if i in snapshots[slot] and i in snapshots[slot - 1])]
    last_real, tremble_slots = max(moving_at(changed - ledger.loops), default=0), moving_at(trembling - ledger.loops)
    # (only when they go on for half a second after everything else has come to rest)
    tremble = (len(trembling - ledger.loops), tremble_slots[-1]) if tremble_slots and tremble_slots[-1] - last_real >= fps / 2 else None

    # A container that stays where it is, with no recorded scroll offset, whose children all move
    # by the same amount in every frame while some arrive and others leave, is scrolling: their
    # common movement is its offset. Only where the runtime does not expose offsets: inside a host
    # whose content is described through a semantic tree (a Compose lazy list). Everywhere else a
    # real scroller reports its offset, and children moving together are a transition.
    implied = set()
    families = {}
    for identifier in changed:
        families.setdefault(layers[identifier]["parent"], []).append(identifier)
    for parent, kids in families.items():
        if parent is None or len(kids) < 3 or not all(parent in shot for shot in snapshots):
            continue
        if not any(snapshots[0].get(host, {}).get("surf") for host in ledger.ancestors(parent)):
            continue
        if len({(shot[parent].get("ox") or 0, shot[parent].get("oy") or 0) for shot in snapshots}) > 1:
            continue  # it has an offset of its own
        if len({tuple(shot[parent][key] for key in GEOMETRY) for shot in snapshots}) > 1:
            continue  # it moves itself: what is inside moves with it
        if not any(born.get(kid, 0) > 0 or kid in removed for kid in kids):
            continue  # things moving together with nothing arriving or leaving are just moving together
        # (The travel at a frame is how far the children that were already there at a base frame have
        # moved since it: rounded positions are compared, never rounded steps added up, which drifts.
        # When no child of the base frame is left, the frame before becomes the base.)
        path, alike, base, travel_at_base = [np.zeros(2)], True, 0, np.zeros(2)
        for slot in range(1, count):
            present = [kid for kid in kids if born.get(kid, 0) <= slot - 1 and removed.get(kid, count) > slot]
            steps = np.array([[snapshots[slot][kid][axis] - snapshots[slot - 1][kid][axis] for axis in ("x", "y")] for kid in present])
            if len(steps) and (np.ptp(steps, axis=0) > 0.6).any():
                alike = False
                break
            anchors = [kid for kid in present if born.get(kid, 0) <= base and not any(a <= other < b for a, b in returned.get(kid, ()) for other in (base, slot))]
            if not anchors:
                base, travel_at_base, anchors = slot - 1, path[-1], present
            moved = np.array([[snapshots[slot][kid][axis] - snapshots[base][kid][axis] for axis in ("x", "y")] for kid in anchors])
            path.append(travel_at_base + np.median(moved, axis=0) if len(moved) else path[-1].copy())
        moving = sum(1 for before, after in zip(path, path[1:]) if np.abs(after - before).max() > 0.05)
        if not alike or max(np.abs(step).max() for step in path) < 8 or moving < 3:
            continue  # (one jump of everything inside is a layout pass, not a scroll)
        resting = (snapshots[0][parent].get("ox") or 0, snapshots[0][parent].get("oy") or 0)
        for slot in range(count):
            snapshots[slot][parent]["ox"] = round(resting[0] - path[slot][0], 1)
            snapshots[slot][parent]["oy"] = round(resting[1] - path[slot][1], 1)
        changed.add(parent)
        implied.add(parent)

    def ever_seen(identifier):
        for shot in snapshots:
            box = shot[identifier]
            if (box["a"] > 0.02 and (box.get("v") is None or box["v"] > 0) and box["x"] < width and box["y"] < height
                    and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0):
                return True
        return False

    # Never in view during this burst: not news. Something taken away is kept all the same when it
    # held something that was in view (a wrapper with no pixels of its own), but not when it and all
    # it held lay off the screen or invisible throughout (a page dropping parts far below the fold).
    in_view = lambda box: (box["a"] > 0.02 and (box.get("v") is None or box["v"] > 0) and box["x"] < width and box["y"] < height
                           and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0)
    everything = set(snapshots[0]) | set(snapshots[-1])
    holds_seen = lambda identifier: any(other != identifier and identifier in ledger.ancestors(other)
                                        and any(other in shot and not shot[other].get("gone") and in_view(shot[other]) for shot in snapshots)
                                        for other in everything)
    unseen = {identifier for identifier in changed if not ever_seen(identifier) and (identifier not in removed or not holds_seen(identifier))}
    changed -= unseen

    def alive(identifier):
        """The snapshots in which the element was really in the tree."""
        begins, ends, away = born.get(identifier, 0), removed.get(identifier, len(snapshots)), returned.get(identifier, ())
        return [shot for slot, shot in enumerate(snapshots) if begins <= slot < ends and not any(a <= slot < b for a, b in away)] or snapshots

    def rides_with_parent(identifier):
        """True when the layer keeps its place inside a parent that itself changed (including one that scales)."""
        parent = layers[identifier]["parent"]
        if parent not in changed:
            return False
        # (the frame in which it is reported gone still holds its last state, so it is left out;
        # so are the frames of a break in which it was out of the tree)
        lifetime = alive(identifier)
        places, ratios, orders, turns = [], [], set(), []
        turning = len({shot[parent].get("r") or 0 for shot in snapshots}) > 1
        for shot in lifetime:
            child, owner = shot[identifier], shot[parent]
            if owner["w"] < 1 or owner["h"] < 1:
                continue
            places.append(((child["x"] - owner["x"] + (owner.get("ox") or 0)) / owner["w"],
                           (child["y"] - owner["y"] + (owner.get("oy") or 0)) / owner["h"],
                           child["w"] / owner["w"], child["h"] / owner["h"]))
            turns.append(((child.get("r") or 0) - (owner.get("r") or 0), child["w"] / owner["w"], child["h"] / owner["h"]))
            orders.add(child["o"])
            if owner["a"] > 0.02:
                ratios.append(child["a"] / owner["a"])
        spread = lambda values: max(values) - min(values) if values else 0
        # A child that turns while its parent does not is moving on its own, wherever it sits.
        if not turning and len({round(shot[identifier].get("r") or 0) for shot in lifetime}) > 1:
            return False
        scroller = parent
        while scroller is not None and len({(shot[scroller].get("ox") or 0, shot[scroller].get("oy") or 0) for shot in snapshots if scroller in shot}) <= 1:
            scroller = layers[scroller]["parent"] if scroller in layers else None
        if scroller is not None and all(scroller in shot for shot in snapshots):
            spots = [(round(shot[identifier]["x"] - shot[scroller]["x"] + (shot[scroller].get("ox") or 0)),
                      round(shot[identifier]["y"] - shot[scroller]["y"] + (shot[scroller].get("oy") or 0))) for shot in lifetime]
            jumps = sum(1 for a, b in zip(spots, spots[1:]) if a != b)
            labels = [(shot[identifier].get("txt"), shot[identifier].get("name")) for shot in lifetime]
            relabelled = sum(1 for a, b in zip(labels, labels[1:]) if a != b)
            if jumps <= max(3, 0.35 * len(spots)) or relabelled >= 3:
                return True
        if len(orders) > 1 or spread(ratios) >= 0.03:
            return False
        # Something added to a parent that was already there arrives on its own: its arrival is news,
        # not part of whatever the parent was doing (rows recycled inside a scroller were handled above).
        # (The recorder does not walk an invisible subtree, so what "arrives" at the moment its
        # parent becomes visible was there all along and still rides with it.)
        arrival = born.get(identifier, 0)
        earlier = snapshots[arrival - 1][parent] if arrival > 0 else None
        if (arrival > max(born.get(parent, 0), 0) + 1 and earlier["a"] > 0.02 and (earlier.get("v") is None or earlier["v"] > 0.01)
                and earlier["x"] < width and earlier["y"] < height and earlier["x"] + earlier["w"] > 0 and earlier["y"] + earlier["h"] > 0):
            return False
        # Likewise something taken out of a parent that lives on leaves on its own: that it is gone is news.
        # (Only what a developer named, or what holds such things: the inner parts of a control come
        # and go with its state. And not a label that is swapped for a new one of the same name.)
        left = removed.get(identifier)
        if left is not None and left > 0 and removed.get(parent, len(snapshots) + 1) > left + 1 and identifier not in returned:
            last_seen, before = snapshots[left - 1][identifier], snapshots[left - 1]
            named = informative(layers[identifier]["name"]) or any(
                informative(layers[other]["name"]) and not before[other].get("gone") and identifier in ledger.ancestors(other) for other in before)
            # (nor what the system swaps for a snapshot of itself during a transition: the same pixels stay)
            pictured = lambda other, slot: (snapshots[min(slot, len(snapshots) - 1)].get(other, {}).get("surf") and abs(slot - left) <= 1 and all(
                abs(snapshots[min(slot, len(snapshots) - 1)][other][key] - last_seen[key]) <= 1 for key in ("x", "y", "w", "h")))
            swapped = any(layers[other]["parent"] == parent and (
                (layers[other]["name"] == layers[identifier]["name"] and abs(slot - left) <= 3) or pictured(other, slot))
                for other, slot in born.items() if other != identifier)
            # (the recorder stops walking a subtree that became invisible: its children are then reported
            # gone although nothing took them out, so the parent must still be showing at that moment)
            host = snapshots[min(left, len(snapshots) - 1)][parent]
            showing = (host["a"] > 0.02 and (host.get("v") is None or host["v"] > 0.01) and host["x"] < width and host["y"] < height
                       and host["x"] + host["w"] > 0 and host["y"] + host["h"] > 0)
            if (named and not swapped and showing and last_seen["a"] > 0.02 and (last_seen.get("v") is None or last_seen["v"] > 0.01)
                    and last_seen["x"] < width and last_seen["y"] < height
                    and last_seen["x"] + last_seen["w"] > 0 and last_seen["y"] + last_seen["h"] > 0):
                return False
        if turning:
            return spread([t[0] for t in turns]) < 0.5 and spread([t[1] for t in turns]) < 0.02 and spread([t[2] for t in turns]) < 0.02
        return all(spread([place[axis] for place in places]) < 0.02 for axis in range(4))

    def system_text_chrome(identifier):
        return any(part in layers[other]["name"] for other in ledger.ancestors(identifier) for part in KEYBOARD_CHROME)

    changed = {identifier for identifier in changed if not system_text_chrome(identifier)}
    # What keeps its place in the content of such a scrolling container rides with it, whatever
    # unnamed wrappers sit between them.
    carrier = {}
    for identifier in changed:
        hop = layers[identifier]["parent"]
        while hop is not None and hop not in implied:
            hop = layers[hop]["parent"] if hop in layers else None
        if hop is None:
            continue
        life = alive(identifier)
        spots = [(round(shot[identifier]["x"] - shot[hop]["x"] + shot[hop]["ox"]), round(shot[identifier]["y"] - shot[hop]["y"] + shot[hop]["oy"])) for shot in life]
        if sum(1 for a, b in zip(spots, spots[1:]) if a != b) <= max(3, 0.35 * len(spots)):
            carrier[identifier] = hop
    riders = {identifier for identifier in changed if identifier in carrier or rides_with_parent(identifier)}

    def owner_of(identifier):
        while identifier in riders:
            identifier = carrier.get(identifier, layers[identifier]["parent"])
        return identifier

    # An undescribed layer inside an opaque host that moves on its own and carries nothing with a
    # name or a text is the host's inner workings: counted, not listed. (One that carries named
    # things stays, and is named after them; one that merely rides along was folded above.)
    carrying = {owner_of(rider) for rider in riders
                if informative(layers[rider]["name"]) or any(shot.get(rider, {}).get(key) for shot in (snapshots[0], snapshots[-1]) for key in ("txt", "img"))}
    inside_surface, semantic_hosts = {}, set()

    def told(identifier):
        return informative(layers[identifier]["name"]) or any(shot.get(identifier, {}).get(key) for shot in (snapshots[0], snapshots[-1]) for key in ("txt", "img"))

    def repaints(identifier):
        """Whether the layer's own fill or stroke changes in this burst (a chip turning from grey to teal):
        that is something the user sees, even on a wrapper with no name or text of its own."""
        return any(len({str(shot[identifier].get(key) or "") for shot in snapshots if identifier in shot}) > 1 for key in ("bg", "se"))

    for wrapper in sorted(carrying - riders):
        hosts = [other for other in ledger.ancestors(wrapper) - {wrapper}
                 if any(shot.get(other, {}).get("surf") for shot in (snapshots[0], snapshots[-1]))]
        if not hosts or told(wrapper) or repaints(wrapper):
            continue
        aboard = [rider for rider in riders if owner_of(rider) == wrapper]
        # the described riders with nothing described between them and the wrapper
        top = [rider for rider in aboard if told(rider)
               and not any(told(other) for other in ledger.ancestors(rider) - {rider} if other in aboard)]
        if len(top) == 1:
            # the shell goes with the host's inner workings; what rode on it only as filler goes with it
            riders.discard(top[0])
            for rider in aboard:
                if rider != top[0] and top[0] not in ledger.ancestors(rider):
                    riders.discard(rider)
                    changed.discard(rider)
            inside_surface.setdefault(min(hosts), set()).add(wrapper)
            changed.discard(wrapper)
            carrying.discard(wrapper)
            carrying.add(top[0])
    for identifier in list(changed - riders):
        hosts = [other for other in ledger.ancestors(identifier) - {identifier}
                 if any(shot.get(other, {}).get("surf") for shot in (snapshots[0], snapshots[-1]))]
        described = informative(layers[identifier]["name"]) or any(shot.get(identifier, {}).get(key) for shot in (snapshots[0], snapshots[-1]) for key in ("txt", "img"))
        if hosts and described:
            semantic_hosts.add(min(hosts))  # the host's content is described through what is inside it
        if hosts and not described and identifier not in carrying and not repaints(identifier):
            inside_surface.setdefault(min(hosts), set()).add(identifier)
            changed.discard(identifier)
    for host in list(inside_surface):
        if any(informative(layers[other]["name"]) or snapshots[-1].get(other, {}).get("txt") for other in snapshots[-1] if host in ledger.ancestors(other) and other != host):
            semantic_hosts.add(host)
    riders &= changed
    elements = sorted(changed - riders)

    def paint_key(shot, identifier):
        """Paint order along the path from the root, as the tree stood in this snapshot."""
        if identifier in shot and stacking_key(shot[identifier]) is not None:
            return stacking_key(shot[identifier])
        path = []
        while identifier is not None and len(path) < 64:
            path.append(shot[identifier]["o"] if identifier in shot else 0)
            identifier = shot[identifier].get("p", layers[identifier]["parent"]) if identifier in shot else listed_parent(layers, identifier)
        return tuple(reversed(path))

    def carried(identifier):
        """Developer-named layers inside this one that only ride along with it, nearest first."""
        found = [(len(ledger.ancestors(rider)), layers[rider]["name"]) for rider in riders
                 if owner_of(rider) == identifier and informative(layers[rider]["name"])]
        return [name for _, name in sorted(found)]

    def shows_text(identifier):
        return any(shot[other].get("txt") or shot[other].get("img") for shot in (snapshots[0], snapshots[-1])
                   for other in shot if identifier in ledger.ancestors(other))

    everything = set(snapshots[0]) | set(snapshots[-1])

    def helper(identifier):
        """Only something the system made, or something that paints nothing itself, can be passed over
        as machinery: an unnamed view with a colour, a picture or a stroke may be the app's content."""
        # whatever class it is, a layer whose painted content changes is something the user sees change
        if any(len({str(shot[identifier].get(key) or "") for shot in snapshots}) > 1 for key in ("bg", "img", "se", "txt")):
            return False
        if layers[identifier]["name"].split(">")[-1].startswith(SYSTEM_PRIVATE):
            return True
        for shot in (snapshots[0], snapshots[count // 2], snapshots[-1]):
            box = shot[identifier]
            colour, picture = box.get("bg") or "", str(box.get("img") or "").split("#")[0].split("x")
            if colour and not (len(colour) == 8 and colour[6:] == "00"):
                return False
            if len(picture) == 2 and all(part.isdigit() for part in picture) and min(int(picture[0]), int(picture[1])) >= 24:
                return False
            if box.get("se") is not None:
                return False
        return True

    def scaffolding(identifier):
        """A system layer made for one transition and thrown away with it, carrying nothing of the app's:
        no named layer, no surface, and no text that is not on screen elsewhere before or after."""
        if not (born.get(identifier, 0) > 0 and identifier in removed) or not helper(identifier):
            return False
        inside = [other for other in everything if identifier in ledger.ancestors(other)]
        if any(informative(layers[other]["name"]) for other in inside if other in layers):
            return False
        if any(shot[other].get("surf") for shot in (snapshots[born[identifier]], snapshots[-1]) for other in inside if other in shot):
            return False
        shot = snapshots[max(born[identifier], removed[identifier] - 1)]
        mine = {shot[other]["txt"] for other in inside if other in shot and shot[other].get("txt")}
        kept = {box["txt"] for edge in (snapshots[0], snapshots[-1]) for other, box in edge.items()
                if box.get("txt") and not box.get("gone") and box["a"] > 0.02 and identifier not in ledger.ancestors(other)}
        return mine <= kept

    stood_for = {}

    def stand_in(identifier):
        """A system layer that lives only for this transition and moves in step with something of
        the app's that is listed anyway: the card or snapshot a transition slides in its place."""
        if not (born.get(identifier, 0) > 0 and identifier in removed) or not helper(identifier):
            return False
        life = snapshots[born[identifier]:removed[identifier]]
        if len(life) < 3:
            return False
        for other in elements:
            if other == identifier or not (informative(layers[other]["name"]) or carried(other)):
                continue
            # (compared over the frames in which both exist: the listed element may be first seen part-way)
            shared = [snapshots[slot] for slot in range(max(born[identifier], born.get(other, 0)), min(removed[identifier], removed.get(other, count)))]
            if len(shared) >= 3 and all(abs(shot[identifier][key] - shot[other][key]) < 0.6 for shot in shared for key in GEOMETRY):
                stood_for[other] = identifier
                return True
        return False

    def arrives_only(identifier):
        """A system layer whose whole story is that it turned up and stayed put."""
        slot = born.get(identifier, 0)
        if slot <= 0 or identifier in removed or slot + 1 >= count:
            return False
        settled = snapshots[slot + 1][identifier]
        return all(abs(shot[identifier]["a"] - settled["a"]) < 0.02 and all(abs(shot[identifier][key] - settled[key]) < 0.5 for key in GEOMETRY)
                   for shot in snapshots[slot + 1:])

    # The wrapper a transition puts around a screen that was already showing did not fade in: the
    # screen was there. Without this, its birth would read as the screen appearing.
    for identifier in elements:
        slot = born.get(identifier, 0)
        if slot > 0 and not informative(layers[identifier]["name"]) and any(
                owner_of(rider) == identifier and informative(layers[rider]["name"]) and rider not in born and snapshots[0][rider]["a"] > 0.02
                for rider in riders):
            for shot in snapshots[:slot]:
                shot[identifier]["a"] = snapshots[slot][identifier]["a"]

    names, used, chrome, trackless, clashes = {}, set(), [], set(), {}
    carried_texts = []
    for identifier in list(elements):
        own = layers[identifier]["name"]
        name = ledger.label(identifier)
        if not informative(own):
            inside = carried(identifier)
            # (both are asked: which listed element a stand-in carries decides that element's paint order)
            stands_in = not inside and stand_in(identifier)
            if scaffolding(identifier) or stands_in:
                chrome.append(identifier)
                # A helper that carries a text across the screen and is then thrown away (the old title
                # of a navigation bar sliding to where the back button is) is seen doing it: one line.
                if identifier in removed and born.get(identifier, 0) >= 0:
                    life = range(max(born.get(identifier, 0), 0), removed[identifier])
                    for other in sorted(everything):
                        if identifier not in ledger.ancestors(other) or len(life) < 3:
                            continue
                        seen = [slot for slot in life if other in snapshots[slot] and snapshots[slot][other].get("txt") and not snapshots[slot][other].get("gone")
                                and snapshots[slot][other]["a"] > 0.02 and (snapshots[slot][other].get("v") is None or snapshots[slot][other]["v"] > 0.05)]
                        if len(seen) >= 3:
                            first_box, last_box = snapshots[seen[0]][other], snapshots[seen[-1]][other]
                            if max(abs(last_box["x"] - first_box["x"]), abs(last_box["y"] - first_box["y"])) >= 20:
                                carried_texts.append((identifier, first_box["txt"], seen[0], seen[-1], first_box, last_box, removed[identifier]))
                                break
                continue
            if not inside and arrives_only(identifier):
                if shows_text(identifier):
                    trackless.add(identifier)
                elif helper(identifier):
                    chrome.append(identifier)
                    continue
            scroller = len({(shot[identifier].get("ox"), shot[identifier].get("oy")) for shot in snapshots}) > 1
            if scroller:
                name = name.split(">")[0] if ">" in name else "scroll view"
            elif inside:
                # e.g. the transition container UIKit wraps around a screen: name it after the screen
                nearest = min((rider for rider in riders if owner_of(rider) == identifier and informative(layers[rider]["name"])),
                              key=lambda rider: (len(ledger.ancestors(rider)), rider))
                mine, theirs = snapshots[-1][identifier], snapshots[-1][nearest]
                fills = all(abs(mine[key] - theirs[key]) <= max(2, 0.03 * max(mine["w"], mine["h"])) for key in GEOMETRY)
                prefix = inside[0].split('.')[0]
                if len(set(n.split('.')[0] for n in inside)) == 1 and (prefix in inside or len(inside) == 1):
                    name = f"{prefix} (its container)"
                elif fills:
                    name = f"{layers[nearest]['name']} (its container)"
                else:
                    name = f"{own} holding {name_span(inside[:6])}"
            elif (not shows_text(identifier) and not any(shot[identifier].get("surf") for shot in (snapshots[0], snapshots[-1]))
                  and len(elements) > 3 and helper(identifier)):
                chrome.append(identifier)  # a system helper layer with nothing of the app's in it
                continue
        if name in used:
            # (the one that came first keeps the plain name only if nothing else claims it: see below)
            clashes.setdefault(name, []).append(identifier)
            name = f"{name}#{identifier}"
        used.add(name)
        names[identifier] = name
        # Something that turns up and then stays exactly where it is has a one-line story
        # ("X appears @F at x,y (WxH) showing ..."): a track would only repeat its pose.
        if (identifier not in trackless and arrives_only(identifier) and not any(shot[identifier].get(key) for shot in snapshots for key in ("ox", "oy", "se"))
                and not any(len({str(shot[identifier].get(key)) for shot in snapshots[born[identifier]:]}) > 1 for key in ("bg", "txt", "img", "st"))):
            trackless.add(identifier)
    for plain in clashes:
        first_holder = next((identifier for identifier, name in names.items() if name == plain), None)
        if first_holder is not None:
            names[first_holder] = f"{plain}#{first_holder}"
    for identifier in chrome:
        elements.remove(identifier)

    # The inner parts of something that itself changes shape or fades (the items of a bar that
    # collapses, the rows of a card that grows) are told by how they end, in one line: their
    # paths follow from the change of what holds them and would fill the tape. Only when there
    # are many of them; a few are listed in full.
    def reshapes(identifier):
        if identifier in trackless or identifier in implied:
            return False
        life = [shot[identifier] for shot in snapshots]
        return (any(max(box[key] for box in life) - min(box[key] for box in life) >= 2 for key in GEOMETRY)
                or max(box["a"] for box in life) - min(box["a"] for box in life) >= 0.05)

    inner_parts = {}
    live = [identifier for identifier in elements if identifier not in trackless]
    for identifier in live:
        holders = [other for other in live if other != identifier and other in ledger.ancestors(identifier) and reshapes(other)]
        if holders:
            inner_parts.setdefault(min(holders, key=lambda other: len(ledger.ancestors(other))), []).append(identifier)
    inner_parts = {holder: parts for holder, parts in inner_parts.items() if len(parts) >= 4}
    summarised = {part for parts in inner_parts.values() for part in parts}

    tracked = [identifier for identifier in elements if identifier not in trackless and identifier not in summarised]
    tracks = {names[i]: [] for i in tracked}
    lasting = [identifier for identifier in elements if born.get(identifier, 0) == 0 and identifier not in removed]
    reordered = len({tuple(sorted(lasting, key=lambda identifier: paint_key(shot, identifier))) for shot in snapshots}) > 1
    # (the order once everything listed exists and before anything listed is removed; when there is
    # no such moment, the order at the end)
    # (the first frame at which the most of the listed elements are in the tree together)
    # (taken in the middle of the motion: that is when what overlaps what matters, and when a
    # transition's stand-in layers are in place)
    busy = [slot for slot in range(1, count)
            if any(abs(snapshots[slot][identifier][key] - snapshots[slot - 1][identifier][key]) > 0.05 for identifier in elements for key in (*GEOMETRY, "a"))]
    all_here = busy[len(busy) // 2] if busy else 0
    reference = snapshots[all_here]
    def carried_key(shot, identifier):
        carrier = stood_for.get(identifier)
        if carrier is not None and carrier in shot and not shot[carrier].get("gone") and born.get(carrier, 0) <= all_here < removed.get(carrier, count):
            return paint_key(shot, carrier)
        return paint_key(shot, identifier)

    settled = sorted(elements, key=lambda identifier: carried_key(reference, identifier))
    for shot in snapshots:
        # only when things that were there throughout really changed places is order told per frame
        order = sorted(elements, key=lambda identifier: paint_key(shot, identifier)) if reordered else settled
        for identifier in tracked:
            values = shot[identifier]
            tracks[names[identifier]].append([values["x"], values["y"], values["w"], values["h"], values["a"], values["s"], order.index(identifier), 0])
    for rows in tracks.values():
        for column, least in ((0, 0.75), (1, 0.75), (2, 0.75), (3, 0.75), (4, 0.015), (5, 0.01)):
            values = [row[column] for row in rows]
            if 0 < max(values) - min(values) < least:
                for row in rows:
                    row[column] = values[0]
    # Something first sampled mid-burst has no earlier pose or opacity: its track holds the first
    # sampled state from f0 (no invented fade from nothing) and its header says when it was first seen.
    first_seen = {}
    for identifier in tracked:
        slot = born.get(identifier, 0)
        if slot > 0 and identifier not in snapshots_before:
            first_seen[names[identifier]] = slot
            for row in tracks[names[identifier]][:slot]:
                row[4] = tracks[names[identifier]][slot][4]
    clip = encoder.Clip(fps, tuple(round(v) for v in ledger.header["screen"]), np.arange(count),
                        {name: np.array(rows, dtype=float) for name, rows in tracks.items()})

    def content_name(identifier):
        owner = owner_of(identifier)
        own = layers[identifier]["name"]
        base = names.get(owner) or ledger.label(owner)
        if identifier != owner and not informative(own):
            # an unnamed label inside a named row inside the element that carries them all: say which row
            hop = listed_parent(layers, identifier)
            while hop is not None and hop != owner and not informative(layers[hop]["name"]):
                hop = listed_parent(layers, hop)
            if hop is not None and hop != owner and not layers[hop]["name"].startswith(base):
                return f"{base}>{layers[hop]['name']}"
        if identifier != owner and informative(own) and own.startswith(base):
            return own  # "done.title" inside "done" is said as itself
        return base if identifier == owner or not informative(own) else f"{base}>{own}"

    return {"paint_key": paint_key, "riders": riders, "layers": layers, "inside_surface": inside_surface, "chrome": chrome, "unseen": unseen,
            "clip": clip, "start": start, "count": count, "snapshots": snapshots, "changed": changed, "elements": elements,
            "names": names, "owner_of": owner_of, "removed": removed, "content_name": content_name, "trackless": trackless, "born": born,
            "returned": returned, "inner_parts": inner_parts, "summarised": summarised, "semantic_hosts": semantic_hosts, "implied": implied, "touched": touched | {inner for group in inside_surface.values() for inner in group},
            "safe": ledger.safe, "names_soon_after": ledger.names_at(last + 0.25), "first_seen": first_seen, "lead": lead,
            "loops": set(ledger.loops), "platform": ledger.header.get("platform"), "label": ledger.label, "tremble": tremble,
            "swept": sorted(identifier for identifier in swept_here if identifier in snapshots[-1] and not snapshots[-1][identifier].get("gone")
                            and (snapshots[-1][identifier].get("a") or 0) > 0.02),
            "carried_texts": carried_texts,
            "static": sum(1 for identifier, box in snapshots[0].items()
                          if identifier not in touched and not box.get("gone") and box["w"] > 0 and box["h"] > 0
                          and box["a"] > 0.02 and (box.get("v") is None or box["v"] > 0) and box["x"] < width and box["y"] < height
                          and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0)}


# On the web an element without an id or test id is named by its tag.
HTML_TAGS = frozenset("a article aside b body button canvas circle dd div dl dt em footer form g h1 h2 h3 h4 h5 h6 header html i iframe img input label "
                      "li main nav ol p path rect section small span strong svg table tbody td textarea th thead tr ul video".split())
SCROLL_CHROME = ("ScrollIndicator", "ScrollEdgeEffect")
# Layers the system draws around text entry: the keyboard is reported once, as an event.
# Classes only the system creates: transition, bar and keyboard machinery. A plain UIView, CALayer or
# React Native view without a name may just as well be the app's own.
SYSTEM_PRIVATE = ("_UI", "_Tt", "SwiftUI.", "UIKit.", "UITransitionView", "UIDimmingView", "UIDropShadowView", "UINavigationTransitionView",
                  "UIViewControllerWrapperView", "UILayoutContainerView", "UINavigationBar", "UITabBar", "UIKB", "UIInputSet",
                  "UIRemoteKeyboard", "UITextEffects", "UIEditingOverlay", "DecorView", "AndroidViewsHandler", "com.android.internal.")
MATERIAL_VIEWS = ("GlassGroupView", "_GlassView", "UISDFView", "UISDFBackdropView", "_UIAlertBackground", "_UIBackdropView",
                  "UIVisualEffectView", "_UIVisualEffectBackdropView", "CABackdropLayer", "CASDFLayer")
KEYBOARD_CHROME = ("Keyboard", "UIInputSet", "UITextEffects", "_UIText", "UITextCursor", "text.grabber", "_UITouchPassthrough",
                   "UIRemoteKeyboard", "UIKBCompat", "UICursor")


def name_span(names, most=4):
    """row0..row29 for a run of numbered names, otherwise the first few and a count."""
    import re
    parsed = [re.fullmatch(r"(.*?)(\d+)", name) for name in names]
    if len(names) > 2 and all(parsed) and len({m.group(1) for m in parsed}) == 1:
        numbers = sorted(int(m.group(2)) for m in parsed)
        if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            return f"{parsed[0].group(1)}{numbers[0]}..{parsed[0].group(1)}{numbers[-1]}"
    return ", ".join(names[:most]) + (f" (+{len(names) - most} more)" if len(names) > most else "")


def fold_alike(clip):
    """Elements whose every frame differs from their own start by the same amounts move as one:
    keep the first and say how many it stands for."""
    groups = {}
    for name, values in clip.tracks.items():
        relative = np.round(np.column_stack([values[:, :4] - values[0, :4], values[:, 4:6]]), 1)
        key = (relative.tobytes(), tuple(np.round(values[0, 2:4], 1)))
        groups.setdefault(key, []).append(name)
    notes = []
    for names in groups.values():
        if len(names) < 5:
            continue
        boxes = np.array([clip.tracks[name][0, :4] for name in names])
        columns, rows = len(set(np.round(boxes[:, 0]))), len(set(np.round(boxes[:, 1])))
        layout = f"a grid of {columns} columns by {rows} rows, " if columns * rows == len(names) and columns > 1 and rows > 1 else (
            f"{columns} distinct x positions, {rows} distinct y positions, ")
        notes.append(f"{names[0]} stands for {len(names)} elements that move exactly alike, each from its own place: {name_span(names)} "
                     f"({layout}spread over x {boxes[:, 0].min():g}..{(boxes[:, 0] + boxes[:, 2]).max():g}, y {boxes[:, 1].min():g}..{(boxes[:, 1] + boxes[:, 3]).max():g})")
        for name in names[1:]:
            del clip.tracks[name]
    if notes:
        # paint order is only meaningful among the elements that remain
        remaining = sorted(clip.tracks, key=lambda name: clip.tracks[name][0, 6])
        for rank, name in enumerate(remaining):
            clip.tracks[name][:, 6] = rank
    return notes


def quote(value):
    return "nothing" if value is None else json.dumps(value, ensure_ascii=False)


def gates(frames, values):
    """Frames where a run first passes 25, 50 and 75% of its travel."""
    travel = values[-1] - values[0]
    if not travel:
        return ""
    progress = [(value - values[0]) / travel for value in values]
    # (a sample that sits exactly on a level has passed it: guard against the last bit of a float)
    return " ".join(str(next((frames[i] for i, p in enumerate(progress) if p >= level - 1e-9), frames[-1])) for level in (0.25, 0.5, 0.75))


def content_lines(built, ancestors):
    """What appeared, by value: text, images, colors, stroke progress and clipping."""
    lines = []
    snapshots = built["snapshots"]
    built["crops"] = crops = {}
    revealed = {}
    screen_w, screen_h = built["clip"].size
    # What the QA summary (TAPE_QA=1) reads of this burst, in structured form: it is only recorded here,
    # and nothing below reads it back, so the tape stays as it is.
    qa = built["qa"] = {"texts": {}, "colors": {}, "images": [], "hidden": [], "appears": [], "flashes": [], "loops_removed": [], "returned": []}

    def within_screen(box):
        """The fraction of a box that lies inside the screen."""
        if box["w"] <= 0 or box["h"] <= 0:
            return 1.0
        shown_w = max(0.0, min(box["x"] + box["w"], screen_w) - max(box["x"], 0))
        shown_h = max(0.0, min(box["y"] + box["h"], screen_h) - max(box["y"], 0))
        return shown_w * shown_h / (box["w"] * box["h"])

    def on_screen_part(box):
        """The box cut to the screen: what is beyond the edge needs no cover to be out of sight.
        (A turned element is taken with the box around its corners.)"""
        turn = math.radians(box.get("r") or 0)
        if abs(math.sin(turn)) > 0.01:
            wide = abs(box["w"] * math.cos(turn)) + abs(box["h"] * math.sin(turn))
            high = abs(box["w"] * math.sin(turn)) + abs(box["h"] * math.cos(turn))
            box = dict(box, x=box["x"] + (box["w"] - wide) / 2, y=box["y"] + (box["h"] - high) / 2, w=wide, h=high)
        left, top = max(box["x"], 0), max(box["y"], 0)
        return dict(box, x=left, y=top, w=max(0.0, min(box["x"] + box["w"], screen_w) - left), h=max(0.0, min(box["y"] + box["h"], screen_h) - top))

    def holds(shot, outer, inner):
        """Whether outer is above inner in the tree as it stood in this snapshot."""
        hop, hops = shot.get(inner, {}).get("p"), 0
        while hop is not None and hops < 64:
            if hop == outer:
                return True
            hop, hops = shot.get(hop, {}).get("p"), hops + 1
        return False

    def cover_of(shot, identifier, slack=0.05):
        """The name of something opaque, painted later, that hides the element completely; None when nothing does."""
        me, key = on_screen_part(shot[identifier]), built["paint_key"](shot, identifier)
        if (me["w"] < min(1, shot[identifier]["w"]) or me["h"] < min(1, shot[identifier]["h"]) or me["w"] <= 0 or me["h"] <= 0
                or (me.get("v") is not None and me["v"] <= 0.01)):
            return None  # (not on the screen at all, or clipped away: nothing needs to cover it)
        for other, o in shot.items():
            # (related as the tree stood in this snapshot: a layer can be handed to another parent later)
            if not solid(o) or o.get("gone") or o["a"] < 0.99 or other == identifier or holds(shot, identifier, other) or holds(shot, other, identifier):
                continue
            if covers(o, me, slack) and built["paint_key"](shot, other) > key:
                return built["names"].get(other) or built["layers"][other]["name"]
        return None

    def on_screen_box(box):
        return (min(box["x"] + box["w"], screen_w) - max(box["x"], 0) >= min(1, box["w"])
                and min(box["y"] + box["h"], screen_h) - max(box["y"], 0) >= min(1, box["h"]) and box["x"] < screen_w and box["y"] < screen_h)

    def reading_order(shot, ids):
        """Top to bottom, and left to right within a line."""
        return sorted(ids, key=lambda other: (round((shot[other]["y"] + shot[other]["h"] / 2) / 10), shot[other]["x"], other))
    def scrolls(identifier):
        box = snapshots[0].get(identifier), snapshots[-1].get(identifier)
        return box[0] is not None and (box[0].get("ox"), box[0].get("oy")) != (box[1].get("ox"), box[1].get("oy"))

    helpers = set(built["chrome"])
    for identifier in sorted(built["changed"]):
        if built["owner_of"](identifier) in helpers:
            continue  # a system helper that is not listed: its inner workings are not news either
        name = built["content_name"](identifier)
        # Content that changes inside a container while it scrolls is cell recycling, already
        # summarised by "showed ..., now shows ...".
        recycled = identifier in built["riders"] and any(scrolls(other) for other in ancestors(identifier) - {identifier})
        # (a picture that arrives while its container scrolls is news all the same: when it first showed)
        loads = [shot[identifier].get("il") for shot in snapshots]
        arrived = lambda slot: loads[slot - 1] == 0 and loads[slot] == 1
        for key in CONTENT:
            if recycled and key in ("txt", "img", "bg", "v") and not (key == "img" and any(arrived(slot) for slot in range(1, len(loads)))):
                continue
            series = [shot[identifier].get(key) for shot in snapshots]
            if key == "v":
                # (a box of no area cannot be clipped: what a recorder writes for it there carries no meaning)
                real = [value if shot[identifier]["w"] * shot[identifier]["h"] >= 1 else None for value, shot in zip(series, snapshots)]
                known_value = next((value for value in real if value is not None), None)
                series = []
                for value in real:
                    known_value = value if value is not None else known_value
                    series.append(known_value)
            changes = [(slot, series[slot - 1], series[slot]) for slot in range(1, len(series)) if series[slot] != series[slot - 1]]
            if not changes:
                continue
            first, last = changes[0][0], changes[-1][0]
            before, after = changes[0][1], changes[-1][2]
            if key == "txt":
                # one unnamed label among several inside a named container is "a text in X", not "X's text"
                holder = built["owner_of"](identifier)
                siblings = sum(1 for other, box in snapshots[first].items() if box.get("txt") and not box.get("gone") and holder in ancestors(other)
                               and not (other in ancestors(identifier) or identifier in ancestors(other)))
                subject = f"a text in {name}" if identifier != holder and not informative(built["layers"][identifier]["name"]) and siblings else f"{name} text"

                def seen_at(slot):
                    box = snapshots[slot][identifier]
                    return box["a"] > 0.02 and on_screen_box(box) and (box.get("v") is None or box["v"] > 0.01)

                changes = [(slot, old, new) for slot, old, new in changes if seen_at(slot) or seen_at(slot - 1)]
                if not changes:
                    continue
                first, last = changes[0][0], changes[-1][0]
                before, after = changes[0][1], changes[-1][2]
                qa["texts"][identifier] = (subject, list(changes))
                if len(changes) == 2 and changes[1][2] == before and last - first <= 3:
                    lines.append(f"{subject} {quote(before)} -> {quote(changes[0][2])} @{first} for {last - first} frame(s), then back")
                elif len(changes) <= 3:
                    for slot, old, new in changes:
                        # a field that was empty showed a placeholder: an unnamed text inside it that is taken away
                        # as the text arrives
                        hint = ""
                        if not old and new:
                            gone_now = [snapshots[slot - 1][other].get("txt") for other, left_at in built["removed"].items()
                                        if abs(left_at - slot) <= 1 and other != identifier and identifier in ancestors(other) and other in snapshots[slot - 1]
                                        and snapshots[slot - 1][other].get("txt") and snapshots[slot - 1][other]["a"] > 0.02
                                        and not informative(built["layers"][other]["name"])]
                            if len(gone_now) == 1:
                                hint = f"; its placeholder {quote(gone_now[0][:40])} goes away"
                        lines.append(f"{subject} {quote(old)} -> {quote(new)} @{slot}{hint}")
                else:
                    # the first steps show how it counts; the last value is where it ended
                    opening = " -> ".join(quote(value) for value in [before] + [new for _, _, new in changes[:2]])
                    # Its box takes the size of each text in turn, which the motion track leaves out:
                    # where it started and where it ended up is said here instead.
                    start_box, end_box = snapshots[first - 1][identifier], snapshots[-1][identifier]
                    grown = [f"{field} {round(start_box[field], 1):g} -> {round(end_box[field], 1):g}" for field in "xywh"
                             if abs(end_box[field] - start_box[field]) >= 2]
                    followed = f"; its box followed the text: {', '.join(grown)}" if grown else ""
                    lines.append(f"{subject} changed {len(changes)} times f{first}-{last}: {opening} ... -> {quote(after)}{followed}")
            elif key == "st":
                # what a control says about itself: selected, checked, disabled
                lines += [f"{name} state {old or 'plain'} -> {new or 'plain'} @{slot}" for slot, old, new in changes[:3]]
            elif key == "img" and any(str(value or "").startswith("surface#") for _, _, value in changes):
                # A self-drawn surface replaced its bitmap: something inside changed, and only pixels can say what.
                lines.append(f"{name} redrew itself {len(changes)} time(s) f{first}-{last}: what changed inside is not in this tape")
                crops[name] = snapshots[-1][identifier]
            elif key == "img" and not any(str(value or "").split("#")[0].split("x")[0].isdigit() and min(int(n) for n in str(value).split("#")[0].split("x")) >= 24 for _, _, value in changes if value):
                continue
            elif key == "img":
                qa["images"].append((identifier, name, [(slot, new) for slot, _, new in changes if new]))
                if not recycled:
                    crops[name] = snapshots[-1][identifier]
                size = lambda value: (value.split("#")[0] + (" px" if True else "")) if value else "none"
                source = lambda value: f", {str(value).split('@', 1)[1].rsplit('/', 1)[-1][:40]}" if value and "@" in str(value) else ""
                # (a web recorder says when a picture's bitmap arrived: `il` 0 while it loads, 1 once it has)
                if len(changes) <= 3:
                    lines += [f"{name} picture loaded @{slot} ({size(new)}{source(new)})" if arrived(slot) else
                              f"{name} image {'set' if old is None else 'replaced'} @{slot} ({size(new)}{source(new)})" for slot, old, new in changes]
                else:
                    lines.append(f"{name} image replaced {len(changes)} times f{first}-{last} (now {size(after)}{source(after)})")
            elif key == "bg":
                qa["colors"][identifier] = (name, list(changes))
                if len(changes) <= 2:
                    lines += [f"{name} color {old or 'none'} -> {new or 'none'} @{slot}" for slot, old, new in changes]
                else:
                    lines.append(f"{name} color {before or 'none'} -> {after or 'none'} over f{first - 1}-{last} ({len(changes)} steps)")
            elif key == "se" and before is not None and after is not None:
                frames = list(range(first - 1, last + 1))
                lines.append(f"{name} stroke {round(before * 100)}% -> {round(after * 100)}% f{first - 1}-{last} / {gates(frames, [series[f] for f in frames])}")
            elif key == "v" and before is not None and after is not None and identifier in built["elements"]:
                # Being partly past the screen edge is already evident from the coordinates.
                if all(abs((shot[identifier].get("v") if shot[identifier].get("v") is not None else 1) - within_screen(shot[identifier])) < 0.04 for shot in snapshots):
                    continue
                values = [value for value in series if value is not None]
                peak = f", {round(min(values) * 100)}..{round(max(values) * 100)}% on the way" if min(values) < min(before, after) - 0.05 or max(values) > max(before, after) + 0.05 else ""
                own_text = snapshots[-1][identifier].get("txt")
                uncovered = f", revealing text {quote(own_text[:40])}" if own_text and before <= 0.05 and after >= 0.5 else ""
                lines.append(f"{name} visible part {round(before * 100)}% -> {round(after * 100)}% f{first - 1}-{last}{peak} (clipped or masked){uncovered}")
        whole = name
        for key, label, unit in (("r", "rotation", " deg"), ("ox", "content offset x", ""), ("oy", "content offset y", "")):
            series = [shot[identifier].get(key) or 0 for shot in snapshots]
            name = whole
            if key == "r" and identifier in built["riders"] and not informative(built["layers"][identifier]["name"]):
                name = f"{whole.split(' (its container)')[0]}>{plain_class(built['layers'][identifier]['name'])}#{identifier}"
            moving = [slot for slot in range(1, len(series)) if series[slot] != series[slot - 1]]
            if not moving:
                continue
            if key == "r":
                if max(series) - min(series) < 0.5:
                    continue  # (a turn of under half a degree cannot be seen)
                holder = built["owner_of"](identifier)
                if holder != identifier and all(abs((shot[holder].get("r") or 0) - (shot[identifier].get("r") or 0)) < 0.5 for shot in snapshots):
                    continue  # (it turns with what holds it: that one's rotation line says it)
                series = [round(float(v), 1) for v in np.degrees(np.unwrap(np.radians(series)))]
                if abs(series[-1] - series[0]) >= 540:
                    # (a first step of a sixth of a turn or more is no step of the spin: the element was
                    # already turning when it was first sampled, and the turns are counted from there)
                    running = abs(series[moving[0]] - series[moving[0] - 1]) > 60
                    since = moving[0] if running else moving[0] - 1
                    lines.append(f"{name} keeps spinning: about {abs(series[-1] - series[since]) / 360:.1f} turns (net) in f{since}-{moving[-1]}"
                                 + (" (already turning when first sampled)" if running else ""))
                    continue
            begin, end = moving[0] - 1, moving[-1]
            frames = list(range(begin, end + 1))
            if key != "r" and abs(series[end] - series[begin]) < 1 and max(abs(value - series[begin]) for value in series) < 2:
                continue  # under 2 units out and back: a wobble of the layer's own origin, not scrolling
            extremes = ""
            if max(series) > max(series[begin], series[end]) + 1 or min(series) < min(series[begin], series[end]) - 1:
                extremes = f", reaching {min(series):g}..{max(series):g} on the way"
            if key != "r" and abs(series[end] - series[begin]) < 1 and extremes:
                # out and back: where it went, how long it stayed there, when it was back
                peak = max(series, key=lambda value: abs(value - series[begin]))
                there = [slot for slot in range(begin, end + 1) if abs(series[slot] - peak) < 1]
                lines.append(f"{name} {label} {series[begin]:g} -> {peak:g} f{begin}-{there[0]}, stays there until f{there[-1]}, back at {series[end]:g} by f{end}")
            else:
                worked_out = " (not recorded: worked out from the common movement of what is inside)" if key != "r" and identifier in built["implied"] else ""
                lines.append(f"{name} {label} {series[begin]:g} -> {series[end]:g}{unit} f{begin}-{end} / {gates(frames, [series[f] for f in frames])}{extremes}{worked_out}")
            if key in ("ox", "oy"):
                # What the scrolled container shows before and after: the content that came into view.
                def painted_extent(shot):
                    """Per layer, the on-screen box of what is drawn inside it: an element that does not clip (a body
                    sized to the window) shows its contents where they overflow it, after its own box has scrolled off."""
                    extent = {}
                    for inner, b in shot.items():
                        if b.get("gone") or b["a"] <= 0.02 or b["w"] <= 0 or b["h"] <= 0 or (b.get("v") is not None and b["v"] <= 0):
                            continue
                        left, upper = max(b["x"], 0), max(b["y"], 0)
                        right, lower = min(b["x"] + b["w"], screen_w), min(b["y"] + b["h"], screen_h)
                        if right <= left or lower <= upper:
                            continue
                        hop, seen = listed_parent(built["layers"], inner), 0
                        while hop is not None and seen < 64:
                            e = extent.get(hop)
                            extent[hop] = (left, upper, right, lower) if e is None else (min(e[0], left), min(e[1], upper), max(e[2], right), max(e[3], lower))
                            hop, seen = listed_parent(built["layers"], hop), seen + 1
                    return extent

                def showing(shot):
                    box = shot[identifier]
                    inside = []
                    extent = None
                    for other in sorted(shot):
                        # the named things directly inside the container, however many wrapper layers sit between
                        chain, hop = [], listed_parent(built["layers"], other)
                        while hop is not None and hop != identifier and len(chain) < 4:
                            chain.append(hop)
                            hop = listed_parent(built["layers"], hop)
                        if hop != identifier or not informative(shot[other].get("name") or built["layers"][other]["name"]):
                            continue
                        if any(informative(shot[link].get("name") or built["layers"][link]["name"]) for link in chain if link in shot):
                            continue
                        o = shot[other]
                        if o["a"] <= 0.02 or o.get("gone") or o["w"] <= 0 or o["h"] <= 0:
                            continue
                        top = max(box["y"], 0)  # the part of the container that is itself on screen
                        over_w = min(o["x"] + o["w"], box["x"] + box["w"], screen_w) - max(o["x"], box["x"], 0)
                        over_h = min(o["y"] + o["h"], box["y"] + box["h"], screen_h) - max(o["y"], top)
                        if over_w <= 0 or over_h <= 0:
                            # its own box is out of view, but what is drawn inside it may still be in view
                            if extent is None:
                                extent = painted_extent(shot)
                            if other not in extent:
                                continue
                            left, upper, right, lower = extent[other]
                            o = dict(o, x=left, y=upper, w=right - left, h=lower - upper)
                            over_w = min(o["x"] + o["w"], box["x"] + box["w"], screen_w) - max(o["x"], box["x"], 0)
                            over_h = min(o["y"] + o["h"], box["y"] + box["h"], screen_h) - max(o["y"], top)
                            if over_w <= 0 or over_h <= 0:
                                continue
                        # something opaque pinned over the row (a sticky header) hides it as surely as the edge does:
                        # the part under the largest such cover does not count as in view
                        key = built["paint_key"](shot, other)
                        left, right = max(o["x"], box["x"], 0), min(o["x"] + o["w"], box["x"] + box["w"], screen_w)
                        upper, lower = max(o["y"], top), min(o["y"] + o["h"], box["y"] + box["h"], screen_h)
                        under_cover = max((overlap(c, left, upper, right, lower)
                                           for cover, c in shot.items()
                                           if solid(c) and not c.get("gone") and c["a"] >= 0.99 and cover != other
                                           and not holds(shot, other, cover) and not holds(shot, cover, other) and built["paint_key"](shot, cover) > key
                                           and any(abs((snapshots[-1].get(cover, c)[k] - snapshots[0].get(cover, c)[k])
                                                           - (snapshots[-1].get(other, o)[k] - snapshots[0].get(other, o)[k])) >= 1 for k in ("x", "y"))), default=0)
                        in_view = over_w * over_h - under_cover
                        if in_view < 0.05 * o["w"] * o["h"] and under_cover > 0:
                            hidden.append(other)
                            continue
                        if in_view < 0.5 * o["w"] * o["h"] and under_cover > 0:
                            if in_view >= 0.05 * o["w"] * o["h"]:
                                partly.append(other)
                            continue
                        if over_w * over_h >= 0.5 * o["w"] * o["h"]:
                            inside.append(other)
                            # a row whose text lies wholly inside the band the system keeps for the status bar has the bar drawn over it
                            words = [shot[inner] for inner in shot if shot[inner].get("txt") and not shot[inner].get("gone") and other in ancestors(inner)]
                            band = built["safe"][0] if built["safe"] else 0
                            if band > 0 and (o["y"] + o["h"] <= band + 2 or (words and all(w["y"] + w["h"] <= band + 2 for w in words))):
                                under.append(other)
                                if o["y"] + o["h"] > band + 2:
                                    by_text.append(other)  # the row reaches below the band; what it says does not
                        elif over_w * over_h >= 0.05 * o["w"] * o["h"] and over_h >= 4:
                            partly.append(other)
                    inside.sort(key=lambda other: (shot[other]["y"], shot[other]["x"], other))
                    return inside
                under, partly, hidden, by_text = [], [], [], []
                before_ids = showing(snapshots[0])
                was_partly = list(partly)
                under, partly, hidden, by_text = [], [], [], []
                after_ids = showing(snapshots[-1])
                if True:
                    label_of = lambda ids, shot: name_span([shot[i].get("name") or built["layers"][i]["name"] for i in ids], 8) or "nothing"
                    some = lambda ids, shot: f" and part of {label_of(ids, shot)}" if ids else ""
                    was, now = label_of(before_ids, snapshots[0]) + some(was_partly, snapshots[0]), label_of(after_ids, snapshots[-1]) + some(partly, snapshots[-1])
                    if was != now and (before_ids or after_ids or was_partly or partly):
                        clear = [other for other in after_ids if other not in under]
                        # (a row wholly inside the band is not the top row a user sees; one that only has its
                        # text there still is, and the sentence must not suggest otherwise)
                        if under and by_text:
                            beneath = (f" ({label_of(under, snapshots[-1])} reaches below the status-bar area, the top {built['safe'][0]:g} pt, "
                                       f"but its text lies within it)")
                        elif under:
                            beneath = (f" ({label_of(under, snapshots[-1])} lies within the top {built['safe'][0]:g} pt, the status-bar area"
                                       + (f"; the first one below that area is {label_of(clear[:1], snapshots[-1])}" if clear else "") + ")")
                        else:
                            beneath = ""
                        covered = f" ({label_of(hidden, snapshots[-1])} {'are' if len(hidden) > 1 else 'is'} in range but covered by something drawn over it)" if hidden else ""
                        # What the rows are filled with, when that is not the same before and after: a list
                        # whose rows each have a colour of their own looks different after a scroll.
                        def fills_of(ids, shot):
                            fills = []
                            for row in ids:
                                fill = shot[row].get("bg")
                                holder = shot[row].get("p")
                                # (a row can be named on its text, with the fill on the box around it)
                                if not fill and holder in shot and holder != identifier and sum(1 for other in ids if shot[other].get("p") == holder) == 1:
                                    fill = shot[holder].get("bg")
                                if fill and (len(fill) == 6 or (len(fill) == 8 and int(fill[6:], 16) >= 128)):
                                    fills.append(fill[:6])
                            return list(dict.fromkeys(fills)) if len(fills) >= max(1, len(ids) - 1) else []
                        was_fills, now_fills = fills_of(before_ids, snapshots[0]), fills_of(after_ids, snapshots[-1])
                        run_of = lambda fills: " | ".join(fills) if len(fills) <= 3 else f"{fills[0]} to {fills[-1]} ({len(fills)} different, in that order)"
                        filled = f"; row fills were {run_of(was_fills)}, now {run_of(now_fills)}" if was_fills and now_fills and set(was_fills) != set(now_fills) else ""
                        lines.append(f"{name} showed {was}, now shows {now}{beneath}{covered}{filled}")

                    def texts_in(shot, least=0.5):
                        """The texts inside the container that can be read: mostly within its on-screen part and
                        not under something opaque; those wholly in the status-bar band are returned apart.
                        (`least`: the share of a text's box that must be in view.)"""
                        box, band = shot[identifier], (built["safe"][0] if built["safe"] else 0)
                        top, plain, in_band = max(box["y"], 0), [], []
                        inner = [other for other in shot if other != identifier and shot[other].get("txt") and not shot[other].get("gone") and identifier in ancestors(other)]
                        for other in reading_order(shot, inner):
                            t = shot[other]
                            if t["a"] <= 0.02 or t["w"] <= 0 or t["h"] <= 0:
                                continue
                            over_w = min(t["x"] + t["w"], box["x"] + box["w"], screen_w) - max(t["x"], box["x"], 0)
                            over_h = min(t["y"] + t["h"], box["y"] + box["h"], screen_h) - max(t["y"], top)
                            if over_w <= 0 or over_h <= 0 or over_w * over_h < least * t["w"] * t["h"]:
                                continue
                            if (least < 0.5 and over_w * over_h < 0.5 * t["w"] * t["h"] and built["safe"] and built["safe"][2] > 0
                                    and max(t["y"], top) >= screen_h - built["safe"][2] - 2):
                                continue  # (a sliver, and all of it where the system keeps its home indicator)
                            key = built["paint_key"](shot, other)
                            if any(solid(c) and not c.get("gone") and c["a"] >= 0.99 and cover != other and other not in ancestors(cover) and cover not in ancestors(other)
                                   and covers(c, t) and built["paint_key"](shot, cover) > key for cover, c in shot.items()):
                                continue
                            (in_band if band > 0 and t["y"] + t["h"] <= band + 2 else plain).append(t["txt"])
                        return list(dict.fromkeys(plain)), list(dict.fromkeys(in_band))
                    # Rows are often recycled (the same element, new content), so compare what is written, not which element.
                    # (A text counted as shown in "Before:" with a tenth of its box in view is not "newly"
                    # visible afterwards: a label at the top of a row that is mostly below the edge could be read.)
                    # (And what came into view earlier in the burst, before the offset first moved, was not
                    # brought into view by the scroll.)
                    old_texts = set(sum(texts_in(snapshots[0], 0.1), [])) | set(sum(texts_in(snapshots[begin], 0.1), []))
                    now_plain, banded = texts_in(snapshots[-1])
                    texts = [text for text in now_plain if text not in old_texts]
                    banded = [text for text in banded if text not in old_texts]
                    behind = f"; within the status-bar area: " + " | ".join(quote(text[:40]) for text in banded[:3]) if banded else ""
                    if texts or banded:
                        lines.append(f"{name} newly visible text: " + (" | ".join(quote(text[:40]) for text in texts[:12]) or "none readable") + (f" (+{len(texts) - 12} more)" if len(texts) > 12 else "") + behind)
        name = whole
        worded = any(shot[other].get("txt") for shot in (snapshots[0], snapshots[-1]) for other in ancestors(identifier) if other in shot)
        redraws = [shot[identifier].get("sv") or 0 for shot in snapshots]
        if redraws[-1] > redraws[0] and not worded:
            moving = [slot for slot in range(1, len(redraws)) if redraws[slot] != redraws[slot - 1]]
            lines.append(f"{name} redrew itself {redraws[-1] - redraws[0]} time(s) f{moving[0]}-{moving[-1]}: it paints its own pixels, so what changed inside is not in this tape")
            crops[name] = snapshots[-1][identifier]
        if identifier in built["elements"] and any(shot[identifier].get("d3") for shot in snapshots):
            lines.append(f"{name} is turned in 3D (a flip or perspective): its box values are a flat projection")
        own_text = snapshots[-1][identifier].get("txt")
        clipped = [slot for slot, shot in enumerate(snapshots) if shot[identifier].get("v") is not None and shot[identifier]["v"] <= 0.05]
        if (own_text and clipped and 0 < clipped[0] and clipped[-1] < len(snapshots) - 1 and not recycled and within_screen(snapshots[clipped[0]][identifier]) > 0.5
                and all((shot[identifier].get("v") if shot[identifier].get("v") is not None else 1) > 0.5 for shot in (snapshots[0], snapshots[-1]))):
            lines.append(f"text {quote(own_text[:40])} in {name} is hidden f{clipped[0]}-{clipped[-1]} (clipped or masked away), then shown again")
            qa["hidden"].append((identifier, name, clipped[0], clipped[-1], own_text))
        if identifier in built["riders"]:
            seen = [shot[identifier].get("v") for shot in snapshots]
            owner_box = snapshots[0][built["owner_of"](identifier)], snapshots[-1][built["owner_of"](identifier)]
            scrolled = (owner_box[0].get("ox"), owner_box[0].get("oy")) != (owner_box[1].get("ox"), owner_box[1].get("oy"))
            first_box = snapshots[0][identifier]
            placed = (first_box["x"] < built["clip"].size[0] and first_box["y"] < built["clip"].size[1]
                      and first_box["x"] + first_box["w"] > 0 and first_box["y"] + first_box["h"] > 0)
            if placed and not scrolled and seen[0] is not None and seen[-1] is not None and seen[0] <= 0.05 and seen[-1] >= 0.5 and snapshots[-1][identifier].get("txt"):
                revealed.setdefault(built["owner_of"](identifier), []).append(snapshots[-1][identifier]["txt"])
        if any(shot[identifier].get("mir") for shot in snapshots) and not all(shot[identifier].get("mir") for shot in snapshots):
            flipped = [slot for slot, shot in enumerate(snapshots) if shot[identifier].get("mir")]
            lines.append(f"{name} is mirrored (flipped over) f{flipped[0]}-{flipped[-1]}")
        final = snapshots[-1][identifier]
        if identifier in built["elements"]:
            # Covered by something opaque painted later: it changed, but the user could not see it.
            def cover(shot):
                me, key = on_screen_part(shot[identifier]), built["paint_key"](shot, identifier)
                if (me["w"] < min(1, shot[identifier]["w"]) or me["h"] < min(1, shot[identifier]["h"]) or me["w"] <= 0 or me["h"] <= 0
                        or (me.get("v") is not None and me["v"] <= 0.01)):
                    return None  # (not on the screen at all, or clipped away: nothing needs to cover it)
                for other, o in shot.items():
                    if not solid(o) or o.get("gone") or o["a"] < 0.99 or other == identifier or holds(shot, identifier, other) or holds(shot, other, identifier):
                        continue
                    if covers(o, me) and built["paint_key"](shot, other) > key:
                        return built["layers"][other]["name"]
                return None
            start_cover = cover(snapshots[0]) if snapshots[0][identifier]["a"] > 0.02 else None
            end_cover = cover(snapshots[-1]) if final["a"] > 0.02 and identifier not in built["removed"] else None
            if start_cover and end_cover:
                lines.append(f"{name} is fully covered by {end_cover} the whole time: none of this is visible to the user")
            elif end_cover:
                since = len(snapshots) - 1
                while since > 0 and snapshots[since - 1][identifier]["a"] > 0.02 and cover(snapshots[since - 1]):
                    since -= 1
                lines.append(f"{name} ends fully covered by {end_cover} (from @{since})")
            elif start_cover:
                lines.append(f"{name} starts fully covered by {start_cover} and comes into view")
        if final.get("surf") and final["a"] > 0.02 and identifier in built["elements"] and not worded:
            crops[name] = final
            stands_for = ""
            came = built["born"].get(identifier)
            if final["surf"] == "snapshot" and came:
                # made in the very place of something that was hidden or taken away at that moment
                first_box = snapshots[came][identifier]
                source = next((other for other in sorted(snapshots[came - 1]) if other != identifier and informative(built["layers"][other]["name"])
                               and snapshots[came - 1][other]["a"] > 0.02 and not snapshots[came - 1][other].get("gone")
                               and (snapshots[min(came + 1, len(snapshots) - 1)][other]["a"] <= 0.02 or snapshots[min(came + 1, len(snapshots) - 1)][other].get("gone"))
                               and all(abs(snapshots[came - 1][other][key] - first_box[key]) <= 1 for key in ("x", "y", "w", "h"))), None)
                if source is not None:
                    stands_for = f" (it appeared @{came} exactly where {built['layers'][source]['name']} was, as that was hidden: a picture standing in for it)"
            lines.append(f"{name} is a {final['surf']} surface ({final['w']:g}x{final['h']:g} at {final['x']:g},{final['y']:g}): what it draws is not in this tape{stands_for}")
        if (identifier in built["elements"] and final.get("v") is not None and final["v"] < 0.99 and len({shot[identifier].get("v") for shot in snapshots}) == 1
                and final["v"] < within_screen(final) - 0.04):
            lines.append(f"{name} is {round(final['v'] * 100)}% visible throughout (clipped or masked)")
    for host, inner in built["inside_surface"].items():
        box = snapshots[-1].get(host)
        if box is not None and host not in built["semantic_hosts"]:
            moved_inside = {other for other in built["touched"] if other != host and host in ancestors(other)
                            and not informative(built["layers"][other]["name"])} | set(inner)
            # (the layers a web view composites can be followed even where what they show cannot be read)
            # (from where each layer was first seen to where it was last seen: a web view may fold a
            # layer back into its surface when the motion is over)
            first_of = lambda other: snapshots[min(built["born"].get(other, 0), len(snapshots) - 1)].get(other)
            last_of = lambda other: snapshots[max(0, min(built["removed"].get(other, len(snapshots)) - 1, len(snapshots) - 1))].get(other)
            shifts = [(last_of(other)["x"] - first_of(other)["x"], last_of(other)["y"] - first_of(other)["y"])
                      for other in moved_inside if first_of(other) is not None and last_of(other) is not None
                      and first_of(other)["a"] > 0.02 and last_of(other)["a"] > 0.02]
            far = max(shifts, key=lambda shift: abs(shift[0]) + abs(shift[1]), default=(0, 0))
            # (a layer the surface made for the motion is first seen when the motion is already under way)
            fresh = any(built["born"].get(other, 0) > 0 for other in moved_inside if first_of(other) is not None and last_of(other) is not None
                        and (last_of(other)["x"] - first_of(other)["x"], last_of(other)["y"] - first_of(other)["y"]) == far)
            motion = (f" (something inside it moved by {'at least ' if fresh else ''}{round(far[0], 1):g},{round(far[1], 1):g}"
                      f"{' since it was first sampled, already under way' if fresh else ''})") if abs(far[0]) + abs(far[1]) >= 4 else ""
            lines.append(f"{built['layers'][host]['name']}: {len(moved_inside)} of its internal layers changed, so its content changed{motion}; "
                         f"it is a {box.get('surf') or 'opaque'} surface and what it shows is not in this tape")
            crops[built["layers"][host]["name"]] = box
    def on_screen(box):
        # at least a point of it, not a rounding sliver at the edge
        return (min(box["x"] + box["w"], screen_w) - max(box["x"], 0) >= min(1, box["w"])
                and min(box["y"] + box["h"], screen_h) - max(box["y"], 0) >= min(1, box["h"]) and box["x"] < screen_w and box["y"] < screen_h)

    seen_from = {}

    def first_visible(identifier):
        if identifier not in seen_from:
            seen_from[identifier] = next((slot for slot, shot in enumerate(snapshots) if identifier in shot and not shot[identifier].get("gone")
                                          and shot[identifier]["a"] > 0.02 and on_screen(shot[identifier])), None)
        return seen_from[identifier]

    def painted(shot, identifier):
        """What an element paints besides text and pictures: its own fill, and unnamed filled boxes inside it."""
        solid = lambda box: bool(box.get("bg")) and not (len(box["bg"]) == 8 and box["bg"][6:] == "00") and box["a"] > 0.02 and box["w"] >= 4 and box["h"] >= 4
        parts = [f"fill {shot[identifier]['bg']}"] if solid(shot[identifier]) else []
        nameless = lambda name: not informative(name) or (str(built["platform"]).startswith("web") and name in HTML_TAGS)
        inner = [shot[other]["bg"] for other in sorted(shot) if other != identifier and identifier in ancestors(other) and not shot[other].get("gone")
                 and solid(shot[other]) and not shot[other].get("txt") and nameless(built["layers"][other]["name"])
                 and built["owner_of"](other) == identifier]
        if inner:
            parts.append(f"{len(inner)} filled box(es) ({', '.join(dict.fromkeys(inner))})")
        named = [(built["layers"][other]["name"], shot[other]["bg"]) for other in sorted(shot) if other != identifier and identifier in ancestors(other)
                 and not shot[other].get("gone") and solid(shot[other]) and not shot[other].get("txt") and not nameless(built["layers"][other]["name"])
                 and built["owner_of"](other) == identifier and shot[other]["w"] * shot[other]["h"] >= 0.25 * max(shot[identifier]["w"] * shot[identifier]["h"], 1)]
        parts += [f"{name} filled {bg}" for name, bg in list(dict.fromkeys(named))[:2]]
        return parts

    for owner, texts in revealed.items():
        lines.append(f"{built['names'][owner]} reveals text " + " | ".join(quote(text[:40]) for text in list(dict.fromkeys(texts))[:8])
                     + "".join(f", {part}" for part in painted(snapshots[-1], owner)))

    for holder, parts in built["inner_parts"].items():
        last_shot = snapshots[-1]
        def out_of_sight(identifier):
            box = last_shot[identifier]
            return (identifier in built["removed"] or box.get("gone") or box["a"] <= 0.02 or not on_screen(box)
                    or (box.get("v") is not None and box["v"] <= 0.01))

        # (a recorder stops following what is inside something that has left the screen: such a part's
        # last recorded place is stale, and it is out of sight with whatever holds it)
        unseen_now = [part for part in parts if out_of_sight(part)
                      or any(out_of_sight(other) for other in ancestors(part) if other != part and other in last_shot and other in built["changed"])]
        seen_now = [part for part in parts if part not in unseen_now]
        label = lambda ids: name_span([built["names"][part] for part in ids])
        ends = []
        if unseen_now:
            ends.append(f"{len(unseen_now)} end invisible or gone ({label(unseen_now)})")
        if seen_now:
            placed = "; ".join(f"{built['names'][part]} at {last_shot[part]['x']:g},{last_shot[part]['y']:g} ({last_shot[part]['w']:g}x{last_shot[part]['h']:g})"
                               + (f" a={round(last_shot[part]['a'] * 100)}" if last_shot[part]["a"] < 0.98 else "") for part in seen_now[:4])
            ends.append(f"{len(seen_now)} end visible ({placed}{f'; +{len(seen_now) - 4} more' if len(seen_now) > 4 else ''})")
        lines.append(f"inside {built['names'][holder]}, {len(parts)} parts changed along with it, their paths not listed: " + "; ".join(ends))
    for identifier in built["elements"]:
        first_shot, last_shot = snapshots[0], snapshots[-1]
        if (first_shot[identifier]["a"] <= 0.02 or last_shot[identifier]["a"] <= 0.02 or identifier in built["removed"] or identifier in built["born"]
                or any(scrolls(other) for other in ancestors(identifier))):
            continue
        mine = [other for other in built["riders"] if built["owner_of"](other) == identifier] + [identifier]
        said = lambda shot: {shot[other]["txt"] for other in mine if other in shot and shot[other].get("txt") and not shot[other].get("gone") and shot[other]["a"] > 0.02}
        went, came = said(first_shot) - said(last_shot), said(last_shot) - said(first_shot)
        swapped = [other for other in mine if other in built["born"] and last_shot[other].get("txt") in came]
        if went and came and swapped and not any(f"text {quote(text)}" in line or f"-> {quote(text)}" in line for line in lines for text in came):
            when = min(built["born"][other] for other in swapped)
            lines.append(f"{built['names'][identifier]} text {' | '.join(quote(text[:40]) for text in sorted(went))} -> "
                         f"{' | '.join(quote(text[:40]) for text in sorted(came))} @{when} (shown by a new label element)")
    announced, shown_by, plain_arrivals = {}, {}, {}
    for identifier in sorted(built["elements"], key=lambda identifier: (len(ancestors(identifier)), identifier)):
        faded_in = snapshots[0][identifier]["a"] <= 0.02 and snapshots[-1][identifier]["a"] > 0.02
        came_in = not on_screen(snapshots[0][identifier]) and on_screen(snapshots[-1][identifier]) and snapshots[-1][identifier]["a"] > 0.02
        visits = [slot for slot, shot in enumerate(snapshots) if on_screen(shot[identifier]) and shot[identifier]["a"] > 0.02]
        passed = bool(visits) and not on_screen(snapshots[0][identifier]) and not on_screen(snapshots[-1][identifier])
        if passed:
            inside = [other for other in snapshots[visits[0]] if identifier in ancestors(other)]
            worded = [other for other in reading_order(snapshots[visits[0]], inside) if snapshots[visits[0]][other].get("txt")]
            said = []
            for other in worded:
                # the text may leave the screen before the thing that carries it does
                lit = [slot for slot in visits if other in snapshots[slot] and on_screen(snapshots[slot][other]) and snapshots[slot][other]["a"] > 0.02
                       and (snapshots[slot][other].get("v") is None or snapshots[slot][other]["v"] > 0) and not cover_of(snapshots[slot], other)]
                if lit:
                    span = "" if (lit[0], lit[-1]) == (visits[0], visits[-1]) else f" (f{lit[0]}-{lit[-1]})"
                    said.append(quote(snapshots[visits[0]][other]["txt"][:40]) + span)
            if said:
                lines.append(f"{built['names'][identifier]} is on screen only f{visits[0]}-{visits[-1]}, showing text " + " | ".join(list(dict.fromkeys(said))[:8]))
                qa["flashes"].append({"id": identifier, "from": visits[0], "to": visits[-1], "texts": [snapshots[visits[0]][other]["txt"] for other in worded],
                                      "fills": [], "pushed": False, "passed": True})
        if not (faded_in or came_in):
            continue
        # Something that was not visible before and is now: say what it shows. What arrives inside
        # it later on is not part of its appearance, and is announced when it comes.
        mine = first_visible(identifier)
        inside = [other for other in snapshots[-1] if identifier in ancestors(other) and (
            built["owner_of"](other) == identifier or mine is None or (first_visible(other) is not None and first_visible(other) <= mine + 1))]
        if identifier in built["removed"]:
            continue  # gone again by the end: its story is "visible only fA-B" or "removed", not what it shows now
        inside = [other for other in inside if not snapshots[-1][other].get("gone") and snapshots[-1][other]["a"] > 0.02
                  and (snapshots[-1][other].get("v") is None or snapshots[-1][other]["v"] > 0.01)
                  and (not snapshots[-1][other].get("txt") or (within_screen(snapshots[-1][other]) >= 0.5 and not cover_of(snapshots[-1], other)))]
        def said_by(other):
            """A control's name, or the words it shows when it has no name of its own."""
            label = built["content_name"](other)
            if informative(built["layers"][other]["name"]):
                return label
            words = next((snapshots[-1][inner]["txt"] for inner in reading_order(snapshots[-1], [i for i in snapshots[-1] if other in ancestors(i)])
                          if snapshots[-1][inner].get("txt")), None)
            return f"{label.split('>')[0]}>control holding {quote(words[:24])}" if words else label

        states = [f"{said_by(other)} {snapshots[-1][other]['st']}" for other in reading_order(snapshots[-1], inside)
                  if snapshots[-1][other].get("st") and snapshots[-1][other]["st"] != "unchecked"]
        own_alpha = max(snapshots[-1][identifier]["a"], 0.01)
        dimmed = {snapshots[-1][other]["txt"]: round(100 * snapshots[-1][other]["a"] / own_alpha) for other in inside
                  if snapshots[-1][other].get("txt") and snapshots[-1][other]["a"] / own_alpha < 0.6}
        texts = list(dict.fromkeys(snapshots[-1][other]["txt"] for other in reading_order(snapshots[-1], inside) if snapshots[-1][other].get("txt")))

        def picture(value):
            size = str(value or "").split("#")[0].split("x")
            return len(size) == 2 and all(part.isdigit() for part in size) and min(int(size[0]), int(size[1])) >= 24
        sizes = [str(snapshots[-1][other]["img"]).split("#")[0] for other in sorted(inside) if picture(snapshots[-1][other].get("img"))]
        images = len(sizes)
        shown = " | ".join(quote(text[:40]) for text in texts[:12]) + (f" (+{len(texts) - 12} more)" if len(texts) > 12 else "")
        faint = "; dimmed: " + ", ".join(f"{quote(text[:40])} to {share}%" for text, share in list(dimmed.items())[:4]) if dimmed else ""
        # The same content is said once when a container and something inside it both arrive;
        # two unrelated things that happen to show the same words are both said.
        fills = painted(snapshots[-1], identifier)
        told = announced.setdefault((tuple(texts), images, tuple(fills) if not (texts or images) else ()), [])
        # said already, in full, by a container that arrived no later than this did
        covered = any(set(texts) <= set(shown_by[other]) and (first_visible(other) or 0) >= (mine or 0) - 1
                      for other in shown_by if other in ancestors(identifier) and other != identifier) if texts and not images else False
        if covered:
            continue
        if identifier in built["trackless"] and not (texts or images or fills) and informative(built["layers"][identifier]["name"]):
            plain_arrivals.setdefault(built["born"][identifier], []).append(identifier)
            continue
        shown_by[identifier] = texts[:12]
        if (texts or images or fills) and not any(other in ancestors(identifier) or identifier in ancestors(other) for other in told):
            told.append(identifier)
            where = ""
            if identifier in built["trackless"] and mine is None:
                continue  # (never a whole unit of it on the screen in this burst: nothing was seen arrive)
            if identifier in built["trackless"]:
                # no track above tells when and where this one turned up
                box = snapshots[-1][identifier]
                where = f" @{built['born'][identifier]} at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})"
            hidden_by = cover_of(snapshots[mine], identifier) if mine is not None else None
            if hidden_by:
                clear = next((slot for slot in range(mine, len(snapshots)) if not cover_of(snapshots[slot], identifier, 1)), None)
                where += f" (under {hidden_by}, " + (f"in view from @{clear})" if clear is not None else "and still covered at the end)")
            # (when it comes well after the burst began and no track of its own tells it)
            late = (f"; first visible @{mine}" if mine is not None and identifier not in built["trackless"]
                    and mine >= built["lead"] + 12 else "")
            # (something made below the screen's edge and brought on a frame later is in view only then)
            if identifier in built["trackless"] and mine is not None and mine > built["born"].get(identifier, 0):
                late = f"; first visible @{mine}"
            if texts:
                # (the thing can be there, or its edge on the screen, before any of its text is in view)
                def read_from(other):
                    return next((slot for slot, shot in enumerate(snapshots) if other in shot and not shot[other].get("gone") and shot[other]["a"] > 0.02
                                 and on_screen(shot[other]) and (shot[other].get("v") is None or shot[other]["v"] >= 0.01)), None)
                seen = [read_from(other) for other in inside if snapshots[-1][other].get("txt")]
                seen = [slot for slot in seen if slot is not None]
                arrived = built["born"].get(identifier, 0) if identifier in built["trackless"] else (mine or 0)
                # (and the thing itself must have been in view before its text was: a box whose edge is on
                # the screen while a clip still hides all of it has not arrived either)
                arrived = max(arrived, read_from(identifier) or 0)
                if seen and min(seen) > arrived:
                    late = f"; its text in view from @{min(seen)}"
            # Text that was on the screen the frame before, in the same place, under another holder: the
            # system moved a label from one container to another (a back button's title when a push
            # ends). Nothing new is to be seen, and it is not told as an arrival.
            came = built["born"].get(identifier, 0)
            if texts and came > 0 and not fills:
                earlier = snapshots[came - 1]
                def was_there(other):
                    # (the very same label under its old holder, or another one with the same words)
                    now = snapshots[-1][other]
                    return any((k == other or k not in inside) and box.get("txt") == now.get("txt") and not box.get("gone") and box["a"] > 0.02
                               and on_screen(box) and abs(box["x"] - now["x"]) <= 12 and abs(box["y"] - now["y"]) <= 12 for k, box in earlier.items())
                worded = [other for other in inside if snapshots[-1][other].get("txt")]
                if worded and all(was_there(other) for other in worded):
                    lines.append(f"{built['names'][identifier]} takes over text {shown} @{came} (the same words in the same place under a new holder; a change of their colour or style, if any, is not recorded)")
                    continue
            qa["appears"].append({"id": identifier, "slot": mine if mine is not None else built["born"].get(identifier, 0), "texts": texts,
                                  "images": images, "fills": fills, "late": late})
            lines.append(f"{built['names'][identifier]} {'appears' if faded_in else 'comes onto the screen'}{where} showing " + ", ".join(filter(None, [f"text {shown}" if texts else "", f"{images} image(s) ({'the first 3: ' if images > 3 else ''}{', '.join(sizes[:3])} px)" if images else "", *fills]))
                         + (f"; state: {' | '.join(dict.fromkeys(states[:5]))}" if states else "") + faint + late)
    # A window of its own that turned up on Android (a dialog, a menu): the system dims the screen
    # behind such a window and animates the window in, and the recorder, which reads the app's views,
    # sees neither.
    if str(built["platform"] or "").startswith("android"):
        for identifier, slot in sorted(built["born"].items(), key=lambda item: item[1]):
            box = snapshots[-1].get(identifier)
            if (slot > 0 and box is not None and not box.get("gone") and built["layers"][identifier]["parent"] is None and (box.get("o") or 0) >= 1
                    and box["a"] > 0.02 and box["w"] * box["h"] < 0.9 * screen_w * screen_h):
                lines.append(f"(what arrived @{slot} at {box['x']:g},{box['y']:g} is a window of its own: the system may dim the screen behind it and "
                             f"animate the window in; neither is in this tape, which gives the frame its content was first there)")
                break
    # named things that turned up showing nothing of their own: one line each, or one for a group
    for slot, arrived in sorted(plain_arrivals.items()):
        boxes = [snapshots[-1][identifier] for identifier in arrived]
        if len(arrived) >= 3:
            lines.append(f"{name_span([built['names'][identifier] for identifier in arrived])} appear @{slot}: {len(arrived)} elements within "
                         f"x {min(box['x'] for box in boxes):g}..{max(box['x'] + box['w'] for box in boxes):g}, y {min(box['y'] for box in boxes):g}..{max(box['y'] + box['h'] for box in boxes):g}")
        else:
            lines += [f"{built['names'][identifier]} appears @{slot} at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})" for identifier, box in zip(arrived, boxes)]
    for identifier in built["elements"]:
        gone_from = built["removed"].get(identifier, len(snapshots))
        alphas = [shot[identifier]["a"] if slot < gone_from else 0 for slot, shot in enumerate(snapshots)]
        if alphas[0] <= 0.02 and alphas[-1] <= 0.02 and max(alphas) > 0.5:
            # Shown and gone again inside the burst: a flash. Its content matters most of all.
            bright = [slot for slot, alpha in enumerate(alphas) if alpha > 0.5]
            lit = [slot for slot, alpha in enumerate(alphas) if alpha > 0.02 and on_screen(snapshots[slot][identifier])] or bright
            peak = snapshots[bright[0]]

            def texts_at(shot):
                return list(dict.fromkeys(shot[other]["txt"] for other in reading_order(shot, list(shot)) if identifier in ancestors(other) and shot[other].get("txt")
                                          and not shot[other].get("gone") and shot[other]["a"] > 0.02 and (shot[other].get("v") is None or shot[other]["v"] > 0.01)))
            texts = texts_at(peak)
            # (what it says may change while it shows, or while it blinks out between showings: a countdown's 3, 2, 1)
            sequence = []
            for slot in lit:
                said = texts_at(snapshots[slot])
                if said and (not sequence or said != sequence[-1][1]):
                    sequence.append((slot, said))
            if len(sequence) > 1:
                texts_part = "text " + ", then ".join(" | ".join(quote(text[:40]) for text in said[:4]) + (f" from f{slot}" if index else "")
                                                      for index, (slot, said) in enumerate(sequence[:8]))
                parts = [texts_part] + painted(peak, identifier)
            else:
                parts = ([("text " + " | ".join(quote(text[:40]) for text in texts[:8]))] if texts else []) + painted(peak, identifier)
            shown = (" showing " + ", ".join(parts)) if parts else ""
            left = ", then removed" if identifier in built["removed"] else ""
            pushed = False
            if identifier in built["removed"] and len(lit) > 12:
                # a list drops what is pushed out of view: gone from the tree, but still there further down or up
                last_box = snapshots[min(lit[-1] + 1, len(snapshots) - 1)][identifier] if lit[-1] + 1 < gone_from else snapshots[lit[-1]][identifier]
                moved_out = max(abs(snapshots[lit[-1]][identifier][key] - snapshots[lit[0]][identifier][key]) for key in ("x", "y")) >= 20
                pushed = moved_out and within_screen(snapshots[gone_from - 1][identifier]) < 0.99
            qa["flashes"].append({"id": identifier, "from": lit[0], "to": lit[-1], "texts": [text for _, said in sequence for text in said] or texts,
                                  "fills": painted(peak, identifier), "pushed": pushed, "passed": False})
            if pushed:
                lines.append(f"{built['names'][identifier]} was on screen f{lit[0]}-{lit[-1]}, then pushed out of view and dropped from the tree "
                             f"(still part of the list, not on screen){shown}")
            else:
                lines.append(f"{built['names'][identifier]} is visible only f{lit[0]}-{lit[-1]} ({len(lit)} frame(s)){left}{shown}")
    # The same element under a new identifier (a navigation bar that takes the next screen's name): the
    # recorder ends the old id and starts a new one in the same place, holding what the old one held.
    renamed = {}
    for identifier, slot in built["removed"].items():
        if identifier not in built["elements"] or slot < 1:
            continue
        was = snapshots[slot - 1][identifier]
        for other, came in built["born"].items():
            if other == identifier or abs(came - slot) > 1 or other not in built["names"]:
                continue
            now = snapshots[min(max(came, slot), len(snapshots) - 1)][other]
            if (built["layers"][other]["name"] != built["layers"][identifier]["name"] and informative(built["layers"][other]["name"])
                    and informative(built["layers"][identifier]["name"]) and was.get("p") == now.get("p")
                    and all(abs(was[key] - now[key]) <= 1 for key in ("x", "y", "w", "h"))
                    and any(holds(snapshots[slot - 1], identifier, kid) and holds(snapshots[min(slot + 1, len(snapshots) - 1)], other, kid)
                            and not snapshots[min(slot + 1, len(snapshots) - 1)][kid].get("gone") for kid in snapshots[slot - 1])):
                renamed[identifier] = other
                break
    for identifier, slot in sorted(built["removed"].items(), key=lambda item: item[1]):
        if identifier not in built["elements"] or identifier in built["summarised"]:
            continue  # (the summary of inner parts already says which of them are gone)
        label = built["names"][identifier]
        if identifier in renamed:
            other = built["names"][renamed[identifier]]
            told = f"{label} is called {other} from @{slot} (the same element under a new identifier: what it held stays in it)"
            arrival = next((index for index, line in enumerate(lines) if line.startswith((f"{other} appears ", f"{other} comes onto the screen "))), None)
            if arrival is not None and " showing " in lines[arrival]:
                lines[arrival] = told + ", now showing " + lines[arrival].split(" showing ", 1)[1]
            else:
                lines.append(told)
            continue
        if label.endswith("(its container)") or " holding " in label:
            carried_name = label.split(" (its container)")[0]
            held = [rider for rider in built["riders"] if built["owner_of"](rider) == identifier and informative(built["layers"][rider]["name"])]
            # the very elements it held, not others that happen to carry the same names on another screen
            alive = any(not snapshots[-1][rider].get("gone") and snapshots[-1][rider]["a"] > 0.02 for rider in held)
            # what it held may be put back a frame later, after this burst: only the settled screen can say it is gone
            later = label.endswith("(its container)") and carried_name in built["names_soon_after"]
            if not held and label.endswith("(its container)"):
                alive = any(not box.get("gone") and (box.get("name") or built["layers"][other]["name"]).split(".")[0] == carried_name and box["a"] > 0.02
                            for other, box in snapshots[-1].items())
            if label.endswith("(its container)"):
                fate = (f"{carried_name} itself stays on screen" if alive else f"{carried_name} is taken off with it and put back on screen a moment later" if later
                        else f"{carried_name} is no longer on screen either")
                kind = "temporary wrapper" if identifier in built["born"] else "container"
                lines.append(f"the {kind} around {carried_name} was removed @{slot}; {fate}")
            else:
                fate = "some of what it held is still on screen" if alive or later else "nothing of what it held is on screen any more"
                lines.append(f"{label} was removed @{slot}; {fate}")
        else:
            lines.append(f"{label} removed from the screen @{slot}")
    for identifier, came in sorted(built["born"].items()):
        # a snapshot put inside something that moves: from then on a picture of its content is what is seen
        shot = snapshots[min(came, len(snapshots) - 1)]
        holder = built["owner_of"](identifier)
        if (came > 0 and shot.get(identifier, {}).get("surf") == "snapshot" and holder != identifier and holder in built["names"]
                and holder in shot and all(abs(shot[identifier][key] - shot[holder][key]) <= 1 for key in ("x", "y", "w", "h"))):
            lines.append(f"{built['names'][holder]} shows a picture of its content from @{came} (a snapshot the system put in place of the live views: the picture is what moves)")
    told_carried = set()
    for identifier, text, begin, end, first_box, last_box, slot in built["carried_texts"]:
        holder = built["label"](identifier).split(">")[0]
        if (holder, text) in told_carried:
            continue  # (a helper inside a helper carries the same text)
        told_carried.add((holder, text))
        # (where it was last in view is not where it stays: it goes out of sight there, and the helper
        # that carries it is thrown away later)
        left_view = ", where it goes out of sight; its" if slot - end > 2 else " on a"
        lines.append(f"inside {holder}, the text {quote(text[:40])} travels from {first_box['x']:g},{first_box['y']:g} to {last_box['x']:g},{last_box['y']:g} "
                     f"f{begin}-{end}{left_view} transition helper {'is' if slot - end > 2 else 'that is'} removed @{slot}")
    for identifier in sorted(built["loops"]):
        gone_at = built["removed"].get(identifier)
        if gone_at and identifier in snapshots[gone_at - 1] and snapshots[gone_at - 1][identifier]["a"] > 0.02 and on_screen(snapshots[gone_at - 1][identifier]):
            # something that kept animating is taken away (a spinner dismissed), often shrinking first
            first_box, last_box = next(shot[identifier] for shot in snapshots if identifier in shot), snapshots[gone_at - 1][identifier]
            shrank = (f" after shrinking from {first_box['w']:g}x{first_box['h']:g} to {last_box['w']:g}x{last_box['h']:g}"
                      if last_box["w"] * last_box["h"] < 0.5 * first_box["w"] * first_box["h"] else "")
            lines.append(f"{built['label'](identifier).replace('_UIRefreshControlModernReplicatorView', 'pull-to-refresh spinner')} (which kept animating) is removed @{gone_at}{shrank}")
            qa["loops_removed"].append((identifier, gone_at))
    for identifier in sorted(built["loops"]):
        box = snapshots[-1].get(identifier)
        if (box is None or box.get("gone") or box["a"] <= 0.02 or not informative(built["layers"][identifier]["name"])
                or not all(identifier in shot for shot in snapshots) or not on_screen(box)):
            continue
        hidden_by = cover_of(snapshots[-1], identifier)
        if hidden_by and not cover_of(snapshots[0], identifier):
            since = len(snapshots) - 1
            while since > 0 and cover_of(snapshots[since - 1], identifier):
                since -= 1
            lines.append(f"{built['layers'][identifier]['name']} (which keeps animating) is fully covered by {hidden_by} from @{since}")
    for identifier, (away, back) in sorted(((identifier, span) for identifier, spans in built["returned"].items() for span in spans), key=lambda item: item[1]):
        if identifier in built["elements"] and back - away >= 1:
            box = snapshots[back][identifier]
            lines.append(f"{built['names'][identifier]} was off the screen from @{away} and is back @{back} at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})")
            qa["returned"].append((identifier, away, back))
    return list(dict.fromkeys(lines))


def pixel_change(old, new, box, scale):
    """What differs between two pictures of one region, in words: where its pixels changed and
    from which colour to which; a patch that left one place and turned up in another is said to
    have moved. Endpoints only: what happened in between is not in the pictures."""
    a, b = np.asarray(old.convert("RGB"), dtype=int), np.asarray(new.convert("RGB"), dtype=int)
    if a.shape != b.shape or a.size == 0:
        return ""
    mask = np.abs(a - b).max(axis=2) > 24
    faint = np.abs(a - b).max(axis=2) > 8  # changed at all (beyond what a picture's own noise does)
    if mask.mean() < 0.002:
        return ""
    cell = max(2, round(4 * scale))  # cells of about 4 units
    rows, columns = mask.shape[0] // cell, mask.shape[1] // cell
    if rows < 1 or columns < 1:
        return ""
    grid = mask[:rows * cell, :columns * cell].reshape(rows, cell, columns, cell).mean(axis=(1, 3)) > 0.25
    seen, parts = np.zeros_like(grid), []
    for row, column in zip(*np.nonzero(grid)):
        if seen[row, column]:
            continue
        stack, cells = [(row, column)], []
        seen[row, column] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < rows and 0 <= nc < columns and grid[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    stack.append((nr, nc))
        top, left = min(r for r, _ in cells), min(c for _, c in cells)
        bottom, right = max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1
        window = (slice(top * cell, bottom * cell), slice(left * cell, right * cell))
        changed = mask[window]
        if changed.sum() < 4:
            continue

        def colours(picture):
            """The colours really there among the changed pixels, most common first: (rrggbb, share).
            (A middle value per channel would name a colour nobody drew when two colours share the place.)"""
            pixels = picture[window][changed]
            bins, counts = unique_rows(pixels // 16, return_counts=True)
            found = []
            for index in np.argsort(-counts, kind="stable")[:2]:  # (stable: equal counts in the same order on every machine)
                members = pixels[(pixels // 16 == bins[index]).all(axis=1)]
                found.append(("%02x%02x%02x" % tuple(int(np.median(members[:, channel])) for channel in range(3)), counts[index] / len(pixels)))
            return found
        # The place itself, to the pixel: the cells only find it. Its edge is soft (a rounded or
        # slanted outline changes a row of pixels by less than its inside, and a thin edge fills
        # less than a quarter of a cell), so the box is that of every pixel that changed at all
        # within one cell around the cells found.
        outer = (slice(max(0, (top - 1) * cell), min(mask.shape[0], (bottom + 1) * cell)), slice(max(0, (left - 1) * cell), min(mask.shape[1], (right + 1) * cell)))
        rows_changed, columns_changed = np.nonzero(faint[outer])
        rows_changed, columns_changed = rows_changed + outer[0].start, columns_changed + outer[1].start
        was, now = colours(a), colours(b)
        parts.append({"cells": len(cells), "x": box["x"] + columns_changed.min() / scale, "y": box["y"] + rows_changed.min() / scale,
                      "w": (columns_changed.max() + 1 - columns_changed.min()) / scale, "h": (rows_changed.max() + 1 - rows_changed.min()) / scale,
                      "was": was[0][0], "now": now[0][0], "was_all": was, "now_all": now})
    if not parts:
        return ""
    parts.sort(key=lambda part: -part["cells"])
    apart = lambda one, other: sum(abs(int(one[k:k + 2], 16) - int(other[k:k + 2], 16)) for k in (0, 2, 4))
    where = lambda part: f"{part['x']:.0f},{part['y']:.0f} ({part['w']:.0f}x{part['h']:.0f})"
    if len(parts) >= 2:
        first, second = parts[0], parts[1]
        if (0.6 <= first["cells"] / second["cells"] <= 1.7 and apart(first["now"], second["was"]) < 60 and apart(first["was"], second["now"]) < 60
                and apart(first["was"], first["now"]) >= 60):
            # one place lost a colour that the other gained: the same patch, somewhere else. The patch
            # is the colour that stands out from what did not change around it; it "came" where it is now.
            still = ~mask
            ground = "%02x%02x%02x" % tuple(int(np.median(b[still][:, channel])) for channel in range(3)) if still.any() else first["was"]
            came, left_from = (first, second) if apart(first["now"], ground) >= apart(second["now"], ground) else (second, first)
            return f"a {came['now']} patch moved from {where(left_from)} to {where(came)}"
    share = round(100 * mask.mean())
    sizeable = [part for part in parts if part["cells"] >= 0.3 * parts[0]["cells"]]

    def named(found):
        """One colour when it holds most of the place, two when they share it, else that there are many."""
        if found[0][1] >= 0.6 or len(found) == 1:
            return found[0][0]
        if found[0][1] + found[1][1] >= 0.6 and found[1][1] >= 0.2:
            return f"{found[0][0]} and {found[1][0]}"
        return f"many colours (most of all {found[0][0]})"
    told = f"its pixels changed in {where(parts[0])}, from {named(parts[0]['was_all'])} to {named(parts[0]['now_all'])}"
    if len(sizeable) >= 2:
        told += f", and in {where(parts[1])}, from {named(parts[1]['was_all'])} to {named(parts[1]['now_all'])}"
    if len(parts) > min(len(sizeable), 2):
        told += f", and in {len(parts) - min(len(sizeable), 2)} smaller or further place(s)"
    return told + f" ({share}% of its box differs)"


def write_crops(run, crops, scale):
    """Cuts the boxes the tape could not describe out of the settled screenshot, small enough to be cheap."""
    shot = run / "final.png"
    if not crops or not shot.exists():
        return []
    from PIL import Image
    image = Image.open(shot)
    folder = run / "crops"
    folder.mkdir(exist_ok=True)
    lines = []
    for name, box in crops.items():
        left, top = max(0, box["x"] * scale), max(0, box["y"] * scale)
        right, bottom = min(image.width, (box["x"] + box["w"]) * scale), min(image.height, (box["y"] + box["h"]) * scale)
        if right - left < 4 or bottom - top < 4:
            continue
        region = (round(left), round(top), round(right), round(bottom))
        piece = image.crop(region)
        piece.thumbnail((240, 240))
        stem = "".join(c if c.isalnum() else "_" for c in name)
        path = folder / (stem + ".png")
        piece.convert("RGB").save(path)
        cost = round(piece.width * piece.height / 750)
        earlier, change = None, ""
        if (run / "before.png").exists():
            was = Image.open(run / "before.png")
            if was.size == image.size:
                old = was.crop(region)
                change = pixel_change(old, image.crop(region), box, scale)
                old.thumbnail((240, 240))
                from PIL import ImageChops
                if ImageChops.difference(old.convert("L"), piece.convert("L")).getbbox():
                    earlier = folder / (stem + "_before.png")
                    old.convert("RGB").save(earlier)
        if earlier:
            lines.append(f"crops of {name} before and after: {earlier.relative_to(run)}, {path.relative_to(run)} ({piece.width}x{piece.height} px each, ~{cost} tokens each)"
                         f" (both show the place it has at the end: {box['w']:g}x{box['h']:g} at {box['x']:g},{box['y']:g})"
                         + (f"; between the two pictures {change}" if change else ""))
        else:
            lines.append(f"crop of {name} as it ended: {path.relative_to(run)} ({piece.width}x{piece.height} px, ~{cost} tokens)")
    return lines


def explained_boxes(ledger, built):
    """Where the ledger says something changed, at the start and the end of a burst."""
    boxes = []
    for identifier in set(built["changed"]) | ledger.loops:
        for shot in (built["snapshots"][0], built["snapshots"][-1]):
            box, owner = shot.get(identifier), identifier
            # a layer with no size of its own (a shape layer) draws inside its parent
            while box is not None and (box["w"] < 1 or box["h"] < 1) and ledger.layers[owner]["parent"] in shot:
                owner = ledger.layers[owner]["parent"]
                box = shot[owner]
            if box is not None:
                turn = math.radians(box.get("r") or 0)
                if turn or box.get("d3") or box.get("mir"):
                    half_w = (abs(box["w"] * math.cos(turn)) + abs(box["h"] * math.sin(turn))) / 2
                    half_h = (abs(box["w"] * math.sin(turn)) + abs(box["h"] * math.cos(turn))) / 2
                    reach = max(half_w, half_h, box["w"] / 2, box["h"] / 2)
                    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
                    boxes.append((cx - reach, cy - reach, 2 * reach, 2 * reach))
                else:
                    boxes.append((box["x"], box["y"], box["w"], box["h"]))
    for shot in (built["snapshots"][0], built["snapshots"][-1]):
        for identifier, box in shot.items():
            if box.get("surf") and (identifier in built["inside_surface"] or identifier in built["changed"]):
                boxes.append((box["x"], box["y"], box["w"], box["h"]))
    return boxes


def witness(run, ledger, explained, final_state, action=None):
    """Compares the screen before the action with the settled screen. Whatever changed outside the
    boxes the ledger accounts for is reported, with a crop: a system prompt, web or video content,
    a self-drawn view. This is what keeps the tape from saying "nothing happened" when something did."""
    before, final = run / "before.png", run / "final.png"
    if not (before.exists() and final.exists()):
        return ["(no before/after screenshots: nothing checks this tape against the pixels)"]
    stamp = run / "before.t"
    try:
        taken = float(stamp.read_text())
    except (OSError, ValueError):
        taken = None  # no time was written for the picture (or the file is damaged)
    if action is not None and taken is not None and taken > action:
        # A picture taken once the action had begun would hide exactly the change it is there to catch.
        return ["(the \"before\" screenshot was taken after the action began: nothing checks this tape against the pixels)"]
    from PIL import Image, ImageChops
    try:
        first, last = Image.open(before).convert("L"), Image.open(final).convert("L")
    except OSError:
        return ["(a screenshot could not be read: nothing checks this tape against the pixels)"]
    if first.size != last.size:
        return []
    stale = []
    if action is not None and taken is not None:
        if any(taken < tick["t"] < action - 0.05 and changed_ids(tick) - ledger.loops for tick in ledger.ticks):
            # (the picture then is not the screen the action started from)
            stale = [f'(the "before" picture was taken {round((action - taken) * 1000)} ms before the action and the app\'s layers changed in between: '
                     f"what differs between the pictures, and any \"before\" crop, may predate the action)"]
    width, height = ledger.header["screen"]
    scale = last.width / width
    cell = 8
    columns, rows = math.ceil(width / cell), math.ceil(height / cell)
    differs = np.asarray(ImageChops.difference(first, last).resize((columns, rows), Image.BOX), dtype=float) > 5
    differs[: 54 // cell, :] = False  # the status bar's clock and indicators change on their own
    for x, y, w, h in explained:
        differs[max(0, int((y - 4) // cell)): int((y + h + 4) // cell) + 1, max(0, int((x - 4) // cell)): int((x + w + 4) // cell) + 1] = False
    share = differs.mean()
    ledger.qa_pixels = {"share": float(share), "regions": []}  # (for the QA summary only)

    def before_the_action():
        """For the QA summary, when the "before" picture is stale: the pixels as above, with the places of what the
        layers changed between the picture and the action also accounted for (that change is not the action's)."""
        if not stale:
            return
        then, now = state_before(ledger, taken), state_before(ledger, action - 0.05)
        moved = set().union(*[changed_ids(tick) for tick in ledger.ticks if taken < tick["t"] < action - 0.05]) - ledger.loops
        mask = differs.copy()
        for state in (then, now):
            for identifier in sorted(moved & set(state)):
                x, y, w, h = (state[identifier].get(key) or 0 for key in ("x", "y", "w", "h"))
                mask[max(0, int((y - 4) // cell)): int((y + h + 4) // cell) + 1, max(0, int((x - 4) // cell)): int((x + w + 4) // cell) + 1] = False
        ledger.qa_pixels = {"share": float(mask.mean()), "regions": [region[:5] for region in regions(mask)]}

    def regions(mask):
        """The changed regions of a mask (cells joined side by side, 6 or more): (left, top, width, height, where, inside),
        inside the deepest layer that contains the region (where to look), or None."""
        found, seen = [], np.zeros_like(mask)
        for row, column in zip(*np.nonzero(mask)):
            if seen[row, column]:
                continue
            stack, cells = [(row, column)], []
            seen[row, column] = True
            while stack:
                r, c = stack.pop()
                cells.append((r, c))
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= nr < rows and 0 <= nc < columns and mask[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
            if len(cells) < 6:
                continue
            top, left = min(r for r, _ in cells) * cell, min(c for _, c in cells) * cell
            bottom, right = (max(r for r, _ in cells) + 1) * cell, (max(c for _, c in cells) + 1) * cell
            # Thin slivers in the system's own bands are its chrome: the home indicator, the island, status items.
            safe_top, _, safe_bottom, _ = ledger.safe or (62, 0, 34, 0)
            if bottom - top <= 16 and (bottom <= safe_top + 8 or top >= height - safe_bottom - 2):
                continue
            inside, area = None, None
            for identifier, box in final_state.items():
                if box["a"] > 0.02 and box["x"] <= left + cell and box["y"] <= top + cell and box["x"] + box["w"] >= right - cell and box["y"] + box["h"] >= bottom - cell:
                    if area is None or box["w"] * box["h"] <= area:
                        inside, area = identifier, box["w"] * box["h"]
            where = ""
            if inside is not None:
                where = f" inside {ledger.label(inside)}" + (f", a {final_state[inside]['surf']} surface" if final_state[inside].get("surf") else "")
            found.append((left, top, right - left, bottom - top, where, inside))
        return found
    if share > 0.3:
        before_the_action()
        piece = Image.open(final)
        piece.thumbnail((384, 384))
        folder = run / "crops"
        folder.mkdir(exist_ok=True)
        piece.convert("RGB").save(folder / "screen.png")
        return [f"About {round(share * 100)}% of the screen changed in places where no layer of the app changed: a system prompt, another app, or content "
                f"the recorder cannot see. Crop of the whole screen: crops/screen.png ({piece.width}x{piece.height} px, ~{round(piece.width * piece.height / 750)} tokens)"] + stale
    lines, hosts = [], {}
    for left, top, w, h, where, inside in regions(differs):
        right, bottom = left + w, top + h
        if inside is not None and final_state[inside].get("surf"):
            hosts[inside] = final_state[inside]
        region = (round(left * scale), round(top * scale), round(right * scale), round(bottom * scale))
        piece, earlier = Image.open(final).crop(region), Image.open(before).crop(region)
        piece.thumbnail((384, 384))
        earlier.thumbnail((384, 384))
        folder = run / "crops"
        folder.mkdir(exist_ok=True)
        path, path_before = folder / f"unexplained_{left}_{top}.png", folder / f"unexplained_{left}_{top}_before.png"
        piece.convert("RGB").save(path)
        earlier.convert("RGB").save(path_before)
        what = f"The pixels at {left},{top} {right - left}x{bottom - top} changed{where}, but no layer the recorder tracks did"
        ledger.qa_pixels["regions"].append((left, top, right - left, bottom - top, where))
        lines.append(((right - left) * (bottom - top), f"{what}. Crops before and after: {path_before.relative_to(run)}, {path.relative_to(run)} ({piece.width}x{piece.height} px each, ~{round(piece.width * piece.height / 750)} tokens each)"))
    lines.sort(reverse=True)
    before_the_action()
    summed = []
    for identifier, box in hosts.items():
        # the surface as a whole, in words: a patch that left one of those regions for another has moved
        region = tuple(round(value * scale) for value in (max(box["x"], 0), max(box["y"], 0), min(box["x"] + box["w"], width), min(box["y"] + box["h"], height)))
        if region[2] - region[0] >= 8 and region[3] - region[1] >= 8:
            change = pixel_change(Image.open(before).crop(region), Image.open(final).crop(region), dict(box, x=max(box["x"], 0), y=max(box["y"], 0)), scale)
            if change:
                summed.append(f"Inside {ledger.label(identifier)}, between the two pictures {change}")
    return [line for _, line in lines[:3]] + ([f"{len(lines) - 3} smaller unexplained regions not listed"] if len(lines) > 3 else []) + summed + stale


def pixel_text(run, ledger, final_state):
    """What text recognition read in the settled screenshot (`final.ocr.json`, written by build/ocr),
    set against the tree: drawn text that no element accounts for, tree text that was not read, and
    text whose colour changed since the "before" picture. This is the second witness for content:
    it knows nothing of the app, so it also reads what a runtime hides (glyphs under a SwiftUI
    label, a hint, a canvas, a system prompt)."""
    import re
    path = run / "final.ocr.json"
    if not path.exists():
        return []
    try:
        read = json.load(open(path, encoding="utf-8"))
    except ValueError:
        return []
    width, height = ledger.header["screen"]
    scale = read["size"][0] / width if read.get("size") else 1
    band = ledger.safe[0] if ledger.safe else 0
    android = str(ledger.header.get("platform", "")).startswith("android")
    if not band and android:
        # (Android reports no band: where the app's first window begins below the status bar, what is above is the system's)
        roots = [box for identifier, box in final_state.items() if ledger.layers.get(identifier, {}).get("parent") is None and box.get("w", 0) >= 0.9 * width]
        band = min((box["y"] for box in roots), default=0)
    # the height of the system's status bar where its clock and battery are drawn, even over an app drawn edge to edge
    clock_band = max(band, 36 if android else 24)
    tokens = lambda text: [token for token in re.findall(r"[^\W_]+", str(text).lower()) if len(token) >= 2]

    def to_points(line):
        return dict(line, x=line["x"] / scale, y=line["y"] / scale, w=line["w"] / scale, h=line["h"] / scale)

    drawn = [to_points(line) for line in read.get("lines", []) if line.get("conf", 0) >= 0.3 and tokens(line["txt"])]
    # (the system's own clock and indicators are not the app's)
    drawn = [line for line in drawn if not (line["y"] + line["h"] / 2 < clock_band and not re.search(r"[^\W\d_]", line["txt"]))
             and not (band and line["y"] + line["h"] <= band)]
    # (nor is the system keyboard, where it is up at the end: its keys and suggestions are text too)
    keyboards = [event for event in ledger.events if event["kind"] == "keyboard"]
    over_keys = []
    if keyboards and keyboards[-1].get("show"):
        top = keyboards[-1]["to"][1]
        # (but a sentence drawn there is no key: the system puts tips and prompts over its keyboard)
        over_keys = [line for line in drawn if line["y"] + line["h"] / 2 >= top and len(tokens(line["txt"])) >= 3 and line.get("conf", 0) >= 0.5]
        drawn = [line for line in drawn if line["y"] + line["h"] / 2 < top]

    def painted(identifier):
        if identifier in final_state and stacking_key(final_state[identifier]) is not None:
            return stacking_key(final_state[identifier])
        path, hops = [], 0
        while identifier is not None and hops < 64:
            path.append(final_state[identifier].get("o", 0) if identifier in final_state else 0)
            identifier, hops = ledger.layers.get(identifier, {}).get("parent"), hops + 1
        return tuple(reversed(path))

    def shows(identifier, box):
        """On the screen, not transparent, not clipped away, and nothing opaque or blurring over it."""
        if box.get("a", 0) <= 0.02 or box["w"] <= 0 or box["h"] <= 0 or (box.get("v") is not None and box["v"] <= 0.05):
            return False
        left, top = max(box["x"], 0), max(box["y"], 0)
        part = dict(box, x=left, y=top, w=min(box["x"] + box["w"], width) - left, h=min(box["y"] + box["h"], height) - top)
        if part["w"] < 1 or part["h"] < 1 or part["w"] * part["h"] < 0.5 * box["w"] * box["h"]:
            return False
        key = painted(identifier)
        return not any(solid(o) and o.get("a", 0) >= 0.99 and other != identifier and identifier not in ledger.ancestors(other)
                       and other not in ledger.ancestors(identifier) and covers(o, part) and painted(other) > key
                       for other, o in final_state.items())

    worded = {identifier: box for identifier, box in final_state.items() if box.get("txt") and shows(identifier, box)
              and not any(part in box.get("name", "") for part in KEYBOARD_CHROME)}
    # the elements that say something themselves (a holder repeats what its parts say)
    leaves = {identifier: box for identifier, box in worded.items()
              if not any(identifier in ledger.ancestors(other) and other != identifier for other in worded)}
    # (turned, mirrored or tilted text is not something recognition reads: nothing is claimed about it)
    tilted = lambda box: bool(box.get("mir") or box.get("d3")) or abs(((box.get("r") or 0) + 180) % 360 - 180) > 10
    askew_ids = {identifier for identifier in leaves
                 if any(tilted(final_state[other]) for other in ledger.ancestors(identifier) if other in final_state)}
    askew = lambda box: any(box is leaves[identifier] for identifier in askew_ids)
    whole = lambda box: box["x"] >= -0.5 and box["y"] >= -0.5 and box["x"] + box["w"] <= width + 0.5 and box["y"] + box["h"] <= height + 0.5
    import difflib
    alike = lambda a, b: a == b or (len(a) >= 4 and a in b) or (len(b) >= 4 and b in a) or difflib.SequenceMatcher(None, a, b).ratio() >= 0.6
    long_words = lambda text: [word for word in tokens(text) if len(word) >= 3]
    cut = lambda box: str(box["txt"]).endswith("...")  # (the recorder keeps 80 characters of a text)

    def overlap_share(line, box, slack=0):
        w = min(line["x"] + line["w"], box["x"] + box["w"] + slack) - max(line["x"], box["x"] - slack)
        h = min(line["y"] + line["h"], box["y"] + box["h"] + slack) - max(line["y"], box["y"] - slack)
        return max(0.0, w) * max(0.0, h) / max(line["w"] * line["h"], 1e-6)

    # 0. text drawn over the app that is in none of its layers: a system toast, a window of another app. Lines read
    # surely (0.9), new since the "before" picture, that match no element's text by words, and that no surface the
    # recorder cannot look into draws (a page, a film); one of 3 words or more starts a block, lines of the same block
    # (aligned with it, one under the other) join it. They are given to no element: the place of an element under
    # them says nothing of what drew them.
    foreign = []
    earlier = run / "before.ocr.json"
    try:
        was = [to_points(line) for line in json.load(open(earlier, encoding="utf-8")).get("lines", [])] if earlier.exists() else None
    except ValueError:
        was = None
    # (Android only: a toast or a window of the system draws outside the app's layers there; a page or an iOS app
    # draws text the tree may lack, and that is said below as ever)
    if was is not None and android:
        import unicodedata
        plain = lambda text: unicodedata.normalize("NFKC", str(text))  # (mathematical bold letters are letters)
        said = lambda line: long_words(plain(line["txt"])) or tokens(plain(line["txt"]))
        matches = lambda words, text: bool(words) and sum(1 for word in words if any(alike(word, other) for other in tokens(plain(text)))) >= 0.6 * len(words)
        # (the recogniser misreading an element's own text, read where that text is: a box of about the line's
        # height with letters alike; or a later line of a long text the recorder cut short, wholly inside its box)
        misread = lambda line: any(
            overlap_share(line, box, 2) >= 0.5 and len(re.findall(r"[^\W\d_]", box["txt"])) >= 3 and box["h"] <= 3 * line["h"]
            and difflib.SequenceMatcher(None, plain(line["txt"]).lower(), plain(box["txt"]).lower()).ratio() >= 0.35
            or (cut(box) and overlap_share(line, box, 2) >= 0.9 and box["h"] >= 2 * line["h"])
            or (askew(box) and overlap_share(line, box, 4) >= 0.3) for box in leaves.values())  # (turned text is read badly)
        texts = [box["txt"] for box in final_state.values() if box.get("txt")]
        # (the later lines of a long text the recorder cut short are its own when its beginning is read too, in its box)
        begun = [box for box in final_state.values() if box.get("txt") and cut(box)
                 and any(len(long_words(line["txt"])) >= 2 and overlap_share(line, box, 4) >= 0.5 and matches(said(line), box["txt"]) for line in drawn)]
        hidden_surfaces = [box for identifier, box in final_state.items() if box.get("surf") and box.get("a", 0) > 0.02
                           and not any(identifier in ledger.ancestors(other) and other != identifier and inner.get("txt") for other, inner in final_state.items())]
        inside = lambda line, box: box["x"] <= line["x"] + line["w"] / 2 <= box["x"] + box["w"] and box["y"] <= line["y"] + line["h"] / 2 <= box["y"] + box["h"]
        # (and text drawn in a picture, an album's cover or a poster: one where no text of the app is painted over it there)
        pictures = [(identifier, box) for identifier, box in final_state.items() if box.get("img") and box.get("a", 0) > 0.02 and shows(identifier, box)]
        in_picture = lambda line: any(inside(line, box) and not any(
            other_box.get("txt") and other != identifier and overlap_share(line, other_box) > 0 and painted(other) > painted(identifier)
            for other, other_box in final_state.items()) for identifier, box in pictures)
        unknown = [line for line in drawn if line.get("conf", 0) >= 0.9 and any(word.isalpha() for word in said(line))
                   and not any(matches(said(line), old["txt"]) for old in was if old.get("conf", 0) >= 0.3)
                   and not any(matches(said(line), text) for text in texts)
                   # (nor the words of the elements it lies over, together: the recogniser joins two texts that meet)
                   and not matches(said(line), " ".join(box["txt"] for box in final_state.values() if box.get("txt") and overlap_share(line, box, 12) > 0))
                   and not any(overlap_share(line, box, 4) >= 0.5 for box in begun)
                   and not any(inside(line, box) for box in hidden_surfaces) and not in_picture(line) and not misread(line)]
        # (a block starts where a toast is drawn: across the middle of the screen, in its lower half)
        seeds = sorted((line for line in unknown if sum(1 for word in long_words(plain(line["txt"])) if word.isalpha()) >= 3
                        and abs(line["x"] + line["w"] / 2 - width / 2) <= 0.12 * width and line["y"] >= 0.5 * height), key=lambda line: line["y"])
        blocks, rest = [], sorted(unknown, key=lambda line: line["y"])
        for seed in seeds:
            if not any(line is seed for line in rest):
                continue  # (a line of a block already made)
            block = [seed]
            blocks.append(block)
            rest = [line for line in rest if line is not seed]
            grown = True
            while grown:
                grown = False
                for line in list(rest):
                    if any(0.7 <= line["h"] / max(member["h"], 1e-6) <= 1.4
                           and (abs(line["x"] - member["x"]) <= 8 or abs(line["x"] + line["w"] / 2 - member["x"] - member["w"] / 2) <= 8)
                           and (0 <= line["y"] - member["y"] - member["h"] <= member["h"] or 0 <= member["y"] - line["y"] - line["h"] <= member["h"])
                           for member in block):
                        block.append(line)
                        rest.remove(line)
                        grown = True
            block.sort(key=lambda line: (line["y"], line["x"]))
        foreign = [line for block in blocks for line in block]
        ledger.qa_foreign = [(" ".join(" ".join(line["txt"].split()) for line in block), block[0]["x"], block[0]["y"]) for block in blocks]
        drawn = [line for line in drawn if not any(line is other for other in foreign)]

    owned, loose = {}, []
    for line in drawn:
        holders = [(box["w"] * box["h"], identifier) for identifier, box in leaves.items() if overlap_share(line, box, 2) >= 0.5]
        if holders:
            owned.setdefault(min(holders)[1], []).append(line)
        else:
            loose.append(line)
    lines = []

    def place(line):
        here = (line["x"] + line["w"] / 2, line["y"] + line["h"] / 2)
        inside = [(box["w"] * box["h"], identifier) for identifier, box in final_state.items()
                  if box.get("a", 0) > 0.02 and box["x"] <= here[0] <= box["x"] + box["w"] and box["y"] <= here[1] <= box["y"] + box["h"]
                  and (informative(ledger.layers[identifier]["name"]) or box.get("surf")) and box["w"] * box["h"] < 0.9 * width * height]
        # (a surface that paints its own pixels there is what the text is drawn by, whatever boxes lie under it)
        surfaces_here = [item for item in inside if final_state[item[1]].get("surf")]
        return f" (inside {ledger.label(min(surfaces_here or inside)[1])})" if inside else ""

    if foreign:
        lines.append(' drawn, new since the "before" picture, in none of the app\'s layers (a toast or a system window?): '
                     + " | ".join(f"{quote(text[:80])} at {x:.0f},{y:.0f}" for text, x, y in ledger.qa_foreign[:4])
                     + (f" (+{len(ledger.qa_foreign) - 4} more)" if len(ledger.qa_foreign) > 4 else ""))
    # 1. drawn where no element's text accounts for it
    extra = []
    for line in loose:
        words = long_words(line["txt"])
        here = (line["x"] + line["w"] / 2, line["y"] + line["h"] / 2)
        in_surface = any(box.get("surf") and box.get("a", 0) > 0.02 and box["x"] <= here[0] <= box["x"] + box["w"] and box["y"] <= here[1] <= box["y"] + box["h"]
                         for box in final_state.values())
        if not any(word.isalpha() for word in words):
            # (digits and stray marks: icons and counters read as characters; but numbers drawn inside
            # a surface the recorder cannot look into, a film's timecode, are the only account of it)
            if not (in_surface and line.get("conf", 0) >= 0.5 and re.search(r"\d\d", line["txt"])):
                continue
            words = tokens(line["txt"])
        near = [box for box in worded.values() if overlap_share(line, box, 60) > 0]
        if any(cut(box) and overlap_share(line, box, 4) >= 0.5 for box in near):
            continue  # (the later lines of a long text the recorder cut short)
        known = [word for box in near for word in tokens(box["txt"])]
        if sum(1 for word in words if any(alike(word, other) for other in known)) >= 0.6 * len(words):
            continue  # (the words of an element close by: a runtime's box is not always where the glyphs are)
        extra.append(line)
    if extra:
        lines.append(" drawn, in no element's text: " + " | ".join(f"{quote(line['txt'][:40])} at {line['x']:.0f},{line['y']:.0f}{place(line)}" for line in extra[:14])
                     + (f" (+{len(extra) - 14} more)" if len(extra) > 14 else ""))
    # 2. an element whose own text is not what is drawn in its box (a label instead of the glyphs)
    differs = []
    for identifier, found in owned.items():
        box = leaves[identifier]
        if cut(box) or askew(box) or not whole(box):
            continue  # (cut short by the recorder, turned, or cut by the screen edge: no fair comparison)
        found.sort(key=lambda line: (round((line["y"] + line["h"] / 2) / 10), line["x"]))
        if any(line.get("conf", 0) < 0.7 for line in found):
            continue  # (the recogniser was not sure of what it read: that is no account of what is drawn)
        told, seen = long_words(box["txt"]), [word for line in found for word in long_words(line["txt"])]
        missing = [word for word in told if not any(alike(word, other) for other in seen)]
        added = [word for word in seen if not any(alike(word, other) for other in told)]
        if missing or added:
            name = box.get("name", "")
            differs.append((f"{name} " if informative(name) else "") + f"{quote(box['txt'][:40])} reads " + quote(" / ".join(line["txt"] for line in found)[:80]))
    if differs:
        lines.append(" drawn differently from the element's own text: " + " | ".join(differs[:10]) + (f" (+{len(differs) - 10} more)" if len(differs) > 10 else ""))
    # 3. tree text of which nothing was read in or around its box
    unread = []
    for identifier, box in sorted(leaves.items(), key=lambda item: (round((item[1]["y"] + item[1]["h"] / 2) / 10), item[1]["x"])):
        told = tokens(box["txt"])
        if identifier in owned or not told or askew(box):
            continue
        if band and box["y"] + box["h"] / 2 < band:
            continue  # (under the status bar the system draws over the app: nothing is concluded from a miss there)
        if sum(len(word) for word in told) < 3:
            continue  # (initials, a digit or two: the recogniser passes over such text as often as not)
        seen = [word for line in drawn if overlap_share(line, box, 12) > 0 for word in tokens(line["txt"])]
        if not any(alike(word, other) for word in told for other in seen):
            name = box.get("name", "")
            unread.append((f"{name} " if informative(name) else "") + quote(box["txt"][:40]))
    if unread:
        lines.append(" in the tree, not read from the pixels (an icon's label, something hidden or faint, or a text the recogniser missed): "
                     + " | ".join(unread[:10]) + (f" (+{len(unread) - 10} more)" if len(unread) > 10 else ""))
    # the same words in the same place before and after, in another colour
    earlier = run / "before.ocr.json"
    if earlier.exists():
        try:
            was = [to_points(line) for line in json.load(open(earlier, encoding="utf-8")).get("lines", []) if line.get("conf", 0) >= 0.5]
        except ValueError:
            was = []
        distance = lambda a, b: sum(abs(int(a[k:k + 2], 16) - int(b[k:k + 2], 16)) for k in (0, 2, 4))
        recoloured = []
        for line in drawn:
            if line.get("conf", 0) < 0.5 or not line.get("ink"):
                continue
            match = next((old for old in was if tokens(old["txt"]) == tokens(line["txt"]) and abs(old["x"] - line["x"]) <= 4 and abs(old["y"] - line["y"]) <= 4
                          and old.get("ink")), None)
            if match and distance(match["ink"], line["ink"]) >= 90 and distance(match["bg"], line["bg"]) < 90:
                recoloured.append(f"{quote(line['txt'][:30])} at {line['x']:.0f},{line['y']:.0f} {match['ink']} -> {line['ink']}")
        if recoloured:
            lines.append(' drawn text that changed colour since the "before" picture: ' + " | ".join(recoloured[:8])
                         + (f" (+{len(recoloured) - 8} more)" if len(recoloured) > 8 else ""))
    if over_keys:
        lines.append(" drawn in the system keyboard's area (the system's own: a tip or a prompt over the keys): "
                     + " | ".join(quote(line["txt"][:60]) for line in over_keys[:4]) + (f" (+{len(over_keys) - 4} more)" if len(over_keys) > 4 else ""))
    if not lines:
        return []
    return ["Read from the pixels of the settled screen (text recognition; an icon can read as a stray character or not at all):"] + lines


def pixel_motion(run):
    """What pixelcheck.py found when this run was also filmed with the recorder's frame stamp on the
    screen: how far each followed element's samples lie from the pictures that name them."""
    path = run / "pixelcheck.json"
    if not path.is_file():
        return []
    found = json.loads(path.read_text())
    parts = []
    for what, unit in (("box", " pt"), ("opacity", "")):
        entries = [entry for entry in found.get("elements", []) if entry["what"] == what]
        if len(entries) > 4:
            # many elements of one kind (the rows of a list): one figure for all of them
            count = sum(entry["pictures"] for entry in entries)
            mean = sum(entry["mean"] * entry["pictures"] for entry in entries) / count
            parts.append(f"{len(entries)} elements ({name_span([entry['element'] for entry in entries])}) {what} within {mean:.2g}{unit} on average, "
                         f"{max(entry['worst'] for entry in entries):.2g}{unit} at worst ({count} pictures)")
            continue
        for entry in entries:
            part = f"{entry['element']} {what} within {entry['mean']:.2g}{unit} on average, {entry['worst']:.2g}{unit} at worst ({entry['pictures']} pictures)"
            gap = entry.get("in_gaps")
            if gap and gap["pictures"] >= 3:
                part += f", and within {gap['mean']:.2g}{unit} ({gap['worst']:.2g}{unit} at worst) on {gap['pictures']} pictures drawn while the main thread did not run"
            parts.append(part)
    if not parts:
        return []
    shifts = sorted(entry["shift_refreshes"] for entry in found["elements"])
    shift = shifts[len(shifts) // 2]
    lead = (f"; each picture is {abs(shift):.2g} refresh {'ahead of' if shift > 0 else 'behind'} the sample it names, which is allowed for"
            if abs(shift) >= 0.05 else "")
    return [f"Checked against a film of this run, picture by picture (the recorder had stamped each refresh's number on the screen{lead}): "
            + "; ".join(parts)]


def screen_now(run, ledger, final_state, action=None):
    """The settled screen, whole: what a screenshot of it would show an agent, as text. Every visible
    element that shows something of its own (a text, a picture, a fill, a state), in reading order and
    nested as it is held, with its box; the colour a text is drawn in where the screenshot's reading
    gives it; what is clipped, covered or faded; and the drawn text no element accounts for."""
    import re
    width, height = ledger.header["screen"]
    band = ledger.safe[0] if ledger.safe else 0
    if not band and str(ledger.header.get("platform", "")).startswith("android"):
        # (Android reports no band: where the app's first window begins below the status bar, what is above is the system's)
        roots = [box for identifier, box in final_state.items() if ledger.layers.get(identifier, {}).get("parent") is None
                 and box.get("w", 0) >= 0.9 * width and box.get("y", 0) < 80]
        band = min((box["y"] for box in roots), default=0)
        if band < 1:
            # (an app drawn edge to edge: the system's status bar still lies over its top, as tall as on this kind of
            # phone, where its clock and icons are drawn; the same height the reading of the screenshot assumes)
            band = 36
    state = {identifier: box for identifier, box in final_state.items()}
    parent_of = lambda identifier: ledger.layers.get(identifier, {}).get("parent")

    def chain(identifier):
        out, seen = [], set()
        while identifier is not None and identifier not in seen:
            seen.add(identifier)
            out.append(identifier)
            identifier = parent_of(identifier)
        return out

    def paint_key(identifier):
        if identifier in state and stacking_key(state[identifier]) is not None:
            return stacking_key(state[identifier])
        return tuple(reversed([state[link].get("o", 0) if link in state else 0 for link in chain(identifier)]))

    def on_screen_share(box):
        if box["w"] <= 0 or box["h"] <= 0:
            return 0.0
        return (max(0.0, min(box["x"] + box["w"], width) - max(box["x"], 0)) * max(0.0, min(box["y"] + box["h"], height) - max(box["y"], 0))
                / (box["w"] * box["h"]))

    def alpha(identifier):
        """Opacity as shown: the ledger's `a` already includes everything that holds it (LEDGER.md)."""
        return state[identifier].get("a", 1)

    # Covers: something opaque, painted later, not related by holding.
    opaque = [(other, box) for other, box in state.items() if solid(box) and box.get("a", 0) >= 0.99 and box["w"] * box["h"] > 0]
    # a fill that lets almost nothing through (a frosted menu at 97%) hides what is under it as well as an opaque one
    opaque += [(other, box) for other, box in state.items() if not solid(box) and box.get("a", 0) >= 0.99 and box["w"] * box["h"] > 0
               and len(str(box.get("bg") or "")) == 8 and int(str(box["bg"])[6:], 16) >= 0xe6]
    # what lets the screen behind show through, dimmed or tinted (a scrim, a dark overlay, a fade)
    veils = [(other, box) for other, box in state.items() if box.get("a", 0) > 0.02 and box["w"] * box["h"] > 0
             and len(str(box.get("bg") or "")) == 8 and 0x20 <= int(str(box["bg"])[6:], 16) < 0xe6]
    # the system keyboard, when it is up at the end, is drawn over everything the app draws (no element of the app)
    shown_keyboard = [event for event in ledger.events if event["kind"] == "keyboard"]
    KEYBOARD = "system keyboard"
    keyboard_box = None
    if shown_keyboard and shown_keyboard[-1].get("show") and isinstance(shown_keyboard[-1].get("to"), list) and len(shown_keyboard[-1]["to"]) == 4:
        kx, ky, kw, kh = shown_keyboard[-1]["to"]
        if kw > 0 and kh > 0:
            keyboard_box = {"x": kx, "y": ky, "w": kw, "h": kh}

    def label_of(identifier):
        return "the system keyboard" if identifier == KEYBOARD else ledger.label(identifier)

    def cover(identifier):
        """What lies over the part of it on the screen, and how much of that part (the largest single cover)."""
        whole, key = state[identifier], paint_key(identifier)
        left, top = max(whole["x"], 0), max(whole["y"], 0)
        box = dict(whole, x=left, y=top, w=max(0.0, min(whole["x"] + whole["w"], width) - left), h=max(0.0, min(whole["y"] + whole["h"], height) - top))
        area = box["w"] * box["h"]
        if area <= 0:
            return None, 0.0
        family = set(chain(identifier))
        best, share = None, 0.0
        for other, o in opaque:
            if other in family or identifier in chain(other) or paint_key(other) <= key:
                continue
            part = overlap(o, box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]) / area
            if part > share:
                best, share = other, part
        if keyboard_box is not None:
            part = overlap(keyboard_box, box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]) / area
            if part > share:
                best, share = KEYBOARD, part
        if best is not None and share < 0.99:
            # (several things may hide it all together: a header over its top and a menu over the rest)
            columns = (box["x"] + (np.arange(min(200, max(1, int(math.ceil(box["w"] / 2))))) + 0.5) * box["w"] / min(200, max(1, int(math.ceil(box["w"] / 2)))))
            rows = (box["y"] + (np.arange(min(200, max(1, int(math.ceil(box["h"] / 2))))) + 0.5) * box["h"] / min(200, max(1, int(math.ceil(box["h"] / 2)))))
            hidden = np.zeros((len(rows), len(columns)), dtype=bool)
            above = [o for other, o in opaque if not (other in family or identifier in chain(other) or paint_key(other) <= key)]
            if keyboard_box is not None:
                above.append(keyboard_box)
            for o in above:
                hidden |= np.outer((rows >= o["y"]) & (rows <= o["y"] + o["h"]), (columns >= o["x"]) & (columns <= o["x"] + o["w"]))
            together = float(hidden.mean())
            if together >= 0.99:
                share = together
        return best, share

    # What the screenshot's reading says of each text: the colour of its glyphs.
    ink, glyphs, ocr_lines = {}, {}, []
    lines = []
    path = run / "final.ocr.json"
    if path.is_file():
        try:
            read = json.load(open(path, encoding="utf-8"))
            scale = read["size"][0] / width if read.get("size") else 1
            lines = [dict(line, x=line["x"] / scale, y=line["y"] / scale, w=line["w"] / scale, h=line["h"] / scale)
                     for line in read.get("lines", []) if isinstance(line, dict) and line.get("conf", 0) >= 0.5 and line.get("ink")]
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            lines = []
        ocr_lines = list(lines)
        words = lambda text: set(re.findall(r"[^\W_]{2,}", str(text).lower()))
        for identifier, box in state.items():
            if not box.get("txt"):
                continue
            mine = words(box["txt"])
            for line in lines:
                cx, cy = line["x"] + line["w"] / 2, line["y"] + line["h"] / 2
                if box["x"] - 2 <= cx <= box["x"] + box["w"] + 2 and box["y"] - 2 <= cy <= box["y"] + box["h"] + 2 and mine & words(line["txt"]):
                    ink[identifier] = line["ink"][:6]
                    glyphs[identifier] = line
                    break

    def read_inside(box):
        """Whether the screenshot's reading found any text inside this box."""
        return any(box["x"] - 2 <= line["x"] + line["w"] / 2 <= box["x"] + box["w"] + 2
                   and box["y"] - 2 <= line["y"] + line["h"] / 2 <= box["y"] + box["h"] + 2 for line in ocr_lines)

    # Where the reading gave no colour (an icon glyph, a short label), the pixels of the text's box do:
    # the most common colour there that stands apart from the most common one (its background).
    picture = None
    if (run / "final.png").is_file():
        try:
            from PIL import Image
            picture = np.asarray(Image.open(run / "final.png").convert("RGB"), dtype=np.int16)
        except OSError:
            picture = None
        if picture is not None and (picture.shape[0] < 8 or picture.shape[1] < 8
                                    or abs(picture.shape[0] / picture.shape[1] - height / width) > 0.02 * height / width):
            picture = None  # (a screenshot of another shape is not this screen: nothing is read from it)
    if picture is not None:
        scale = picture.shape[1] / width
        for identifier, box in state.items():
            if not box.get("txt") or identifier in ink or box.get("a", 0) <= 0.02 or on_screen_share(box) < 0.9:
                continue
            if ocr_lines and len(str(box["txt"]).strip()) >= 2 and not read_inside(box):
                continue  # (no text drawn there at all: a label for an icon, whose colour is not a text's)
            x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], 0) * scale)
            x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            pixels = picture[y0:y1, x0:x1].reshape(-1, 3)
            bins, counts = unique_rows(pixels // 12, return_counts=True)
            order = np.argsort(-counts, kind="stable")
            ground = bins[order[0]]
            for index in order[1:6]:
                if np.abs(bins[index] - ground).sum() * 12 >= 90 and counts[index] >= max(6, 0.02 * len(pixels)):
                    members = pixels[(pixels // 12 == bins[index]).all(axis=1)]
                    ink[identifier] = "%02x%02x%02x" % tuple(int(np.median(members[:, channel])) for channel in range(3))
                    break

    def drawn_fill(identifier):
        """The colour an opaque fill came out as on the screen (colour management can move it by a unit or two):
        the most common colour of its box in the screenshot, when that is within a few units of the fill."""
        box = state[identifier]
        if picture is None or box.get("a", 0) < 0.99 or cover(identifier)[1] >= 0.5 or on_screen_share(box) < 0.5:
            return None
        scale = picture.shape[1] / width
        x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], band) * scale)
        x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        pixels = picture[y0:y1:3, x0:x1:3]
        if len(box["bg"]) == 8:
            # (only where nothing opaque painted later lies over it: a partly covered fill shows there alone)
            ys = (np.arange(y0, y1, 3) + 1.5) / scale
            xs = (np.arange(x0, x1, 3) + 1.5) / scale
            keep = np.ones((len(ys), len(xs)), dtype=bool)
            family, key = set(chain(identifier)), paint_key(identifier)
            for other, o in opaque:
                if other in family or identifier in chain(other) or paint_key(other) <= key:
                    continue
                rad = corner_radius(o)
                inside_x = (xs >= o["x"]) & (xs <= o["x"] + o["w"])
                inside_y = (ys >= o["y"]) & (ys <= o["y"] + o["h"])
                if not inside_x.any() or not inside_y.any():
                    continue
                cx = np.clip(xs, o["x"] + rad, o["x"] + o["w"] - rad)[None, :]
                cy = np.clip(ys, o["y"] + rad, o["y"] + o["h"] - rad)[:, None]
                keep &= ~(inside_y[:, None] & inside_x[None, :] & ((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2 <= rad ** 2))
            if keep.sum() < 8:
                return None
            pixels = pixels[keep]
        pixels = pixels.reshape(-1, 3)
        if len(pixels) == 0:
            return None  # (the box lies beyond a screenshot shorter than the screen)
        values, counts = unique_rows(pixels, return_counts=True)
        mode = values[int(np.argmax(counts))]
        target = np.array([int(box["bg"][k:k + 2], 16) for k in (0, 2, 4)])
        if len(box["bg"]) == 8:
            return "%02x%02x%02x" % tuple(int(v) for v in mode)  # (a translucent fill: the colour it makes with what is behind it)
        return "%02x%02x%02x" % tuple(int(v) for v in mode) if np.abs(mode - target).max() <= 6 else None

    word_ink = {}

    def drawn_lines(identifier):
        """The lines a text is drawn in, as the screenshot's reading gives them, when it wraps onto two or more:
        what a reader needs for "the last line", "the second line", where a paragraph breaks."""
        box = state[identifier]
        own = set(re.findall(r"[^\W_]{2,}", str(box["txt"]).lower()))
        inside = [line for line in ocr_lines
                  if box["x"] - 2 <= line["x"] + line["w"] / 2 <= box["x"] + box["w"] + 2
                  and max(box["y"], 0) - 2 <= line["y"] + line["h"] / 2 <= box["y"] + box["h"] + 2]
        if len(inside) < 2 or not own:
            return None
        rows = []
        for line in sorted(inside, key=lambda line: line["y"] + line["h"] / 2):
            middle = line["y"] + line["h"] / 2
            if rows and abs(middle - rows[-1][0]) <= 0.5 * min(line["h"], rows[-1][1][0]["h"]):
                rows[-1][1].append(line)
            else:
                rows.append((middle, [line]))
        if len(rows) < 2:
            return None
        backwards = bool(re.search(r"[֐-ࣿ]", str(box["txt"])))
        texts = [" ".join(str(piece["txt"]).strip() for piece in sorted(pieces, key=lambda piece: piece["x"], reverse=backwards))
                 for _, pieces in rows]

        def owner(middle_x, middle_y, text):
            # (a line belongs to the text whose box holds it and that shares most words with it, else the smallest
            # such box: the recorder keeps only the start of a long text, so later lines share no words with it)
            said = set(re.findall(r"[^\W_]{2,}", text.lower()))
            holders = [(len(said & set(re.findall(r"[^\W_]{2,}", str(other["txt"]).lower()))), -other["w"] * other["h"], key)
                       for key, other in state.items()
                       if other.get("txt") and other["x"] - 2 <= middle_x <= other["x"] + other["w"] + 2
                       and other["y"] - 2 <= middle_y <= other["y"] + other["h"] + 2]
            return max(holders)[2] if holders else None

        kept = [text for (middle, pieces), text in zip(rows, texts)
                if owner(sum(p["x"] + p["w"] / 2 for p in pieces) / len(pieces), middle, text) == identifier]
        if len(kept) < 2 or not own & set(re.findall(r"[^\W_]{2,}", kept[0].lower())):
            return None
        return kept

    def ink_box(identifier):
        """The tight box (in points, to a third of a point on iOS) of a text's letters in the screenshot: the pixels
        of its box nearer its text colour than its background, and well apart from the background."""
        box = state[identifier]
        if picture is None or on_screen_share(box) < 0.5 or box.get("a", 1) < 0.5 or cover(identifier)[1] >= 0.3:
            return None
        scale = picture.shape[1] / width
        left, top, wide, tall = box["x"], box["y"], box["w"], box["h"]
        if box.get("r"):
            # (a turned text: its letters lie within the screen-aligned box around the turned one)
            turn = math.radians(float(box["r"]))
            wide, tall = abs(box["w"] * math.cos(turn)) + abs(box["h"] * math.sin(turn)), abs(box["w"] * math.sin(turn)) + abs(box["h"] * math.cos(turn))
            left, top = box["x"] + box["w"] / 2 - wide / 2, box["y"] + box["h"] / 2 - tall / 2
        x0, y0 = int(max(left - 1, 0) * scale), int(max(top - 1, 0) * scale)
        x1, y1 = int(min(left + wide + 1, width) * scale), int(min(top + tall + 1, height) * scale)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        region = picture[y0:y1, x0:x1].astype(np.int16)
        frame = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
        values, counts = unique_rows(frame, return_counts=True)
        ground = values[int(np.argmax(counts))]
        own_fill = str(box.get("bg") or "")
        if len(own_fill) == 6 and box.get("a", 1) >= 0.9:
            ground = np.array([int(own_fill[k:k + 2], 16) for k in (0, 2, 4)], dtype=np.int16)  # (a badge: its letters are on its own fill)
        apart = np.abs(region - ground).max(axis=2)
        mask = apart > 48
        colour = str(box.get("tc") or ink.get(identifier) or "")[:6]
        if len(colour) == 6:
            target = np.array([int(colour[k:k + 2], 16) for k in (0, 2, 4)])
            if np.abs(target - ground).max() < 48:
                return None  # (letters too close to their background to find by colour)
            mask &= np.abs(region - target).max(axis=2) < apart
        # (an edge of what holds the text, caught in the margin around its box, is a straight line across the
        # whole region, not letters: such full columns and rows are left out)
        holder = next((state[link] for link in chain(identifier)[(0 if len(own_fill) == 6 else 1):] if link in state and len(state[link].get("bg") or "") == 6
                       and state[link].get("a", 0) >= 0.99 and not state[link].get("r")), None)
        if holder is not None:
            # (letters are drawn on what holds them: what lies outside its rounded box is not ink)
            rad = corner_radius(holder)
            xs = (np.arange(x0, x1) + 0.5) / scale
            ys = (np.arange(y0, y1) + 0.5) / scale
            cx = np.clip(xs, holder["x"] + rad, holder["x"] + holder["w"] - rad)[None, :]
            cy = np.clip(ys, holder["y"] + rad, holder["y"] + holder["h"] - rad)[:, None]
            inside = ((xs[None, :] >= holder["x"] + 0.5) & (xs[None, :] <= holder["x"] + holder["w"] - 0.5)
                      & (ys[:, None] >= holder["y"] + 0.5) & (ys[:, None] <= holder["y"] + holder["h"] - 0.5)
                      & ((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2 <= max(rad - 0.5, 0) ** 2))
            mask &= inside
        # (other texts and pictures drawn within this box are not its letters: the hour and the icon above a
        # temperature in one cell, the date under a weekday, a subtitle under a title, an icon above a tab's name)
        own = str(box.get("txt") or "")
        lineage = set(chain(identifier))
        for other_id, other in state.items():
            if other_id in lineage or other.get("a", 1) < 0.1 or other["w"] * other["h"] >= box["w"] * box["h"]:
                continue
            if not (other.get("img") or other.get("surf") or (other.get("txt") and str(other["txt"]).strip() not in own)):
                continue
            ox0, oy0 = int(other["x"] * scale) - x0, int(other["y"] * scale) - y0
            ox1, oy1 = int(math.ceil((other["x"] + other["w"]) * scale)) - x0, int(math.ceil((other["y"] + other["h"]) * scale)) - y0
            if ox1 <= 0 or oy1 <= 0 or ox0 >= mask.shape[1] or oy0 >= mask.shape[0]:
                continue
            mask[max(oy0, 0):max(oy1, 0), max(ox0, 0):max(ox1, 0)] = False
        reading = glyphs.get(identifier)
        if reading is not None and " ".join(str(reading["txt"]).lower().split()) == " ".join(own.lower().split()):
            # (the screenshot's reading of this very text, on one line: its letters lie within that reading's box, so
            # an icon drawn above it or a chevron beside it, which no element accounts for, is left out)
            pad = 1.0
            rx0, ry0 = int((reading["x"] - pad) * scale) - x0, int((reading["y"] - pad) * scale) - y0
            rx1, ry1 = int(math.ceil((reading["x"] + reading["w"] + pad) * scale)) - x0, int(math.ceil((reading["y"] + reading["h"] + pad) * scale)) - y0
            keep = np.zeros_like(mask)
            keep[max(ry0, 0):max(ry1, 0), max(rx0, 0):max(rx1, 0)] = True
            if (mask & keep).sum() >= 4:
                mask &= keep
        if band and top < band:
            # (the status bar's own letters, drawn over the app, are not this text's ink)
            mine = str(box.get("txt") or "").strip().lower()
            for line in ocr_lines:
                if line["y"] + line["h"] / 2 < band and str(line["txt"]).strip().lower() not in mine:
                    a0, b0 = int((line["x"] - 2) * scale) - x0, int((line["y"] - 2) * scale) - y0
                    a1, b1 = int((line["x"] + line["w"] + 2) * scale) - x0, int((line["y"] + line["h"] + 1) * scale) - y0
                    mask[max(b0, 0):max(b1, 0), max(a0, 0):max(a1, 0)] = False
        full_columns, full_rows = np.nonzero(mask.mean(axis=0) > 0.9)[0], np.nonzero(mask.mean(axis=1) > 0.9)[0]
        size = re.match(r"\s*(\d+(?:\.\d+)?)", str(box.get("font") or ""))
        em = (float(size.group(1)) if size else box["h"] * 0.7) * scale
        filled = mask.any(axis=0)
        groups, start = [], None
        for index, on in enumerate(filled):
            if on and start is None:
                start = index
            elif not on and start is not None:
                groups.append([start, index])
                start = None
        if start is not None:
            groups.append([start, len(filled)])
        merged = []
        for group in groups:  # (letters and the gaps between words: one group per word or icon)
            if merged and group[0] - merged[-1][1] < 0.3 * em:
                merged[-1][1] = group[1]
            else:
                merged.append(group)
        words = len(str(box.get("txt") or "").split())
        while len(merged) > max(words, 1) and len(merged) >= 2:
            # (the edge group set furthest apart, if it is no wider than an icon, is not one of the words)
            left_gap, right_gap = merged[1][0] - merged[0][1], merged[-1][0] - merged[-2][1]
            side = 0 if left_gap >= right_gap else -1
            if merged[side][1] - merged[side][0] > 1.6 * em or max(left_gap, right_gap) < 0.35 * em:
                break
            mask[:, merged[side][0]:merged[side][1]] = False
            merged.pop(side)
        near = max(1, int(round(scale)))
        for index in full_columns:
            mask[:, max(0, index - near):index + near + 1] = False
        for index in full_rows:
            mask[max(0, index - near):index + near + 1, :] = False
        if mask.sum() < 4:
            return None
        rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
        third = lambda value: round(value * 3) / 3 if scale >= 2.5 else round(value)
        words = str(box.get("txt") or "").split()
        if 2 <= len(words) <= 8 and not box.get("r") and "\n" not in str(box.get("txt")):
            # where each word's letters start and end (one line of words: the widest gaps between inked columns)
            filled = mask.any(axis=0)
            gaps, start = [], None
            for index in range(columns[0], columns[-1] + 1):
                if not filled[index] and start is None:
                    start = index
                elif filled[index] and start is not None:
                    gaps.append((index - start, start, index))
                    start = None
            gaps.sort(reverse=True)
            if len(gaps) >= len(words) - 1 and (len(gaps) == len(words) - 1 or gaps[len(words) - 2][0] >= 1.6 * gaps[len(words) - 1][0]):
                cuts = sorted(gaps[:len(words) - 1], key=lambda gap: gap[1])
                bounds, begin = [], columns[0]
                for _, gap_start, gap_end in cuts:
                    bounds.append((begin, gap_start))
                    begin = gap_end
                bounds.append((begin, columns[-1] + 1))
                if re.search(r"[\u0590-\u08ff]", str(box.get("txt"))):
                    bounds.reverse()  # (a right-to-left line: its first word is the rightmost group)
                word_ink[identifier] = [(word, round(third((x0 + a) / scale), 1), round(third((x0 + b) / scale), 1)) for word, (a, b) in zip(words, bounds)]
        return (round(third((x0 + columns[0]) / scale), 1), round(third((y0 + rows[0]) / scale), 1),
                round(third((x0 + columns[-1] + 1) / scale), 1), round(third((y0 + rows[-1] + 1) / scale), 1))

    def blended(identifier):
        """The colour a translucent fill makes over the nearest opaque fill that holds it (when the
        screenshot cannot say: the element is mostly covered, or off the screen)."""
        box = state[identifier]
        fill = box["bg"]
        alpha = int(fill[6:], 16) / 255 * min(box.get("a", 1), 1)
        for link in chain(identifier)[1:]:
            holder = state.get(link)
            if holder and len(holder.get("bg") or "") == 6 and holder.get("a", 0) >= 0.99:
                top = [int(fill[k:k + 2], 16) for k in (0, 2, 4)]
                bottom = [int(holder["bg"][k:k + 2], 16) for k in (0, 2, 4)]
                return "%02x%02x%02x" % tuple(int(round(t * alpha + b * (1 - alpha))) for t, b in zip(top, bottom))
        return None

    def shows(identifier, box):
        name = box.get("name") or ""
        fill = box.get("bg") or ""
        filled = bool(fill) and (len(fill) == 6 or (len(fill) == 8 and int(fill[6:], 16) >= 8))
        return bool(box.get("txt") or box.get("img") or box.get("st") or box.get("surf") or filled or box.get("bl") or box.get("sc") or box.get("bc") or box.get("sf") or box.get("oc")
                    or isinstance(box.get("se"), (int, float)))

    # Views the system paints itself from a material (iOS glass, blurs drawn by the render server): no fill in
    # the element tree, yet a card or a bar on the screen. The outermost such view of a box is listed with the
    # colour and corner its pixels show.
    material = {}
    if picture is not None:
        scale = picture.shape[1] / width
        for identifier, box in state.items():
            name = box.get("name") or ""
            if not any(part in name for part in MATERIAL_VIEWS) or box.get("a", 0) < 0.5 or box["w"] < 24 or box["h"] < 24:
                continue
            if box.get("v") is not None and box["v"] < 0.5:
                continue
            if any(link in state and any(part in (state[link].get("name") or "") for part in MATERIAL_VIEWS)
                   and all(abs(state[link][k] - box[k]) <= 1 for k in ("x", "y", "w", "h")) for link in chain(identifier)[1:]):
                continue
            x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], band) * scale)
            x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            region = picture[y0:y1, x0:x1].astype(np.int16)
            sample = region[::3, ::3].reshape(-1, 3)
            # (a material shades a little across its face: colours grouped in steps of 8 per channel)
            groups, inverse, counts = unique_rows(sample // 8, return_inverse=True, return_counts=True)
            if counts.max() < 0.3 * counts.sum():
                continue  # (no one colour: a see-through material over varied content)
            members = sample[inverse.reshape(-1) == int(np.argmax(counts))]
            values, member_counts = unique_rows(members, return_counts=True)
            mode = values[int(np.argmax(member_counts))]
            radius = None
            if box["x"] >= 0 and box["y"] >= band:
                steps = 0
                limit = min(region.shape[0], region.shape[1]) // 2
                # (a faint material against its surroundings: the test follows how far its colour is from theirs)
                outside = picture[max(y0 - 2, 0), max(x0 - 2, 0)].astype(np.int16)
                apart = max(2, min(12, int(np.abs(outside - mode).max()) // 2))
                while steps < limit and np.abs(region[steps, steps] - mode).max() > apart:
                    steps += 1
                if 0 < steps < limit:
                    radius = min(steps / scale / 0.293, min(box["w"], box["h"]) / 2)
            # where it is drawn, when the system draws it narrower or shorter than its view (a search field's
            # pill inside a bar as wide as the screen): the outermost pixels of its colour through its middle
            span = None
            if box["x"] >= 0 and box["y"] >= band and x1 - x0 >= 24:
                near = max(6, min(12, int(np.abs(picture[max(y0 - 2, 0), max(x0 - 2, 0)].astype(np.int16) - mode).max()) // 2))
                row = np.abs(region[region.shape[0] // 2] - mode).max(axis=1) <= near
                column = np.abs(region[:, region.shape[1] // 2] - mode).max(axis=1) <= near
                if row.any() and column.any():
                    left, right = np.nonzero(row)[0][[0, -1]]
                    top, bottom = np.nonzero(column)[0][[0, -1]]
                    drawn = (x0 + left) / scale, (y0 + top) / scale, (x0 + right + 1) / scale, (y0 + bottom + 1) / scale
                    middle = region[region.shape[0] // 2]
                    # (what lies beside it inside the view must be plain, the screen behind: not more controls)
                    plain = all(len(margin) == 0 or int((margin.max(axis=0) - margin.min(axis=0)).max()) <= 2 * near
                                for margin in (middle[:left], middle[right + 1:]))
                    if (plain and drawn[2] - drawn[0] >= 12 and drawn[3] - drawn[1] >= 8
                            and (box["w"] - (drawn[2] - drawn[0]) >= 4 or box["h"] - (drawn[3] - drawn[1]) >= 4)):
                        span = drawn
            material[identifier] = ("%02x%02x%02x" % tuple(int(v) for v in mode), radius, span)
        # (one card drawn by several system views: listed once, by the one behind)
        for identifier in sorted(material, key=paint_key):
            box = state[identifier]
            if any(other != identifier and other in material and paint_key(other) < paint_key(identifier)
                   and all(abs(state[other][k] - box[k]) <= 1 for k in ("x", "y", "w", "h")) for other in list(material)):
                del material[identifier]

    def caret(identifier):
        return any("TextCursor" in (ledger.layers.get(link, {}).get("name") or "") for link in chain(identifier)[1:4])

    chosen = []
    for identifier, box in state.items():
        # (a hairline, a divider a fraction of a unit thick, is something on the screen too)
        line = box.get("bg") and min(box["w"], box["h"]) >= 0.2 and max(box["w"], box["h"]) >= 8
        # (a blinking caret is listed whichever phase of its blink the last sample caught)
        blinking = caret(identifier) and len(box.get("bg") or "") >= 6 and box["w"] >= 1 and box["h"] >= 8
        if blinking:
            chosen.append(identifier)
            continue
        if box.get("a", 0) <= 0.02 or ((box["w"] < 1 or box["h"] < 1) and not line):
            continue
        on_screen = on_screen_share(box) if box["w"] * box["h"] > 0 else 1.0
        if on_screen < 0.05:
            continue
        if box.get("v") is not None and box["v"] <= 0.02:
            continue
        if any(part in (box.get("name") or "") for part in KEYBOARD_CHROME):
            continue
        if not shows(identifier, box) and identifier not in material:
            continue
        # (a fill as large as the screen is the background of what holds it: said once, at the top)
        chosen.append(identifier)
    chosen_set = set(chosen)
    covered = {}
    for identifier in chosen:
        by, share = cover(identifier)
        if share >= 0.98:
            covered[identifier] = by
    # the background: the frontmost fill that covers the whole screen
    background = None

    shown_now = [identifier for identifier in chosen if identifier != background and identifier not in covered]
    shown_set = set(shown_now)

    def holder(identifier):
        """The nearest listed element that holds it (None: it is listed at the top)."""
        return next((link for link in chain(identifier)[1:] if link in shown_set), None)
    children = {}
    for identifier in shown_now:
        children.setdefault(holder(identifier), []).append(identifier)

    def meets(a, b):
        p, q = state[a], state[b]
        return p["x"] < q["x"] + q["w"] and q["x"] < p["x"] + p["w"] and p["y"] < q["y"] + q["h"] and q["y"] < p["y"] + p["h"]

    def sibling_order(items):
        """Reading order (top to bottom, left to right), except that of two things that meet, the one painted
        over the other always comes later."""
        ordered = []
        for item in sorted(items, key=lambda i: (round(state[i]["y"] / 4), state[i]["x"], paint_key(i))):
            ordered.append(item)
            position = len(ordered) - 1
            while position > 0:
                earlier = ordered[position - 1]
                blockers = [other for other in ordered[:position] if meets(other, item) and paint_key(other) > paint_key(item)]
                if not blockers:
                    break
                # move it before the first earlier thing that meets it and is painted over it
                target = ordered.index(blockers[0])
                ordered.insert(target, ordered.pop(position))
                position = target
                break
        return ordered
    out, depths = [], {}

    def same_as(child, identifier):
        """A text drawn by an inner layer of the very element that holds it (UIKit's label inside a label)."""
        if identifier is None:
            return False
        a, b = state[child], state[identifier]
        return bool(a.get("txt")) and a.get("txt") == b.get("txt") and all(abs(a[k] - b[k]) <= 1 for k in ("x", "y", "w", "h"))

    def repeats(child, identifier):
        """A plain container that adds nothing a screenshot shows: the same box as what holds it, its fill the
        same or none, and nothing else of its own (Compose and the web nest many such)."""
        if identifier is None:
            return False
        a, b = state[child], state[identifier]
        if any(a.get(key) for key in ("txt", "img", "surf", "bc", "sc", "sf", "oc", "st", "r", "sh", "rad", "el", "se")) or child in material:
            return False
        if a.get("bg") and a.get("bg") != b.get("bg"):
            return False
        return all(abs(a[k] - b[k]) <= 0.5 for k in ("x", "y", "w", "h")) and abs(a.get("a", 1) - b.get("a", 1)) < 0.01

    def walk(identifier, level):
        for child in sibling_order(children.get(identifier, [])):
            if same_as(child, identifier) or repeats(child, identifier):
                walk(child, level)
                continue
            out.append(child)
            depths[child] = level
            walk(child, level + 1)
    walk(None, 0)

    def depth(identifier):
        return depths.get(identifier, 0)

    # Where each listed element can be seen: a coarse map of the screen (a cell per 2 units) holding, per cell, the
    # paint rank of the last element there that paints its whole box (an opaque fill, a picture, a drawn surface).
    # An element shows in the cells of its box whose rank is not above its own: there its colour is compared with
    # the pixels (a system scrim over it, a fade drawn over it, which no element accounts for).
    CELL = 2.0
    ranked = sorted(out, key=paint_key)
    rank_of = {identifier: position for position, identifier in enumerate(ranked)}
    opaque_rank = None
    if picture is not None:
        opaque_rank = np.full((int(math.ceil(height / CELL)), int(math.ceil(width / CELL))), -1, dtype=np.int32)
        for identifier in ranked:
            box = state[identifier]
            fill = str(box.get("bg") or "")
            if box.get("r") or alpha(identifier) < 0.9 or not (len(fill) == 6 or (len(fill) == 8 and int(fill[6:], 16) >= 0xe6)
                                                               or box.get("img") or box.get("surf")):
                continue
            gx0, gy0 = int(math.ceil(max(box["x"], 0) / CELL)), int(math.ceil(max(box["y"], 0) / CELL))
            gx1, gy1 = int(min(box["x"] + box["w"], width) // CELL), int(min(box["y"] + box["h"], height) // CELL)
            if gx1 > gx0 and gy1 > gy0:
                opaque_rank[gy0:gy1, gx0:gx1] = rank_of[identifier]

    def seen_colour(identifier):
        """The colour the screenshot shows where this element can be seen (the most common one), or None."""
        if opaque_rank is None or identifier not in rank_of:
            return None
        box = state[identifier]
        gx0, gy0 = int(math.ceil(max(box["x"], 0) / CELL)), int(math.ceil(max(box["y"], band) / CELL))
        gx1, gy1 = int(min(box["x"] + box["w"], width) // CELL), int(min(box["y"] + box["h"], height) // CELL)
        if gx1 - gx0 < 2 or gy1 - gy0 < 2:
            return None
        visible = opaque_rank[gy0:gy1, gx0:gx1] <= rank_of[identifier]
        if visible.sum() < 40:
            return None
        scale = picture.shape[1] / width
        ys, xs = np.nonzero(visible)
        rows = np.clip(((ys + gy0 + 0.5) * CELL * scale).astype(int), 0, picture.shape[0] - 1)
        columns = np.clip(((xs + gx0 + 0.5) * CELL * scale).astype(int), 0, picture.shape[1] - 1)
        pixels = picture[rows, columns]
        values, counts = unique_rows(pixels, return_counts=True)
        if counts.max() < 0.3 * len(pixels):
            return None
        return values[int(np.argmax(counts))].astype(float)

    def unseen_fill(identifier):
        """True when nothing of this element's own fill can be seen: what it holds and what lies over it paint all of
        its on-screen box (a page's background under its header, menu and content)."""
        if opaque_rank is None or identifier not in rank_of:
            return False
        box = state[identifier]
        gx0, gy0 = int(math.ceil(max(box["x"], 0) / CELL)), int(math.ceil(max(box["y"], 0) / CELL))
        gx1, gy1 = int(min(box["x"] + box["w"], width) // CELL), int(min(box["y"] + box["h"], height) // CELL)
        if gx1 - gx0 < 4 or gy1 - gy0 < 4:
            return False
        return not (opaque_rank[gy0:gy1, gx0:gx1] <= rank_of[identifier]).any()

    shifted = {}  # what something over the screen does to an element's colours, as found: ("dimmed" | "faded", ratios)

    def shown_shift(identifier, colour):
        """Whether the screen shows this colour uniformly darker (a scrim) or lighter (a fade toward white) where the
        element can be seen: (word, shown colour) or None."""
        mode = seen_colour(identifier)
        if mode is None or len(colour) < 6:
            return None
        target = np.array([int(colour[k:k + 2], 16) for k in (0, 2, 4)], dtype=float)
        if target.max() >= 40 and (mode <= target - 8).all():
            ratios = (mode + 1) / (target + 1)
            if ratios.max() - ratios.min() <= 0.08 and 0.15 <= ratios.mean() <= 0.92:
                shifted[identifier] = ("dimmed", ratios)
                return "dimmed", "%02x%02x%02x" % tuple(int(v) for v in mode)
        if target.min() <= 215 and (mode >= target + 8).all():
            ratios = (256 - mode) / (256 - target)
            if ratios.max() - ratios.min() <= 0.08 and 0.15 <= ratios.mean() <= 0.92:
                shifted[identifier] = ("faded", ratios)
                return "faded", "%02x%02x%02x" % tuple(int(v) for v in mode)
        return None

    def describe(identifier):
        box = state[identifier]
        name = box.get("name") or ""
        label = name if informative(name) else plain_class(name)
        if caret(identifier):
            label = "text caret (blinking)"
        if identifier in material and not informative(name):
            # (a system material is the backdrop of the control that holds it: named after that control)
            # (or after the words drawn on it: a back button's title on its glass capsule)
            inside = [other for other, held in state.items() if held.get("txt") and held.get("a", 0) > 0.02 and other != identifier
                      and held["x"] >= box["x"] - 1 and held["y"] >= box["y"] - 1 and held["x"] + held["w"] <= box["x"] + box["w"] + 1
                      and held["y"] + held["h"] <= box["y"] + box["h"] + 1]
            if inside:
                label = f"backdrop of {quote(state[inside[0]]['txt'][:30])}"
        owner = parent_of(identifier)
        if name == "CALayer" and box.get("bc") and owner in state and all(abs(state[owner][k] - box[k]) <= 1 for k in ("x", "y", "w", "h")):
            # (a layer that only draws the border of the view that holds it, as React Native does)
            owner_name = state[owner].get("name") or ""
            label = f"{owner_name if informative(owner_name) else plain_class(owner_name)} border"
        parts = [label]
        if box.get("txt"):
            parts.append(quote(box["txt"][:60]))
        # corners, then the size: comparing edges needs no sums
        corner = lambda value: f"{round(value, 1):g}"
        parts.append(f"{corner(box['x'])},{corner(box['y'])}-{corner(box['x'] + box['w'])},{corner(box['y'] + box['h'])} ({box['w']:g}x{box['h']:g})")
        fill = box.get("bg") or ""
        if fill and not (len(fill) == 8 and int(fill[6:], 16) < 8):
            drawn = drawn_fill(identifier)
            if len(fill) == 8:
                # a translucent fill: first the colour the screen shows there, then what makes it
                under = drawn or blended(identifier)
                shift = shown_shift(identifier, under) if under and not drawn else None
                if under:
                    parts.append(f"fill {under} (translucent: {fill} over what is behind)"
                                 + (f" but shown {shift[0]} as {shift[1]} (something {'darkens' if shift[0] == 'dimmed' else 'lightens'} the screen over it)" if shift else ""))
                else:
                    parts.append(f"fill {fill} (translucent)")
            else:
                dimmed = None
                shift = shown_shift(identifier, fill) if drawn is None else None
                if shift and shift[0] == "faded":
                    dimmed = None
                elif shift:
                    dimmed = shift[1]
                elif drawn is None and picture is not None and box.get("a", 0) >= 0.99 and on_screen_share(box) >= 0.5:
                    # an opaque fill that the screenshot shows uniformly darker: something dims the screen over it
                    # (a dialog's scrim drawn by the system, which no element of the app accounts for)
                    scale = picture.shape[1] / width
                    x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], band) * scale)
                    x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
                    if x1 - x0 >= 6 and y1 - y0 >= 6:
                        pixels = picture[y0:y1:3, x0:x1:3].reshape(-1, 3)
                        values, counts = unique_rows(pixels, return_counts=True)
                        mode = values[int(np.argmax(counts))].astype(float)
                        target = np.array([int(fill[k:k + 2], 16) for k in (0, 2, 4)], dtype=float)
                        if counts.max() >= 0.3 * len(pixels) and target.max() >= 40 and (mode <= target - 8).all():
                            ratios = (mode + 1) / (target + 1)
                            if ratios.max() - ratios.min() <= 0.08 and 0.15 <= ratios.mean() <= 0.92:
                                dimmed = "%02x%02x%02x" % tuple(int(v) for v in mode)
                parts.append(f"fill {fill}" + (f" (drawn {drawn})" if drawn and drawn != fill[:6] else "")
                             + (" (none of it seen: what it holds and what lies over it cover all of it)" if not drawn and unseen_fill(identifier) else "")
                             + (f" but shown dimmed as {dimmed} (something darkens the screen over it)" if dimmed else "")
                             + (f" but shown faded as {shift[1]} (something lightens the screen over it)" if shift and shift[0] == "faded" else ""))
        if identifier in material:
            colour, radius, span = material[identifier]
            parts.append(f"system material, looks {colour}" + (f" round about {radius:.0f}" if radius and radius >= 4 else "")
                         + (" drawn at {:.0f},{:.0f}-{:.0f},{:.0f} ({:.0f}x{:.0f})".format(*span, span[2] - span[0], span[3] - span[1]) if span else "")
                         + " (from the pixels)")
            if picture is not None:
                # a soft shadow the system draws around the card: the screen just under it is darker than further down
                scale = picture.shape[1] / width
                bottom = box["y"] + box["h"]
                x0, x1 = int((box["x"] + box["w"] * 0.25) * scale), int((box["x"] + box["w"] * 0.75) * scale)
                column = lambda a, b: picture[int(a * scale):int(b * scale), x0:x1].mean() if b < height else None
                # (from 3 units below: the antialiased rim of a round control is not a shadow; and the screen beside it at
                # the same height must be lighter too: something else further down is not the shade's fading out)
                near, far = column(bottom + 3, bottom + 6), column(bottom + 44, bottom + 50)
                side_columns = [int(value * scale) for value in (box["x"] - 20, box["x"] - 8, box["x"] + box["w"] + 8, box["x"] + box["w"] + 20)]
                beside = [picture[int((bottom + 3) * scale):int((bottom + 6) * scale), max(a, 0):min(b, picture.shape[1])]
                          for a, b in ((side_columns[0], side_columns[1]), (side_columns[2], side_columns[3]))
                          if b > 0 and a < picture.shape[1]]
                beside = [part.mean() for part in beside if part.size]
                if beside and near is not None and min(beside) - near < 5:
                    near = None
                if near is not None and far is not None and far - near >= 5:
                    fade = next((step for step in range(2, 44) if far - column(bottom + step, bottom + step + 1) <= 1.5), 44)
                    parts.append(f"casts a soft shadow below it (from the pixels: the screen just under it is {far - near:.0f} units darker, fading out over about {fade} pt)")
        if box.get("font"):
            parts.append(f"font {box['font']}")
        if box.get("tc"):
            said_colour = str(box["tc"])[:8]
            note = ""
            over = next((shifted[link] for link in chain(identifier) if link in shifted), None)
            if over is not None and len(said_colour) >= 6:
                # (what holds it is shown darker or lighter: so are its letters)
                own_colour = np.array([int(said_colour[k:k + 2], 16) for k in (0, 2, 4)], dtype=float)
                seen = own_colour * over[1] if over[0] == "dimmed" else 256 - (256 - own_colour) * over[1]
                note = f" (shown {over[0]} as {'%02x%02x%02x' % tuple(int(min(255, max(0, v))) for v in seen)})"
            elif identifier in ink and len(said_colour) >= 6 and (len(said_colour) == 6 or int(said_colour[6:8], 16) >= 0xe6):
                reading = glyphs.get(identifier)
                looks = np.array([int(ink[identifier][k:k + 2], 16) for k in (0, 2, 4)])
                own_colour = np.array([int(said_colour[k:k + 2], 16) for k in (0, 2, 4)])
                if (reading is not None and " ".join(str(reading["txt"]).lower().split()) == " ".join(str(box.get("txt") or "").lower().split())
                        and np.abs(looks - own_colour).max() >= 80):
                    note = f" (its letters look {ink[identifier]} in the screenshot: something lies over them, or they are drawn see-through)"
            parts.append(f"text {said_colour}{note}")  # (the colour the runtime sets the text in)
        elif identifier in ink:
            parts.append(f"text {ink[identifier]} (read from the pixels)")
        # where the letters themselves are, when they fill much less of the box than its width
        # where its ink is: the tight box of the letters' pixels (the top of the capitals, the descenders)
        drawn_ink = ink_box(identifier) if box.get("txt") else None
        line = glyphs.get(identifier)
        if line is not None and box.get("txt"):
            # a text the screen shows cut short: the reading ends with an ellipsis the element's own text does not have
            shown = str(line["txt"]).strip()
            own = str(box["txt"]).strip()
            if (shown.endswith("\u2026") or shown.endswith("...")) and not (own.endswith("\u2026") or own.endswith("...")) and len(shown.rstrip(".\u2026 ")) < len(own):
                parts.append(f"drawn cut short as {quote(shown[:60])} (from the pixels)")
        wrapped = drawn_lines(identifier) if box.get("txt") else None
        if wrapped:
            shown_lines = wrapped if len(wrapped) <= 8 else wrapped[:3] + ["..."] + wrapped[-2:]
            parts.append(f"drawn in {len(wrapped)} lines (from the pixels): "
                         + " / ".join(item if item == "..." else quote(item[:70]) for item in shown_lines))
        if drawn_ink:
            parts.append("ink {:g},{:g}-{:g},{:g}".format(*drawn_ink))
            if identifier in word_ink:
                parts.append("words' ink x " + ", ".join(f"{quote(word[:16])} {a:g}-{b:g}" for word, a, b in word_ink[identifier]))
        elif line and line["w"] < 0.8 * box["w"]:
            parts.append(f"letters {line['x']:.0f},{line['y']:.0f}-{line['x'] + line['w']:.0f},{line['y'] + line['h']:.0f}")
        spans = box.get("spans")
        if isinstance(spans, list) and len(spans) > 1:
            parts.append("runs: " + " | ".join(f"{quote(str(span.get('t', ''))[:30])} {span.get('f', '')} {str(span.get('tc', ''))[:8]}".strip()
                                             for span in spans[:6] if isinstance(span, dict)))
        if box.get("rad"):
            parts.append(f"round {box['rad']:g}")
        elif picture is not None and len(box.get("bg") or "") == 6 and box["w"] >= 30 and box["h"] >= 30 and not box.get("r"):
            # corners the runtime does not report (a sheet rounded by the system, a shape drawable): from the pixels,
            # along the diagonal from each upper corner, the first point that shows the fill
            scale = picture.shape[1] / width
            target = np.array([int(box["bg"][k:k + 2], 16) for k in (0, 2, 4)])
            def inset(cx, cy, sx):
                for step in range(0, 61):
                    d = step / 3
                    x, y = cx + sx * (d + 0.5 / scale), cy + d + 0.5 / scale
                    if not (0 <= x < width and band <= y < height):
                        return None
                    if int(y * scale) >= picture.shape[0] or int(x * scale) >= picture.shape[1]:
                        return None  # (a screenshot shorter or narrower than the screen)
                    if np.abs(picture[int(y * scale), int(x * scale)] - target).max() <= 12:
                        return d
                return None
            if box["y"] >= band and box["x"] >= 0 and box["x"] + box["w"] <= width and cover(identifier)[1] < 0.05:
                left_in, right_in = inset(box["x"], box["y"], 1), inset(box["x"] + box["w"], box["y"], -1)
                if left_in is not None and right_in is not None and min(left_in, right_in) >= 1 and abs(left_in - right_in) <= 1.5:
                    parts.append(f"upper corners round about {(left_in + right_in) / 2 / (1 - 1 / math.sqrt(2)):.0f} (from the pixels)")
        if box.get("sc") and picture is not None and isinstance(box.get("sw"), (int, float)) and box["sw"] >= 2:
            # a line is centred on its path: where its paint reaches on the screen
            scale = picture.shape[1] / width
            reach = box["sw"] + 2
            x0, y0 = int(max(box["x"] - reach, 0) * scale), int(max(box["y"] - reach, 0) * scale)
            x1, y1 = int(min(box["x"] + box["w"] + reach, width) * scale), int(min(box["y"] + box["h"] + reach, height) * scale)
            colour = str(box["sc"])[:6]
            if len(colour) == 6 and x1 - x0 > 4 and y1 - y0 > 4:
                target = np.array([int(colour[k:k + 2], 16) for k in (0, 2, 4)], dtype=float)
                region = picture[y0:y1, x0:x1]
                if len(str(box["sc"])) == 8 and int(str(box["sc"])[6:8], 16) < 0xe6:
                    # (a see-through line shows as its colour over what is behind: the region's edge colour)
                    alpha = int(str(box["sc"])[6:8], 16) / 255
                    frame = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
                    values, counts = unique_rows(frame, return_counts=True)
                    target = alpha * target + (1 - alpha) * values[int(np.argmax(counts))]
                mask = np.abs(region - target).max(axis=2) <= (40 if len(str(box["sc"])) == 6 else 12)
                # (texts and pictures drawn inside the line's box are not the line)
                for other_id, other in state.items():
                    if other_id == identifier or not (other.get("txt") or other.get("img")) or other.get("a", 1) < 0.1:
                        continue
                    ox0, oy0 = int(other["x"] * scale) - x0, int(other["y"] * scale) - y0
                    ox1, oy1 = int(math.ceil((other["x"] + other["w"]) * scale)) - x0, int(math.ceil((other["y"] + other["h"]) * scale)) - y0
                    if ox1 > 0 and oy1 > 0 and ox0 < mask.shape[1] and oy0 < mask.shape[0]:
                        mask[max(oy0, 0):max(oy1, 0), max(ox0, 0):max(ox1, 0)] = False
                if mask.sum() >= 8:
                    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
                    parts.append(f"its line's paint spans {(x0 + columns[0]) / scale:.0f},{(y0 + rows[0]) / scale:.0f}-"
                                 f"{(x0 + columns[-1] + 1) / scale:.0f},{(y0 + rows[-1] + 1) / scale:.0f} (from the pixels)")
        if box.get("bc"):
            parts.append(f"border{(' ' + box['bs']) if box.get('bs') else ''} {box.get('bw', 1):g} {box['bc']}")
        if box.get("sc"):
            drawn = f", drawn {round(box['se'] * 100)}%" if isinstance(box.get("se"), (int, float)) and box["se"] < 0.999 else ""
            start = box.get("sp")
            where = f", starting at {start[0]:g},{start[1]:g}" if isinstance(start, list) and len(start) == 2 else ""
            turn = {"cw": ", running clockwise", "ccw": ", running counter-clockwise"}.get(box.get("sd"), "")
            parts.append(f"line {box['sc']} {box.get('sw', 1):g} wide{drawn}{where}{turn}")
        if box.get("oc"):
            parts.append(f"outline {box.get('ow', 1):g} {box['oc']} (drawn just outside the box)")
        if box.get("sc") and box.get("cap") in ("round", "square"):
            parts.append(f"{box['cap']} line ends")
        if box.get("sf"):
            parts.append(f"shape filled {box['sf']}")
        shadow = box.get("sh")
        if isinstance(shadow, list) and len(shadow) == 5:
            colour, strength, blur, dx, dy = shadow
            parts.append(f"casts a shadow {colour} at {round(float(strength) * 100)}%, blur {blur:g}, offset {dx:g},{dy:g}")
        if isinstance(box.get("el"), (int, float)) and box["el"] >= 0.5:
            parts.append(f"raised {box['el']:g} dp (Android draws a soft shadow under it)")
        if box.get("img"):
            picture_value = str(box["img"])
            size = picture_value.split("#")[0]
            source = picture_value.split("@", 1)[1].rsplit("/", 1)[-1][:40] if "@" in picture_value else ""
            parts.append(f"picture {size}" + (" px" if re.fullmatch(r"\d+x\d+", size) else "") + (f" {source}" if source else ""))
            # What a picture shows is not in any runtime's account: a small crop of it from the screenshot is.
            if picture is not None and box["w"] >= 16 and box["h"] >= 16 and on_screen_share(box) >= 0.5:
                from PIL import Image
                scale = picture.shape[1] / width
                x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], 0) * scale)
                x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    tiles = flat_tiles(picture[y0:y1, x0:x1], scale, x0 / scale, y0 / scale) if cover(identifier)[1] < 0.05 else None
                    if tiles:
                        parts.append(tiles)
                    crop = Image.fromarray(picture[y0:y1, x0:x1].astype(np.uint8))
                    crop.thumbnail((160, 160))
                    folder = run / "crops"
                    folder.mkdir(exist_ok=True)
                    file_name = f"now_picture_{identifier}.png"
                    crop.save(folder / file_name)
                    parts.append(f"(crop: crops/{file_name}, {crop.width}x{crop.height} px, ~{max(1, round(crop.width * crop.height / 750))} tokens)")
        elif box.get("il") == 0:
            parts.append("its picture not loaded yet (none of it drawn)")
        if isinstance(box.get("se"), (int, float)) and not box.get("sc"):
            # a progress indicator (its value is all the runtime says): how far it is, and what its pixels show
            parts.append(f"progress {round(box['se'] * 100)}%")
            if picture is not None and box["w"] >= 16 and box["h"] >= 16 and on_screen_share(box) >= 0.5:
                scale = picture.shape[1] / width
                x0, y0 = int(max(box["x"] - 4, 0) * scale), int(max(box["y"] - 4, band) * scale)
                x1, y1 = int(min(box["x"] + box["w"] + 4, width) * scale), int(min(box["y"] + box["h"] + 4, height) * scale)
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    region = picture[y0:y1, x0:x1]
                    frame = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
                    values, counts = unique_rows(frame, return_counts=True)
                    shape = drawn_shape(region, values[int(np.argmax(counts))].astype(np.int16), scale, x0 / scale, y0 / scale)
                    if shape:
                        parts.append(shape)
        if box.get("surf"):
            parts.append(f"{box['surf']} surface (draws its own pixels)")
            # what it drew is only in the pixels: where they are, and a small crop of them
            if picture is not None and box["w"] >= 16 and box["h"] >= 16 and on_screen_share(box) >= 0.5:
                from PIL import Image
                scale = picture.shape[1] / width
                x0, y0 = int(max(box["x"], 0) * scale), int(max(box["y"], band) * scale)
                x1, y1 = int(min(box["x"] + box["w"], width) * scale), int(min(box["y"] + box["h"], height) * scale)
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    region = picture[y0:y1, x0:x1].astype(np.int16)
                    frame = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
                    values, counts = unique_rows(frame, return_counts=True)
                    ground = values[int(np.argmax(counts))]
                    painted = np.abs(region - ground).max(axis=2) > 24
                    if painted.any():
                        rows, columns = np.nonzero(painted.any(axis=1))[0], np.nonzero(painted.any(axis=0))[0]
                        left, right = (x0 + columns[0]) / scale, (x0 + columns[-1] + 1) / scale
                        top, bottom = (y0 + rows[0]) / scale, (y0 + rows[-1] + 1) / scale
                        if max(left - box["x"], top - box["y"], box["x"] + box["w"] - right, box["y"] + box["h"] - bottom) > 2:
                            parts.append(f"its drawing spans {left:.0f},{top:.0f}-{right:.0f},{bottom:.0f} ({right - left:.0f}x{bottom - top:.0f}) on {'%02x%02x%02x' % tuple(int(v) for v in ground)}")
                        crop = Image.fromarray(picture[y0:y1, x0:x1].astype(np.uint8))
                        crop.thumbnail((160, 160))
                        folder = run / "crops"
                        folder.mkdir(exist_ok=True)
                        file_name = f"now_surface_{identifier}.png"
                        crop.save(folder / file_name)
                        parts.append(f"(crop: crops/{file_name}, {crop.width}x{crop.height} px, ~{max(1, round(crop.width * crop.height / 750))} tokens)")
        if box.get("r"):
            standing, painted_span, slope = None, None, ""
            if picture is not None and len(box.get("bg") or "") == 6:
                # (it keeps turning: the ledger's last angle is a moment other than the screenshot's, so the
                # tilt of its edges is read from the pixels, as the angle that makes its upright box smallest)
                scale = picture.shape[1] / width
                reach = math.hypot(box["w"], box["h"]) / 2 + 2
                cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
                x0, y0 = int(max(cx - reach, 0) * scale), int(max(cy - reach, 0) * scale)
                x1, y1 = int(min(cx + reach, width) * scale), int(min(cy + reach, height) * scale)
                target = np.array([int(box["bg"][k:k + 2], 16) for k in (0, 2, 4)])
                mask = np.abs(picture[y0:y1, x0:x1] - target).max(axis=2) <= 40
                ys, xs = np.nonzero(mask)
                if len(xs) >= 50 and len(xs) >= 0.5 * box["w"] * box["h"] * scale * scale:
                    # where the turned shape's paint reaches (its corners stick out of its upright box)
                    painted_span = ((x0 + xs.min()) / scale, (y0 + ys.min()) / scale, (x0 + xs.max() + 1) / scale, (y0 + ys.max() + 1) / scale)
                if identifier in ledger.loops and len(xs) >= 50 and len(xs) >= 0.5 * box["w"] * box["h"] * scale * scale:
                    points = np.stack([xs - xs.mean(), ys - ys.mean()])
                    best = None
                    for tenth in range(0, 900, 5):
                        turn = math.radians(tenth / 10)
                        u = points[0] * math.cos(turn) + points[1] * math.sin(turn)
                        v = -points[0] * math.sin(turn) + points[1] * math.cos(turn)
                        size = (u.max() - u.min()) * (v.max() - v.min())
                        if best is None or size < best[0]:
                            best = (size, tenth / 10)
                    standing = min(best[1], 90 - best[1])
                    if standing >= 1:
                        slope = ", its top edge sloping down to the right" if best[1] < 45 else ", its top edge sloping up to the right"
            if standing is not None:
                parts.append(f"turned {box['r']:g} degrees at the ledger's last frame, but it keeps turning: in the screenshot its edges stand "
                             f"{standing:.0f} degrees off the horizontal{slope} (read from the pixels)")
            else:
                parts.append(f"turned {box['r']:g} degrees")
            if painted_span is not None:
                parts.append("its paint spans {:.0f},{:.0f}-{:.0f},{:.0f} (from the pixels)".format(*painted_span))
        if box.get("st"):
            parts.append(box["st"])
        if box.get("bl"):
            parts.append("blurs what is behind it")
        if box.get("a", 1) < 0.98 and not caret(identifier):
            parts.append(f"opacity {box.get('a', 1):.2f}")
        visible = box.get("v")
        edge = on_screen_share(box)
        if edge < 0.98:
            parts.append(f"{round(edge * 100)}% on screen")
        elif visible is not None and visible < 0.98:
            parts.append(f"{round(visible * 100)}% visible (clipped)")
        veil = None
        for other, o in veils:
            if other == identifier or other in chain(identifier) or identifier in chain(other) or paint_key(other) <= paint_key(identifier):
                continue
            seen = on_screen_share(box)
            area = box["w"] * box["h"]
            if area > 0 and overlap(o, box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]) / area >= 0.5 and seen > 0:
                veil = other
        if veil is not None:
            parts.append(f"seen through the see-through {label_of(veil)} ({state[veil]['bg']}) over it, so darker or tinted on the screen")
        by, share = cover(identifier)
        if by is not None and 0.03 <= share < 0.98:
            parts.append(f"{round(share * 100)}% under {label_of(by)}")
        if band and box["y"] + box["h"] <= band + 2:
            parts.append("under the status bar (not clearly readable there)" if box.get("txt") else "under the status bar")
        return "  " * min(depth(identifier), 8) + " ".join(parts)
    if not out and background is None:
        return []
    facts = []
    if picture is not None and band:
        # the status bar's text (drawn by the system over the app): its colour, read from the clock's place
        scale = picture.shape[1] / width
        region = picture[int(band * 0.25 * scale):int(band * 0.8 * scale), int(20 * scale):int(120 * scale)].reshape(-1, 3)
        if len(region):
            bins, counts = unique_rows(region // 16, return_counts=True)
            order = np.argsort(-counts, kind="stable")
            ground = bins[order[0]]
            ink_bin = next((bins[index] for index in order[1:8] if np.abs(bins[index] - ground).sum() * 16 >= 200 and counts[index] >= 0.01 * len(region)), None)
            if ink_bin is not None:
                members = region[(region // 16 == ink_bin).all(axis=1)]
                text = "%02x%02x%02x" % tuple(int(np.median(members[:, k])) for k in range(3))
                tone = "light" if members.mean() > 128 else "dark"
                facts.append(f"status bar text {text} ({tone})")
    if band and picture is not None:
        # the status bar itself (its icons, the camera's cutout): a small crop, and the cutout's place
        from PIL import Image
        scale = picture.shape[1] / width
        strip = picture[:int(band * scale)].astype(np.uint8)
        dark = (strip.max(axis=2) < 12)
        middle = dark[:, int(width * 0.3 * scale):int(width * 0.7 * scale)]
        # (the rows where a long run of black crosses the middle, then the columns black in most of those rows)
        pill_rows = np.nonzero(middle.sum(axis=1) > 40 * scale)[0]
        if len(pill_rows) >= 3 * scale:
            rows = np.arange(pill_rows[0], pill_rows[-1] + 1)
            # (its full width is that of its widest row, at the middle of its rounded ends)
            widest = rows[int(np.argmax(middle[rows].sum(axis=1)))]
            columns = np.nonzero(middle[widest])[0]
        if len(pill_rows) >= 3 * scale and dark.mean() > 0.9:
            # (a status bar black from edge to edge: no cutout stands apart from it)
            facts.append("the status bar area is black from edge to edge, with no clock or icons drawn")
            pill_rows = []
        if len(pill_rows) >= 3 * scale and len(columns):
            left, right = columns[0] / scale + width * 0.3, (columns[-1] + 1) / scale + width * 0.3
            top, bottom = rows[0] / scale, (rows[-1] + 1) / scale
            if right - left > 40 and middle[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1].mean() > 0.6:
                facts.append(f"a black camera cutout (pill) at {left:.0f},{top:.0f}-{right:.0f},{bottom:.0f}")
        crop = Image.fromarray(strip) if strip.shape[0] >= 1 and strip.shape[1] >= 1 else None
        if crop is not None:
            crop.thumbnail((402, 60))
            folder = run / "crops"
            folder.mkdir(exist_ok=True)
            crop.save(folder / "now_statusbar.png")
        if crop is not None:
            facts.append(f"status bar crop: crops/now_statusbar.png ({crop.width}x{crop.height} px, ~{max(1, round(crop.width * crop.height / 750))} tokens)")
    if band:
        # what the status bar's text says (the clock), as the screenshot's reading gives it
        # (an app's own text that runs under the status bar is listed with its element, not here)
        own = {str(box.get("txt") or "").strip().lower() for box in state.values() if box.get("txt")}
        for line in sorted((line for line in lines if line["y"] + line["h"] / 2 < band and str(line["txt"]).strip().lower() not in own),
                           key=lambda line: line["x"])[:3]:
            tight = ""
            if picture is not None:
                # (the reading's box is loose: the tight box of the letters, from the pixels)
                scale = picture.shape[1] / width
                x0, y0 = int(max(line["x"] - 2, 0) * scale), int(max(line["y"] - 2, 0) * scale)
                x1, y1 = int(min(line["x"] + line["w"] + 2, width) * scale), int(min(line["y"] + line["h"] + 2, band + 4) * scale)
                region = picture[y0:y1, x0:x1].astype(np.int16)
                if region.shape[0] > 4 and region.shape[1] > 4:
                    frame = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
                    values, counts = unique_rows(frame, return_counts=True)
                    mask = np.abs(region - values[int(np.argmax(counts))]).max(axis=2) > 64
                    if mask.sum() >= 4:
                        rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
                        tight = (f", ink {(x0 + columns[0]) / scale:.1f},{(y0 + rows[0]) / scale:.1f}-"
                                 f"{(x0 + columns[-1] + 1) / scale:.1f},{(y0 + rows[-1] + 1) / scale:.1f}")
            facts.append(f"status bar reads {quote(str(line['txt'])[:20])} at {line['x']:.0f},{line['y']:.0f}-{line['x'] + line['w']:.0f},{line['y'] + line['h']:.0f}{tight}")
    if picture is not None:
        # iOS's scroll edge effect: a system blur over the top (or bottom) of a scroll view, with no fill of its
        # own. What scrolls under it is blurred, so colours spread past their edges (into the side margins).
        scale = picture.shape[1] / width
        for identifier, box in state.items():
            if "ScrollEdgeEffectView" not in (box.get("name") or "") or "BackdropView" in (box.get("name") or "") or box.get("a", 0) < 0.5:
                continue
            blur = next((state[other] for other in state if "CABackdropLayer" in (state[other].get("name") or "") and identifier in chain(other)
                         and state[other].get("a", 0) > 0.5), box)
            top, bottom = max(blur["y"], 0), min(blur["y"] + blur["h"], height)
            if bottom - top < 8:
                continue
            middle = int((top + bottom) / 2 * scale)
            edge = lambda x0, x1: "%02x%02x%02x" % tuple(int(v) for v in np.median(picture[middle - 2:middle + 3, int(x0 * scale):int(x1 * scale)].reshape(-1, 3), axis=0))
            facts.append(f"a system blur (the scroll edge effect) lies over {blur['x']:.0f},{top:.0f}-{blur['x'] + blur['w']:.0f},{bottom:.0f}: what scrolls under it "
                         f"is blurred there, its colours spreading past their own edges (at y {(top + bottom) / 2:.0f} the screen's left edge shows "
                         f"{edge(0, 3)}, its right edge {edge(width - 3, width)})")
            break
    if picture is not None and band and str(ledger.header.get("platform", "")).startswith("android"):
        # a handle the system draws at a screen edge (an edge panel's tab): the outermost columns differ from those
        # just inside along a run of rows, where no element of the app reaches the edge differently
        scale = picture.shape[1] / width
        for side, outer, inner in (("right", width - 1.5, width - 8), ("left", 1.5, 8)):
            a, b = picture[:, int(outer * scale)].astype(int), picture[:, int(inner * scale)].astype(int)
            differs = np.abs(a - b).max(axis=1) >= 3  # (the tab is faint: a few units lighter)
            rows = np.nonzero(differs[int(band * scale):int((height - 60) * scale)])[0] + int(band * scale)
            if len(rows) >= 30 * scale:
                runs, start, last = [], rows[0], rows[0]
                for row in rows[1:]:
                    if row - last > 3 * scale:
                        runs.append((start, last))
                        start = row
                    last = row
                runs.append((start, last))
                # (only where the app's side of it is plain: along a keyboard or a list the edge differs for other reasons)
                marks = [(top, bottom) for top, bottom in runs if 60 * scale <= bottom - top <= 180 * scale
                         and b[top:bottom + 1].std(axis=0).max() <= 4][:2]
                if marks:
                    facts.append(f"at the {side} screen edge the outermost pixels differ from those just inside at y "
                                 + ", ".join(f"{top / scale:.0f}-{(bottom + 1) / scale:.0f}" for top, bottom in marks)
                                 + " (a thin mark no element of the app draws there, such as an edge panel's tab the system draws)")
    keyboards = [event for event in ledger.events if event["kind"] == "keyboard"]
    if keyboards and keyboards[-1].get("show") and picture is not None:
        # the system keyboard is drawn by the system: a small crop of it shows its layout and labels
        from PIL import Image
        x, y, w, h = keyboards[-1]["to"]
        scale = picture.shape[1] / width
        crop = Image.fromarray(picture[int(max(y, 0) * scale):int(min(y + h, height) * scale), int(max(x, 0) * scale):int(min(x + w, width) * scale)].astype(np.uint8))
        if crop.width > 8 and crop.height > 8:
            crop.thumbnail((360, 360))
            folder = run / "crops"
            folder.mkdir(exist_ok=True)
            crop.save(folder / "now_keyboard.png")
            facts.append(f"system keyboard {x:g},{y:g}-{x + w:g},{y + h:g} (crop: crops/now_keyboard.png, {crop.width}x{crop.height} px, ~{max(1, round(crop.width * crop.height / 750))} tokens)")
            # the suggestion bar's words (QuickType), as the screenshot's reading gives them, with the typographic
            # quotes and apostrophes iOS draws (the reading flattens them to straight ones)
            suggestions = sorted((line for line in lines if y <= line["y"] + line["h"] / 2 <= y + 50), key=lambda line: line["x"])
            if suggestions and str(ledger.header.get("platform", "ios")).startswith("ios"):
                def typographic(text):
                    text = re.sub(r'^"(.*)"$', "\u201c\\1\u201d", str(text))
                    return text.replace("'", "\u2019")
                facts.append("keyboard suggestions, left to right: " + ", ".join(f"{typographic(line['txt'])} at x {line['x']:.0f}-{line['x'] + line['w']:.0f}" for line in suggestions[:3]))
            # the keys' labels as drawn (the reading of the screenshot), grouped in rows
            keys = sorted((line for line in lines if y + 50 < line["y"] + line["h"] / 2 <= y + h and len(str(line["txt"]).strip()) <= 12), key=lambda line: (line["y"], line["x"]))
            rows = []
            for line in keys:
                middle = line["y"] + line["h"] / 2
                if rows and abs(rows[-1][0] - middle) <= 12:
                    rows[-1][1].append(line)
                else:
                    rows.append([middle, [line]])
            # (single letters are often missed by the reading, so only the bottom row's labels are given: they are
            # words such as "123", a language label on the space bar, "return")
            bottom = [line for line in rows[-1][1] if len(str(line["txt"]).strip()) >= 2] if rows else []
            if bottom:
                facts.append("keyboard bottom row reads: " + ", ".join(f"{quote(str(line['txt']).strip())} at x {line['x']:.0f}-{line['x'] + line['w']:.0f}"
                                                                     for line in sorted(bottom, key=lambda line: line["x"])))
    try:
        taken = float((run / "before.t").read_text())
    except (OSError, ValueError):
        taken = None
    if action is not None and taken is not None and taken > action:
        # The "before" picture shows the screen once the action had begun: the layers as recorded
        # just before the action say what the background was then.
        colour = ledger_background(ledger, action, band)
        if colour:
            facts.append(f"before the action the screen's main background was {colour} (from the recorded layers: the \"before\" screenshot was taken after the action began)")
    elif (run / "before.png").is_file():
        try:
            from PIL import Image
            earlier = np.asarray(Image.open(run / "before.png").convert("RGB"), dtype=np.int16)
            scale = earlier.shape[1] / width
            body = earlier[int((band + 10) * scale)::7, ::7].reshape(-1, 3)
            values, counts = unique_rows(body, return_counts=True)
            facts.append("before the action the screen's main background was " + "%02x%02x%02x" % tuple(int(v) for v in values[int(np.argmax(counts))]))
        except OSError:
            pass
    changed_now = set()
    if action is not None:
        # what of the listed screen is not as it was just before the action
        earlier = state_before(ledger, action)
        if earlier:
            fresh, moved, looks = [], [], []
            shown_before = [box for box in earlier.values() if box.get("a", 1) > 0.02]
            altered = []
            for identifier in out:
                now, then = state[identifier], earlier.get(identifier)
                head = re.match(r'(.*?) (?:"|-?\d)', describe(identifier).strip())
                name = f"{head.group(1) if head else ledger.label(identifier)} {round(now['x']):d},{round(now['y']):d}"
                # (an element now drawn exactly where another one stood before, looking the same, changes nothing there)
                same_place = any(all(abs(float(old.get(k) or 0) - float(now.get(k) or 0)) <= 0.5 for k in ("x", "y", "w", "h"))
                                 and all(old.get(k) == now.get(k) for k in ("bg", "txt", "img")) for old in shown_before
                                 if 0 <= old["x"] < width and 0 <= old["y"] < height)
                if then is None or then.get("a", 1) <= 0.02:
                    if not same_place:
                        fresh.append(name)
                        altered.append(identifier)
                elif any(abs(float(now.get(k) or 0) - float(then.get(k) or 0)) > 0.5 for k in ("x", "y", "w", "h")):
                    if not same_place:
                        moved.append(name)
                        altered.append(identifier)
                elif (any(now.get(k) != then.get(k) for k in ("bg", "txt", "tc", "img", "bc", "sc", "sf", "sw", "st", "rad"))
                      or abs(float(now.get("se", 1) or 0) - float(then.get("se", 1) or 0)) > 0.005
                      or abs(float(now.get("a", 1)) - float(then.get("a", 1))) > 0.05):
                    looks.append(name)
                    altered.append(identifier)
            changed_now.update(altered)
            said = lambda names: ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
            parts = ([f"new {said(fresh)}"] if fresh else []) + ([f"moved or resized {said(moved)}"] if moved else []) + ([f"changed look {said(looks)}"] if looks else [])
            facts.append("since just before the action: " + ("; ".join(parts) + "; every other listed element is as it was" if parts else "every listed element is as it was"))
    lines = ["Screen now (the settled screen as a screenshot would show it; boxes left,top-right,bottom (width x height); colours rrggbb; nested as held; "
             "of two things that meet, the later line is painted over the earlier):"]
    hidden = len(covered)
    lines += [f" ({fact})" for fact in facts]
    if os.environ.get("TAPE_BRIEF") == "1" and action is not None:
        # the brief form: in full only what is not as it was before the action (and what holds it); the rest of the
        # screen in short, its texts and pictures where they are (for an agent that also has the screenshot)
        keep = set()
        for identifier in changed_now:
            keep.update(link for link in chain(identifier) if link in shown_set)
        full = [identifier for identifier in out if identifier in keep][:80]
        for identifier in full:
            lines.append(" " + describe(identifier))
        short = []
        for identifier in out:
            box = state[identifier]
            if identifier in keep or not (box["x"] < width and box["y"] < height and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0):
                continue
            where = f"{box['x']:.0f},{box['y']:.0f}-{box['x'] + box['w']:.0f},{box['y'] + box['h']:.0f}"
            if box.get("txt"):
                short.append(f'{quote(str(box["txt"])[:60])} {where}')
            elif box.get("img"):
                short.append(f"picture {where}")
            if len(short) >= 120:
                break
        if short:
            lines.append(" (unchanged since before the action, in short: " + "; ".join(short) + ")")
        return lines
    for identifier in out[:80]:
        lines.append(" " + describe(identifier))
    if len(out) > 80:
        rest = [state[identifier] for identifier in out[80:]]
        on = [box for box in rest if box["x"] < width and box["y"] < height and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0]
        span = ""
        if on:
            left, top = min(box["x"] for box in on), min(box["y"] for box in on)
            right, bottom = max(box["x"] + box["w"] for box in on), max(box["y"] + box["h"] for box in on)
            span = f": the {len(on)} of them on the screen lie within {left:g},{top:g}-{right:g},{bottom:g}"
            kinds = sorted({(box["w"], box["h"]) for box in on})
            if len(kinds) == 1:
                ys = sorted({box["y"] for box in on})
                span += f", all {kinds[0][0]:g}x{kinds[0][1]:g}, in {len(ys)} row(s) from y {ys[0]:g} to {ys[-1]:g}"
        lines.append(f" (+{len(out) - 80} more elements, further down the list{span})")
        # what a screenshot shows of them all the same: their texts, pictures and plain fills on the screen, in short
        # (a real page holds hundreds of elements; the texts are what a reader most often needs)
        short = []
        for identifier in out[80:]:
            box = state[identifier]
            if not (box["x"] < width and box["y"] < height and box["x"] + box["w"] > 0 and box["y"] + box["h"] > 0):
                continue
            where = f"{box['x']:.0f},{box['y']:.0f}-{box['x'] + box['w']:.0f},{box['y'] + box['h']:.0f}"
            if box.get("txt"):
                short.append(f'{quote(str(box["txt"])[:60])} {where}')
            elif box.get("img"):
                short.append(f"picture {where}")
            if len(short) >= 100:
                break
        if short:
            lines.append(" (of those, the texts and pictures on the screen, in short: " + "; ".join(short) + ")")
    if hidden:
        def hidden_line(identifier):
            box = state[identifier]
            text = f' "{str(box.get("txt"))[:24]}"' if box.get("txt") else ""
            fill = f" fill {box['bg']}" if box.get("bg") and not text else ""
            by = covered[identifier]
            return f"{ledger.label(identifier)}{text} {box['x']:.0f},{box['y']:.0f}-{box['x'] + box['w']:.0f},{box['y'] + box['h']:.0f}{fill}" + (f" under {label_of(by)}" if by is not None else "")
        listed = [hidden_line(identifier) for identifier in list(covered)[:8]]
        lines.append(f" (wholly covered by something opaque, so not seen and not listed above: {hidden} element(s): " + "; ".join(listed)
                     + (f"; and {hidden - 8} more" if hidden > 8 else "") + ")")
    return lines


def state_before(ledger, action):
    """The recorded layers as they were just before the action."""
    state = {}
    for tick in ledger.ticks:
        if tick["t"] >= action:
            break
        for layer in tick.get("new", []):
            state[layer["id"]] = dict(layer)
        for key, delta in tick.get("ch", {}).items():
            if int(key) in state:
                state[int(key)].update(delta)
        for gone in tick.get("gone", []):
            state.pop(gone, None)
    return state


def ledger_background(ledger, action, band):
    """The most common colour of the screen below the status bar as the recorded layers painted it just
    before the action: the fills composed in paint order on a coarse grid (texts and pictures left out)."""
    state = state_before(ledger, action)
    if not state:
        return None
    width, height = ledger.header["screen"]

    def chain(identifier):
        out, seen = [], set()
        while identifier is not None and identifier not in seen:
            seen.add(identifier)
            out.append(identifier)
            identifier = ledger.layers.get(identifier, {}).get("parent")
        return out

    fills = []
    for identifier, box in state.items():
        fill = box.get("bg") or ""
        if len(fill) not in (6, 8) or box.get("a", 0) <= 0.02 or (box.get("v") is not None and box["v"] <= 0.02):
            continue
        alpha = (int(fill[6:], 16) / 255 if len(fill) == 8 else 1.0) * min(box.get("a", 1), 1)
        rgb = np.array([int(fill[k:k + 2], 16) for k in (0, 2, 4)], dtype=float)
        order = stacking_key(box)
        if order is None:
            order = tuple(reversed([state[link].get("o", 0) if link in state else 0 for link in chain(identifier)]))
        fills.append((order, box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"], rgb, alpha))
    fills.sort(key=lambda item: item[0])
    counts = {}
    for y in np.arange(band + 10, height, 14):
        for x in np.arange(4, width, 14):
            colour = np.array([255.0, 255.0, 255.0])
            painted = False
            for _, x0, y0, x1, y1, rgb, alpha in fills:
                if x0 <= x < x1 and y0 <= y < y1:
                    colour = colour * (1 - alpha) + rgb * alpha
                    painted = True
            if painted:
                key = "%02x%02x%02x" % tuple(int(round(v)) for v in colour)
                counts[key] = counts.get(key, 0) + 1
    return max(counts, key=counts.get) if counts else None


def final_layers(ledger):
    state = {}
    for tick in ledger.ticks:
        for layer in tick.get("new", []):
            state[layer["id"]] = dict(layer)
        for key, delta in tick.get("ch", {}).items():
            if int(key) in state:
                state[int(key)].update(delta)
        for gone in tick.get("gone", []):
            state.pop(gone, None)
    return state


def holds(clip):
    """An element that keeps one value for 3+ frames in the middle of its own motion while
    something else is still changing: typical of a blocked JS thread."""
    significant = np.array([2, 2, 2, 2, 0.035, 0.035])
    steps = {name: np.abs(np.diff(values[:, :6], axis=0)) for name, values in clip.tracks.items()}
    lines = []
    for name, own in steps.items():
        still = (own <= 1e-8).all(axis=1)
        for first, stop in encoder.runs(still):
            if stop - first < 3 or first == 0 or stop >= len(own):
                continue
            before, after = own[first - 1], own[stop]
            fields = [f for f in range(6) if before[f] >= significant[f] and after[f] >= significant[f]]
            others = any((other[first:stop] > 1e-8).any() for key, other in steps.items() if key != name)
            if not fields or not others:
                continue
            values = clip.tracks[name]
            state = " ".join(f"{name}.{encoder.FIELDS[f]}={encoder.field_value(f, values[first, f])}" for f in fields)
            jump = " ".join(f"{encoder.FIELDS[f]} {encoder.field_value(f, values[stop + 1, f] - values[stop, f])}"
                            if f < 4 else f"{encoder.FIELDS[f]} {round((values[stop + 1, f] - values[stop, f]) * 100)}" for f in fields)
            lines.append(f"Hold {first + 1}-{stop} {state}, then jumps {jump}")
    return lines


def declared_span(ledger, decl):
    """When a declared animation runs, on the ledger's clock: (start, end); end is None when it is not known."""
    begin = decl.get("begin", 0) or 0
    absolute = ledger.header.get("clock") == "CACurrentMediaTime" and begin > decl["at"] - 5
    start = begin if absolute else decl["at"] + (begin if begin < 600 else 0)
    length = (decl.get("spring") or {}).get("settle") or decl.get("dur")
    return start, (start + length if length and length < 3600 else None)


def describe_declared(ledger, decl, start, names=None):
    frame = round((decl["at"] - start) * ledger.fps)
    if names and decl["layer"] in names:
        target = names[decl["layer"]]  # the name its track carries in this burst
    elif decl.get("maskOf") in ledger.layers:
        target = f"{ledger.label(decl['maskOf'])}'s mask"
    elif decl["layer"] in ledger.layers:
        target = ledger.label(decl["layer"])
    else:
        # a layer the recorder does not walk (a mask, a private sublayer): whose it is, is not known
        target = f"unnamed-{decl['name']}" if decl["name"].startswith("CA") else decl["name"]
    if decl.get("animKey") == "_uitcvba":
        # UIKit's own blink animation of the insertion point: the text field it sits in has the focus
        owner = target.split(">")[0]
        return frame, f"{owner}>text-cursor blinking (the caret: text entry is focused there), opacity keyframes {(decl.get('dur') or 0) * 1000:.0f}ms repeating forever", None
    if "transition" in decl:
        return frame, f"{target} cross-dissolve ({decl['transition']}) {(decl.get('dur') or 0) * 1000:.0f}ms", None
    what = decl.get("key", decl["cls"])
    if "spring" in decl:
        spring = decl["spring"]
        zeta = spring["damping"] / (2 * math.sqrt(spring["stiffness"] * spring.get("mass", 1)))
        settle = f"settle {spring['settle'] * 1000:.0f}ms" if spring.get("settle") else "settle time not given"
        nominal = f"{decl['dur'] * 1000:.0f}ms nominal, " if decl.get("dur") else ""
        curve = f"spring k{spring['stiffness']:.0f} c{spring['damping']:.1f} m{spring.get('mass', 1):g} (zeta {zeta:.2f}) {nominal}{settle}"
    else:
        length = f"{decl['dur'] * 1000:.0f}ms" if decl.get("dur") and decl["dur"] < 3600 else "duration not given"
        if not decl.get("dur") and ledger.header.get("clock") == "CACurrentMediaTime" and decl.get("cls") == "CABasicAnimation":
            # an implicit Core Animation action carries no duration of its own
            length = "for the transaction's duration (250ms unless the app set another)"
        if decl.get("easing"):
            pace = decl["easing"]
        elif decl.get("bezier"):
            bezier = tuple(round(v, 2) for v in decl["bezier"])
            pace = BEZIERS.get(bezier, "bezier" + str(bezier))
        else:
            # Core Animation paces an animation without a timing function linearly; elsewhere it is not known
            pace = "linear" if ledger.header.get("clock") == "CACurrentMediaTime" else "(curve not given)"
        curve = f"{pace} {length}"
    if decl.get("timeline"):
        curve = f"driven by {decl['timeline']} position, not by time"
    if decl.get("keyframes", 0) and decl["keyframes"] > 2:
        curve += f" via {decl['keyframes']} keyframes"
    if decl.get("repeat", 0) < 0:
        curve += " repeating forever"
    elif decl.get("repeat", 0) > 1:
        curve += f" x{decl['repeat']:g}"

    def compact(value):
        if isinstance(value, dict):
            return "{" + ",".join(f"{k}:{compact(v)}" for k, v in sorted(value.items())) + "}"
        if isinstance(value, list):
            return "[" + ",".join(compact(v) for v in value) + "]"
        if isinstance(value, (int, float)):
            return f"{round(value, 2):g}"
        text = str(value)
        if text.startswith(("Path 0x", "<CGPath")):
            return "a path"
        if text.lstrip().startswith("(") and "\n" in text:
            # an array as the runtime prints it, cut short by the recorder: its numbers, in order
            import re
            numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
            return "[" + ",".join(f"{round(float(number), 3):g}" for number in numbers) + ("" if text.rstrip().endswith(")") else ",...") + "]"
        return " ".join(text.split())

    values = ""
    if "from" in decl:
        start_offset = decl["from"]
        if decl.get("additive") and isinstance(start_offset, list) and all(isinstance(v, (int, float)) for v in start_offset):
            values = f" by {compact([-v for v in start_offset])}"
        elif decl.get("additive") and isinstance(start_offset, (int, float)):
            values = f" by {compact(-start_offset)}"
        elif decl.get("additive") and isinstance(start_offset, dict):
            parts = []
            if start_offset.get("axis"):
                axis = {"y": "the vertical (y) axis", "x": "the horizontal (x) axis"}.get(start_offset["axis"], "an axis out of the screen plane")
                parts.append(f"flipping by {abs(start_offset.get('turn3', 0)):g} deg about {axis}")
            if abs(start_offset.get("rot", 0)) > 0.05:
                parts.append(f"turning by {-start_offset['rot']:g} deg")
            if abs(start_offset.get("sx", 1) - 1) > 0.001 or abs(start_offset.get("sy", 1) - 1) > 0.001:
                parts.append(f"{'shrinking' if start_offset.get('sx', 1) > 1 else 'growing'} from {start_offset.get('sx', 1):g}x of its final size")
            if abs(start_offset.get("tx", 0)) > 0.05 or abs(start_offset.get("ty", 0)) > 0.05:
                parts.append(f"moving by [{-start_offset.get('tx', 0):g},{-start_offset.get('ty', 0):g}]")
            values = " " + ", ".join(parts) if parts else ""
        elif decl.get("additive"):
            values = f" starting offset {compact(start_offset)}"
        elif what.startswith("transform.rotation") and all(isinstance(v, (int, float)) for v in (start_offset, decl.get("to", decl.get("model")))):
            # Core Animation states rotations in radians
            values = f" from {math.degrees(start_offset):.4g} to {math.degrees(decl.get('to', decl.get('model'))):.4g} deg"
        else:
            values = f" from {compact(start_offset)} to {compact(decl.get('to', decl.get('model')))}"
    begin, delay = decl.get("begin", 0) or 0, ""
    if begin:
        # A plain delay after `at`; only Core Animation may instead give an absolute start time on its own clock.
        absolute = ledger.header.get("clock") == "CACurrentMediaTime" and begin > decl["at"] - 5
        wait = begin - decl["at"] if absolute else begin
        delay = f" after {wait * 1000:.0f}ms" if 0.004 < wait < 600 else (" delayed" if wait >= 600 else "")
    target = target.replace("_UIRefreshControlModernReplicatorView", "pull-to-refresh spinner")
    # The recorder's flag is tested against the samples: a layer that was on the screen in the sample
    # before the declaration could be seen, whatever its new resting place is.
    unseen = (" (on something that could not be seen when it was declared: hidden, transparent or off the screen)"
              if decl.get("hid") and not ledger.shown_at(decl["layer"], decl["at"]) else "")
    return frame, f"{target} {what}{values} {curve}{delay}{unseen}", (target, what, f"{curve}{delay}{unseen}")


def describe_event(ledger, event, when):
    kind = event["kind"]
    if kind == "keyboard":
        x, y, w, h = event["to"]
        length = f", {event['dur'] * 1000:.0f}ms" if event.get("dur") else ""
        return f"System keyboard {'shows' if event.get('show') else 'hides'} {when}: its top edge ends at y={y:g}, height {h:g}{length} (drawn by the system, outside this tape)"
    if kind == "inactive":
        back = next((other["t"] for other in ledger.events if other["kind"] == "active" and other["t"] > event["t"]), None)
        if event.get("why") or event.get("txt"):
            said = f" saying {quote(event['txt'])}" if event.get("txt") else ""
            held = f", blocking for {round((back - event['t']) * 1000)} ms" if back is not None else ""
            why = event.get("why", "system")
            return f"{'An' if why[0] in 'aeiou' else 'A'} {why} dialog took over {when}{said}{held}"
        if back is not None and back - event["t"] < 1.5:
            return f"The app's windows were without focus for {round((back - event['t']) * 1000)} ms from {when} (typical of the app opening its own dialog or sheet)"
        return f"App lost focus {when} and did not get it back: a system prompt or another app is on top, so what the user sees now is not in this tape"
    if kind in ("active", "action"):
        return None
    if kind == "reloaded":
        return f"The page loaded a new document {when}: its clock starts again, so this tape ends there (Screen now is the screen just before it)"
    detail = ", ".join(f"{key} {value}" for key, value in event.items() if key not in ("kind", "t"))
    return f"Event {when}: {kind}" + (f" ({detail})" if detail else "")


def render_burst(ledger, first, last, cut, since=None, carries_on=False):
    # (a burst that the time limit cut is not followed by rest, and the one that carries it on is not
    # preceded by any: their frames meet, instead of each showing five frames of the other's motion as rest)
    built = build(ledger, first, last, 0 if carries_on else REST_FRAMES, 0 if cut else REST_FRAMES)
    clip, start, fps = built["clip"], built["start"], ledger.fps
    lines = []
    # A track that keeps reversing is a loop: say so once instead of listing every turn.
    looping, pulses = [], {}
    by_name = {name: identifier for identifier, name in built["names"].items()}

    def still_going(name, half_cycle=1.2):
        """Whether the element goes on swinging after this burst: it changes again more than a
        full cycle past the burst's last change. (A repeat that ends with the burst is a finite
        animation and is listed as a track.)"""
        identifier = by_name.get(name)
        return identifier is not None and ledger.last_change.get(identifier, 0) > last + 2 * half_cycle
    tickers = {built["names"][identifier] for identifier in built["elements"] if identifier in built["names"]
               and len({shot[identifier].get("txt") for shot in built["snapshots"]}) > 3}
    for name, values in list(clip.tracks.items()):
        reversals = 0
        if name in tickers:
            values[:, :4] = values[0, :4]  # its box follows its text; the text line tells the story
            continue
        for field in range(6):
            turns = [values[index, field] for index in encoder.turning_points(values[:, field], field)]
            swings = np.abs(np.diff(turns))
            # A spring also reverses many times, but its swings die away; a loop keeps its size.
            if len(turns) >= LOOP_TURNS and swings[-1] >= 0.5 * swings[0]:
                reversals = max(reversals, len(turns))
            elif (len(turns) >= 3 and swings.min() >= 0.9 * swings.max() and swings.min() >= (0.05 if field >= 4 else 2)
                  and still_going(name, float(np.median(np.diff(encoder.turning_points(values[:, field], field)))) / fps
                                  if len(encoder.turning_points(values[:, field], field)) > 1 else 1.2)):
                # the same swing three times over, and it goes on after this burst: a pulse the app drives itself
                reversals = max(reversals, len(turns))
                between = sorted({round(float(turn) * (100 if field >= 4 else 1), 1) for turn in turns})
                spots = encoder.turning_points(values[:, field], field)
                period = round(2 * float(np.median(np.diff(spots))) * 1000 / fps) if len(spots) > 1 else 0
                pulses[name] = f"{encoder.FIELDS[field]} between {between[0]:g} and {between[-1]:g}, one cycle about {period} ms"
        if reversals:
            detail = f": {pulses[name]}" if name in pulses else ""
            looping.append(f"{name}: keeps changing back and forth ({reversals} reversals in {len(values) * 1000 // fps} ms), a loop rather than a transition{detail}")
            built.setdefault("qa_looping", []).append((name, values.copy()))
            del clip.tracks[name]
    for name in [name for name in clip.tracks if any(part in name for part in SCROLL_CHROME)]:
        del clip.tracks[name]  # scroll indicators and edge effects: system chrome, not the app's content
    # Ambient motion: an element that keeps shifting by a little for most of the burst (a floating
    # card, a slowly breathing background) is said once, with how far it strays, not row by row.
    drifting, strays = [], [0.0, 0.0]
    for name, values in list(clip.tracks.items()):
        busy = np.flatnonzero((np.abs(np.diff(values[:, :6], axis=0)) > 1e-9).any(axis=1))
        identifier = by_name.get(name)
        if identifier is None or len(busy) < 30 or busy[-1] - busy[0] < 1.5 * fps:
            continue
        turned = [shot[identifier].get("r") or 0 for shot in built["snapshots"] if identifier in shot]
        reach, turn = float(np.ptp(values[:, :4], axis=0).max()), (max(turned) - min(turned) if turned else 0)
        if reach <= 12 and np.ptp(values[:, 4]) <= 0.05 and np.ptp(values[:, 5]) <= 0.03 and turn <= 3:
            drifting.append(name)
            built.setdefault("qa_drifting", []).append((name, reach))
            strays = [max(strays[0], reach), max(strays[1], turn)]
            del clip.tracks[name]
    if drifting and clip.tracks:
        remaining = sorted(clip.tracks, key=lambda name: clip.tracks[name][0, 6])
        for rank, name in enumerate(remaining):
            clip.tracks[name][:, 6] = rank
    alike = fold_alike(clip)
    if clip.tracks:
        grouped = encoder.Clip(clip.fps, clip.size, clip.frames, clip.tracks)
        lines.append(f"{clip.size[0]}x{clip.size[1]} f0-{clip.frames[-1]} @{fps}")
        lines += encoder.encode_cohort(grouped).rstrip("\n").split("\n")
    else:
        lines.append(f"{clip.size[0]}x{clip.size[1]} f0-{clip.frames[-1]} @{fps}")
    # A display that changed its refresh rate during the burst: frames are counted at the fastest
    # rate, so while it ran slower the samples are more than one frame apart.
    paced = ledger.rate_spans(start, start + clip.frames[-1] / fps)
    spans = [(max(0, round((low - start) * fps)), min(int(clip.frames[-1]), round((high - start) * fps)), rate) for low, high, rate in paced]
    spans = [span for span in spans if span[1] > span[0]]
    if any(rate != fps for _, _, rate in spans):
        told = ", ".join(f"{rate:g} Hz f{low}-{high}" for low, high, rate in spans)
        slowest = min(rate for _, _, rate in spans)
        rate_line = (f"Frame rate: {told} (frames are counted at {fps:g} Hz" + (
            f"; at the lower rate samples are {fps / slowest:.3g} frames apart)" if slowest < fps
            else ", the rate while the screen changed)"))
    else:
        rate_line = None
    # Stalls inside the burst, and one that was already under way when the first change was sampled.
    window_end = start + (clip.frames[-1] - 0.5) / fps  # (the frames printed run on for a few past the last change)
    stalls = [stall for stall in ledger.stalls if stall["from"] <= max(last, window_end) and (stall["from"] >= first - 0.05 or stall["to"] > first)]
    # A stall that ends at the first sample of the burst hid how the change began.
    opening = [stall for stall in ledger.stalls if stall not in stalls and first - 0.05 <= stall["to"] <= first + 0.05]
    if since is not None and since < first - 0.05:
        # the action's time is known: everything unsampled between it and the first sample counts
        opening = [stall for stall in ledger.stalls if stall not in stalls and stall["to"] > since and stall["from"] < first]
    unsampled_ms, reach = 0.0, None
    for stall in sorted(opening, key=lambda stall: stall["from"]):
        # (counted from the action only when the line says "between the action and": an action that
        # falls inside the gap just before the first change does not shorten the gap)
        low = max(stall["from"], since if since is not None and since < first - 0.05 else stall["from"], reach if reach is not None else stall["from"])
        high = min(stall["to"], first + 0.05)
        if high > low:
            unsampled_ms += (high - low) * 1000
        reach = max(reach or high, high)
    gaps = [(round((stall["from"] - start) * fps), round((stall["to"] - start) * fps)) for stall in stalls]

    blind = set()
    for low, high in gaps:
        blind.update(range(low + 1, high))  # the two frames at its ends were sampled
    # (a sample taken late is placed inside the gap that delayed it: that frame is a sampled one)
    blind -= {round((tick["t"] - start) * fps) for tick in ledger.ticks}
    placed_late = {round((tick["t"] - start) * fps) for tick in ledger.ticks} & {frame for low, high in gaps for frame in range(low + 1, high)}

    def unsampled(line):
        """A hold, a repeat or a sudden step is a claim about consecutive samples: where the frames
        in question were mostly not sampled at all, nothing of the kind was observed."""
        import re
        span = re.match(r"(?:Repeat|Hold) (\d+)-(\d+)", line)
        if span:
            frames = range(int(span.group(1)), int(span.group(2)) + 1)
            return sum(1 for frame in frames if frame in blind) >= 0.5 * len(frames)
        step = re.match(r"\s+\w+ step (\d+):", line)
        return bool(step) and any(frame in blind for frame in (int(step.group(1)), int(step.group(1)) + 1))

    lines[:] = [line for line in lines if not unsampled(line)]

    def from_last_sample(line):
        import re
        row = re.match(r"^(\s+)(\d+)(-)(\d+) (.*)$", line)
        if row and int(row.group(2)) in blind:
            low = max(0, max(low for low, high in gaps if low < int(row.group(2)) < high))
            return f"{row.group(1)}{low}{row.group(3)}{row.group(4)} {row.group(5)}"

        def span(match):
            begin = int(match.group(1))
            if begin in blind:
                begin = max(0, max(low for low, high in gaps if low < begin < high))
            return f"f{begin}-{match.group(2)}"

        return line if line.startswith(("Main thread", "Across the gap", "The display")) else re.sub(r"\bf(\d+)-(\d+)\b", span, line)

    lines[:] = [from_last_sample(line) for line in lines]

    def two_legs(lines):
        """A row whose value returns to where it began has no gates of its own ("/ -"): when it
        made one turn on the way, it is written as the way out and the way back."""
        import re
        out, owner, index = [], None, 0
        while index < len(lines):
            line = lines[index]
            head = re.match(r"^(\S.*?)(?: \(first seen @\d+\))?: ", line)
            if head and not line.startswith(" "):
                owner = head.group(1)
            several = re.match(r"^ (\d+)-(\d+) ([xywhas]{2,}) .+ / -$", line)
            if several and owner in clip.tracks:
                letters = several.group(3)
                turns = [re.match(r"^ ([xywhas]) turns (\d+):(\S+)$", lines[index + 1 + k]) if index + 1 + k < len(lines) else None for k in range(len(letters))]
                begin, end = int(several.group(1)), int(several.group(2))
                if all(turns) and sorted(turn.group(1) for turn in turns) == sorted(letters) and all(begin < int(turn.group(2)) < end for turn in turns):
                    for turn in turns:
                        field, peak = encoder.FIELDS.index(turn.group(1)), int(turn.group(2))
                        values, leave = clip.tracks[owner][:, field], int(turn.group(2))
                        while leave + 1 < end and abs(values[leave + 1] - values[peak]) < 1e-9:
                            leave += 1
                        out.append(f" {begin}-{peak} {turn.group(1)} {encoder.field_value(field, values[peak])} / {gates(list(range(begin, peak + 1)), list(values[begin:peak + 1]))}")
                        out.append(f" {leave}-{end} {turn.group(1)} {encoder.field_value(field, values[end])} / {gates(list(range(leave, end + 1)), list(values[leave:end + 1]))}")
                    index += 1 + len(letters)
                    continue
            row = re.match(r"^ (\d+)-(\d+) ([xywhas]) (\S+) / (-|\d+ \d+ \d+)$", line)
            if row and row.group(5) != "-" and owner in clip.tracks:
                span = clip.tracks[owner][int(row.group(1)):int(row.group(2)) + 1, encoder.FIELDS.index(row.group(3))]
                if not (len(span) and abs(span[-1] - span[0]) < 0.15 * np.ptp(span)):
                    row = None  # an ordinary one-way row
            turn = re.match(r"^ ([xywhas]) turns (\d+):(\S+)$", lines[index + 1]) if row and index + 1 < len(lines) else None
            if row and turn and turn.group(1) == row.group(3) and owner in clip.tracks:
                begin, end, peak = int(row.group(1)), int(row.group(2)), int(turn.group(2))
                field = encoder.FIELDS.index(row.group(3))
                values = clip.tracks[owner][:, field]
                if begin < peak < end and end < len(values):
                    shown = lambda value: encoder.field_value(field, value)
                    # it may rest at the turning point for a while: the way back starts from the last frame of that rest
                    leave = peak
                    while leave + 1 < end and abs(values[leave + 1] - values[peak]) < 1e-9:
                        leave += 1
                    out.append(f" {begin}-{peak} {row.group(3)} {shown(values[peak])} / {gates(list(range(begin, peak + 1)), list(values[begin:peak + 1]))}")
                    out.append(f" {leave}-{end} {row.group(3)} {shown(values[end])} / {gates(list(range(leave, end + 1)), list(values[leave:end + 1]))}")
                    index += 2
                    continue
            out.append(line)
            index += 1
        return out

    lines[:] = [from_last_sample(line) for line in two_legs(lines)]

    def stop_at_breaks(lines):
        """A row never runs across frames in which its element was out of the tree: it ends at the
        last frame before the break (what the element is when it comes back is said on its own line)."""
        import re
        breaks = {built["names"][identifier]: spans for identifier, spans in built["returned"].items() if identifier in built["names"]}
        if not breaks:
            return lines
        out, owner = [], None
        for line in lines:
            head = re.match(r"^(\S.*?)(?: \(first seen @\d+\))?: ", line)
            if head and not line.startswith(" "):
                owner = head.group(1)
            row = re.match(r"^ (\d+)-(\d+) ([xywhas]+) (.+) / (.+)$", line)
            if row and owner in breaks and owner in clip.tracks:
                begin, end = int(row.group(1)), int(row.group(2))
                away = min((a for a, b in breaks[owner] if begin < a <= end), default=None)
                if away is not None:
                    stop = away - 1
                    for letter in row.group(3):
                        field = encoder.FIELDS.index(letter)
                        values = clip.tracks[owner][:, field]
                        if stop > begin and abs(values[stop] - values[begin]) > 1e-9:
                            out.append(f" {begin}-{stop} {letter} {encoder.field_value(field, values[stop])} / "
                                       f"{gates(list(range(begin, stop + 1)), list(values[begin:stop + 1]))}")
                    continue
                inside = next(((a, b) for a, b in breaks[owner] if a <= begin < b), None)
                if inside:
                    # A row that begins while the element is away describes nothing that was sampled up to
                    # its return: it is written from the frame the element came back in (a text swapped
                    # between a fade-out and a fade-in comes back faint and then fades in).
                    back = inside[1]
                    for letter in row.group(3):
                        field = encoder.FIELDS.index(letter)
                        values = clip.tracks[owner][:, field]
                        if end > back and abs(values[end] - values[back]) > 1e-9:
                            out.append(f" {back}-{end} {letter} {encoder.field_value(field, values[end])} / "
                                       f"{gates(list(range(back, end + 1)), list(values[back:end + 1]))}")
                    continue
            out.append(line)
        return out

    lines[:] = stop_at_breaks(lines)
    for name, slot in built["first_seen"].items():
        head = next((index for index, line in enumerate(lines) if line.startswith(f"{name}: ")), None)
        if head is not None:
            lines[head] = f"{name} (first seen @{slot}): " + lines[head][len(name) + 2:]
        elif name in clip.tracks:
            lines.append(f"{name} was first seen @{slot}")
    if rate_line:
        lines.insert(1, rate_line)
    lines += alike + [line for line in holds(clip) if not unsampled(line)]
    told = [from_last_sample(line) for line in content_lines(built, ledger.ancestors) if not any(part in line for part in SCROLL_CHROME)]
    if drifting:
        import math as _math
        # their small turns and clip changes are part of the same drift
        told = [line for line in told if not any(line.startswith((f"{name} rotation ", f"{name} visible part ")) for name in drifting)]
        turn = f" and {_math.ceil(strays[1] * 10) / 10:g} deg of turn" if strays[1] > 0.05 else ""
        told.append(f"{len(drifting)} element(s) drift slowly through this burst (ambient motion: each stays within {_math.ceil(strays[0]):g} pt "
                    f"of its place and size{turn}; their paths are not listed): {name_span(drifting, 8)}")
    def flash_across_gap(line):
        import re
        flash = re.search(r" @(\d+) for (\d+) frame\(s\), then back$", line)
        if flash and any(low < int(flash.group(1)) + int(flash.group(2)) and high > int(flash.group(1)) - 1 for low, high in gaps):
            return (line[:flash.start()] + f" @{flash.group(1)}, back by @{int(flash.group(1)) + int(flash.group(2))} "
                    f"(the main thread did not run in between: for how many refreshes it was on screen is not known)")
        return line

    lines += [flash_across_gap(line) for line in told] + looping
    if built["tremble"]:
        lines.append(f"{built['tremble'][0]} element(s) go on shifting by less than a unit until f{built['tremble'][1]} "
                     f"(too little to see; not listed, but the screen is not at rest until then)")
    if built["swept"]:
        def ranges(identifier):
            # how far each edge of the reported frame went within this burst (an id can have had an
            # earlier life on another screen: that is not this burst's business)
            samples = [box for box in ledger.swept[identifier][1] if first - 0.5 / fps <= box["t"] <= last + 0.5 / fps]
            edges = {"left": [box["x"] for box in samples], "right": [box["x"] + box["w"] for box in samples],
                     "top": [box["y"] for box in samples], "bottom": [box["y"] + box["h"] for box in samples]}
            return ", ".join(f"{edge} edge {min(values):g}..{max(values):g}" for edge, values in edges.items() if values and max(values) - min(values) >= 20)
        shown = [f"{ledger.label(identifier)}" + (f" ({ranges(identifier)})" if ranges(identifier) else "") for identifier in built["swept"][:3]]
        more = f" (+{len(built['swept']) - 3} more)" if len(built["swept"]) > 3 else ""
        lines.append(f"The frame SwiftUI reports for {'; '.join(shown)}{more} keeps stretching and shrinking around a part that never changes, "
                     f"which is the box used here: something sweeps across it (a sheen, a glow) and the reported frame takes that in; "
                     f"the element itself is not shown to move")
    for event in ledger.events:
        if not first - 0.4 <= event["t"] <= last + 0.4:
            continue
        at = round((event["t"] - start) * fps)
        beyond = int(clip.frames[-1])
        line = describe_event(ledger, event, f"@{at}" if 0 <= at <= beyond else f"{round((start - event['t']) * 1000)} ms before f0" if at < 0
                              else f"{round((event['t'] - start - beyond / fps) * 1000)} ms after f{beyond}")
        if line and event["kind"] == "keyboard" and event.get("show"):
            # what of the app ends up under it: named things (or texts) with most of their box below its top edge
            top, shot = event["to"][1], built["snapshots"][-1]
            under = [identifier for identifier, box in shot.items() if not box.get("gone") and box["a"] > 0.02 and box["h"] > 0 and box["y"] < clip.size[1]
                     and (informative(ledger.layers[identifier]["name"]) or box.get("txt"))
                     and not any(part in ledger.layers[other]["name"] for other in ledger.ancestors(identifier) for part in KEYBOARD_CHROME)
                     and ledger.layers[identifier]["name"] != "inputView" and box["y"] < top + 0.5 * box["h"]
                     and min(box["y"] + box["h"], clip.size[1]) - max(box["y"], top) >= 0.5 * box["h"]]
            under = [identifier for identifier in under if not any(other in under for other in ledger.ancestors(identifier) - {identifier})]
            if under:
                line += "; it covers " + name_span([ledger.label(identifier) for identifier in sorted(under, key=lambda i: (shot[i]["y"], shot[i]["x"]))])
        if line:
            lines.append(line)
    if ledger.gesture and ledger.gesture["up"] is not None and first - 0.4 <= ledger.gesture["up"] <= last + 0.4:
        lifted = round((ledger.gesture["up"] - start) * fps)
        lines.append(f"Finger lifted @{lifted}" if lifted >= 0 else f"Finger lifted {round((start - ledger.gesture['up']) * 1000)} ms before f0")
    stalled = [(round((stall["from"] - start) * fps), round((stall["to"] - start) * fps), round(stall["ms"])) for stall in stalls]
    final_frame = int(clip.frames[-1])

    def edge(frame):
        return "before f0" if frame < 0 else f"after f{final_frame}" if frame > final_frame else f"f{frame}"
    meaning = "no refresh was served between those frames; what the app drives itself could not change then, and anything the system animates on its own went unobserved"
    # (an iOS recorder samples the system's animations from a second thread while the main one is blocked)
    off_frames = sorted({round((tick["t"] - start) * fps) for tick in ledger.ticks if tick.get("off")})
    watched = lambda begin, end: sum(1 for frame in off_frames if begin < frame < end)
    seen_meaning = ("no refresh was served to the app between those frames; what the app drives itself could not change then, but what the system "
                    "animates on its own was sampled from a second thread ({} samples inside the gap, of place, size and opacity: rows of those run through it)")
    if opening and unsampled_ms >= 1.6 * 1000 / fps:
        until = max(0, round((first - start) * fps))
        span = "between the action and" if since is not None and since < first - 0.05 else "up to"
        parts = f" in {len(opening)} gaps" if len(opening) > 1 else ""
        lines.append(f"Main thread did not run for {round(unsampled_ms)} ms{parts} {span} f{until} (the first sampled change): "
                     f"the start of this change was not observed")
        # (its real ends: the gap can end a frame or two before the first change)
        stalled_opening = (round((min(stall["from"] for stall in opening) - start) * fps),
                           min(until, round((max(stall["to"] for stall in opening) - start) * fps)), round(unsampled_ms))
    else:
        stalled_opening = None
    if len(stalled) == 1:
        begin, end, ms = stalled[0]
        inside = watched(begin, end)
        lines.append(f"Main thread did not run between {edge(begin)} and {edge(end)} ({ms} ms): {seen_meaning.format(inside) if inside else meaning}")
    elif stalled:
        each = ", ".join(f"{edge(begin)}-{edge(end)} ({ms} ms)" for begin, end, ms in stalled[:12]) + (f" (+{len(stalled) - 12} more)" if len(stalled) > 12 else "")
        inside = sum(watched(begin, end) for begin, end, _ in stalled)
        lines.append(f"Main thread did not run {len(stalled)} times: {each}; no refresh was served inside any of these gaps"
                     + (f" (what the system animates on its own was sampled from a second thread meanwhile: {inside} samples inside them, of place, size and opacity)" if inside else ""))
    # What was seen on either side of the longer gaps; the path between is not known.
    for begin, end, ms in sorted(sorted(stalled + ([stalled_opening] if stalled_opening else []), key=lambda gap: -gap[2])[:3]):
        if end - begin < 3:
            continue
        low, high = max(0, min(begin, len(clip.frames) - 1)), max(0, min(end, len(clip.frames) - 1))
        moved_across = []
        # (what a second thread kept sampling inside the gap has rows of its own through it)
        followed = {built["names"].get(int(key)) for tick in ledger.ticks if tick.get("off") and begin < round((tick["t"] - start) * fps) < end
                    for key in tick.get("ch", {})}
        for name, values in clip.tracks.items():
            if name in followed:
                continue
            if built["first_seen"].get(name, 0) > max(low, 0):
                continue  # it did not exist yet before the gap: nothing was sampled of it there
            for field, letter, scale, least in ((0, "x", 1, 2), (1, "y", 1, 2), (2, "w", 1, 2), (3, "h", 1, 2), (4, "a", 100, 5), (5, "s", 100, 2)):
                before_gap, after_gap = values[low, field] * scale, values[high, field] * scale
                following = values[min(high + 1, len(clip.frames) - 1), field] * scale
                catch_up = f", then {following:.4g} at f{high + 1}" if abs(following - after_gap) >= max(5 * least, abs(after_gap - before_gap)) else ""
                if abs(after_gap - before_gap) >= least or catch_up:
                    # (a sample read late sits inside the gap: where it was placed, and what it held)
                    late = next((frame for frame in range(low + 1, high) if frame in placed_late
                                 and abs(values[frame, field] * scale - before_gap) >= least and abs(values[frame, field] * scale - after_gap) >= least), None)
                    inside = f" (a sample read late, placed at f{late}, had {values[late, field] * scale:.4g})" if late is not None else ""
                    moved_across.append((max(abs(after_gap - before_gap), abs(following - after_gap) if catch_up else 0) / least,
                                         f"{name} {letter} {before_gap:.4g} -> {after_gap:.4g}{catch_up}{inside}"))
        if moved_across:
            moved_across.sort(key=lambda item: -item[0])
            more = f" (+{len(moved_across) - 3} more)" if len(moved_across) > 3 else ""
            lines.append(f"Across the gap between {edge(begin)} and {edge(end)}: " + "; ".join(text for _, text in moved_across[:3]) + more)
    if cut:
        lines.append(f"Still changing when this report was cut at {MAX_BURST_SECONDS:g} s")
    if built["unseen"]:
        lines.append(f"{len(built['unseen'])} layers changed off screen or while invisible, not listed")
    if built["chrome"]:
        lines.append(f"{len(built['chrome'])} unnamed layer(s) of the system or the framework also changed, not listed")
    lines.append(f"{built['static']} other layers unchanged")
    def running(decl):
        """Declared earlier (with a delay, or before the action was marked) but playing during this burst."""
        begins, ends = declared_span(ledger, decl)
        return bool(decl.get("dur")) and ends is not None and begins <= last + 0.05 and ends >= first - 0.05

    declared = [d for d in ledger.declared if d["layer"] not in ledger.loops and (
        first - 0.1 <= d["at"] <= last + 0.25 or (d.get("timeline") and d["layer"] in built["touched"])
        or (first - 0.4 <= d["at"] <= last + 0.4 and d["layer"] in built["touched"])
        or ((d["layer"] in built["touched"] or d["layer"] not in ledger.layers) and running(d)))]
    moved = any((np.abs(np.diff(values[:, :6], axis=0)) > 1e-6).any() for values in clip.tracks.values())
    nothing = "Declared animations: none (values were set per frame)" if moved else "Declared animations: none"
    def at(frame):
        return f"@{frame}" if frame >= 0 else f"(declared {round(-frame * 1000 / fps)} ms before f0)"

    if declared:
        lines.append("Declared animations:")
        # UIKit re-adds some animations on every frame of a transition: list each once.
        timed = {(d["layer"], d.get("key")) for d in declared if d.get("dur")}
        declared = [d for d in declared if d.get("dur") or (d["layer"], d.get("key")) not in timed]
        counts, order, targets, made, pieces = {}, [], {}, {}, {}
        holders, paired = {}, set()  # which layers each line stands for: two layers can carry one name

        def split_target(rest):
            """(target, the rest of the line): the target is a whole name, which may hold spaces."""
            target = pieces[rest][0] if pieces.get(rest) else rest.split(" ")[0]
            return target, rest[len(target) + 1:]

        for decl in declared:
            frame, rest, parts = describe_declared(ledger, decl, start, built["names"])
            pieces[rest] = parts
            target = split_target(rest)[0]
            if any(part in rest for part in SCROLL_CHROME + KEYBOARD_CHROME) or (
                    target not in built["names"].values() and not target.startswith("unnamed-")
                    and not any(informative(part) for part in target.split(">"))):
                continue
            if target.startswith("unnamed-") and not decl.get("dur"):
                continue
            if rest not in counts:
                order.append((frame, rest))
            target, what = split_target(rest)
            if (what, decl["layer"]) not in paired:
                paired.add((what, decl["layer"]))
                targets.setdefault(what, []).append(target)
            holders.setdefault(rest, set()).add(decl["layer"])
            counts[rest] = counts.get(rest, 0) + 1
            made.setdefault(rest, []).append(frame)
        shown = set()
        # A long list (a bar re-laying out all its parts): the ones that share a curve are told together.
        singles = [rest for _, rest in order if len(targets[split_target(rest)[1]]) < 5]
        families = {}
        if len(singles) > 10:
            for rest in singles:
                if pieces.get(rest):
                    families.setdefault(pieces[rest][2], []).append(rest)
            families = {curve: members for curve, members in families.items() if len(members) >= 4}
        told_together = {rest for members in families.values() for rest in members}
        for curve, members in families.items():
            frames = sorted({f for rest in members for f in made[rest]})
            when = at(frames[0]) if len(frames) == 1 else f"@{frames[0]}-{frames[-1]}" if frames[0] >= 0 else at(frames[0])
            owners = list(dict.fromkeys(pieces[rest][0] for rest in members))
            properties = list(dict.fromkeys(pieces[rest][1] for rest in members))
            # (counted by layer: every animation of every layer, and every layer, also where two share a name)
            layers_told = set().union(*(holders[rest] for rest in members))
            lines.append(f" {when} {sum(len(holders[rest]) for rest in members)} animations on {len(layers_told)} element(s) ({name_span(owners)}): "
                         f"{', '.join(properties[:6])}{' (+%d more)' % (len(properties) - 6) if len(properties) > 6 else ''}, each with its own values; {curve}")
        for frame, rest in order:
            if rest in told_together:
                continue
            target, what = split_target(rest)
            if len(targets[what]) >= 5:
                if what not in shown:
                    shown.add(what)
                    spread = sorted({f for other, frames in made.items() if split_target(other)[1] == what for f in frames})
                    when = at(spread[0]) if len(spread) == 1 else f"@{spread[0]}-{spread[-1]}"
                    lines.append(f" {when} {len(targets[what])} elements ({name_span(targets[what])}): {what}")
                continue
            # the same declaration made again later (the second leg of a fade) is a second event, not a count
            times = sorted(set(made[rest]))
            apart = [times[0]] + [b for a, b in zip(times, times[1:]) if b - a > 2]
            if len(apart) > 1 and len(apart) <= 4:
                lines.append(" " + ", ".join(at(t) for t in apart) + f" {rest}")
            else:
                several = len(holders[rest])
                lines.append(f" {at(frame)} {rest}" + (f" (on {several} elements of that name)" if several > 1 else f" (x{counts[rest]})" if counts[rest] > 1 else ""))
        if lines[-1] == "Declared animations:":
            lines[-1] = "Declared animations: only on layers of the system's own (keyboard, bars, transition helpers), not listed"
    else:
        lines.append(nothing)
    built["pulsing"] = [identifier for identifier, name in built["names"].items() if name in pulses]
    return lines, built


def taps_from(gestures, index):
    """How many quick taps in one place start at gestures[index] (a double tap is 2)."""
    count = 1
    while index + count < len(gestures):
        previous, following = gestures[index + count - 1], gestures[index + count]
        ended = previous["up"] if previous["up"] is not None else previous["t"]
        if (following["t"] - ended > 0.35 or not previous.get("at") or not following.get("at")
                or math.hypot(following["at"][0] - previous["at"][0], following["at"][1] - previous["at"][1]) > 30):
            break
        count += 1
    return count


def first_of_taps(gestures, index):
    """The first tap of a quick run of taps in one place that ends with gestures[index], marked with how many."""
    while index > 0:
        previous, current = gestures[index - 1], gestures[index]
        ended = previous["up"] if previous["up"] is not None else previous["t"]
        if (current["t"] - ended > 0.35 or not previous.get("at") or not current.get("at")
                or math.hypot(current["at"][0] - previous["at"][0], current["at"][1] - previous["at"][1]) > 30):
            break
        index -= 1
    return dict(gestures[index], taps=taps_from(gestures, index))


def render(run, action=None):
    ledger = Ledger(run)
    if not ledger.ticks:
        # (a header and nothing else, or a history that ended before any frame: nothing to make a tape of)
        raise SystemExit(f"{run / 'ledger.jsonl'}: the recorder wrote no frame of the app (attach the recorder, then repeat the step)")
    guessed, announced_action, unrested = False, None, False
    if action is None:
        action = ledger.truth.get("t0")
        pressed = [gesture for gesture in ledger.gestures if action is not None and gesture["t"] >= action - 0.001]
        if pressed:
            # the driver's mark came just before it acted; the page's own record of the press is the action,
            # as a phone's first finger down is
            ledger.gesture = dict(pressed[0], taps=taps_from(pressed, 0))
            action = pressed[0]["t"]
    if action is None:
        acted = [event["t"] for event in ledger.events if event["kind"] == "action"]
        candidates = find_bursts(ledger.ticks, ledger.ticks[0]["t"], ledger.stalls, ledger.loops)
        after = [index for index, gesture in enumerate(ledger.gestures) if acted and gesture["t"] > acted[-1]]
        pressed_key = next((key for key in ledger.keys if acted and key["t"] > acted[-1] and key.get("phase", "down") == "down"), None)
        if pressed_key is not None and (not after or pressed_key["t"] < ledger.gestures[after[0]]["t"]):
            # the app's own record of the key the driver sent (back, enter): exact, as a finger down is
            ledger.key = pressed_key
            action = pressed_key["t"]
            announced_action = [event for event in ledger.events if event["kind"] == "action"][-1]
        elif after:
            # the app's own record of the first touch after the driver's mark: its first finger down is the action
            # (a command that touches several times, a batch or a fill, is answered from its first gesture on)
            ledger.gesture = dict(ledger.gestures[after[0]], taps=taps_from(ledger.gestures, after[0]))
            action = ledger.gesture["t"]
        elif ledger.gestures and not acted:
            # the app's own record of the last touch: its first finger down is the action (of a double or triple
            # tap, the first tap's)
            ledger.gesture = first_of_taps(ledger.gestures, len(ledger.gestures) - 1)
            action = ledger.gesture["t"]
        elif acted:
            action = acted[-1]
            announced_action = [event for event in ledger.events if event["kind"] == "action"][-1]
        else:
            guessed = True
            # No action time given: launch and first layout come first, then the app rests; the
            # action is the first change after a rest of at least 0.8 s, and everything after it is reported.
            # (a slow launch can also pause between creating the window and mounting content, so the
            # longest rest is taken: test scenes wait longest just before they act)
            rested = [(burst[0] - previous[1], burst[0]) for previous, burst in zip(candidates, candidates[1:]) if burst[0] - previous[1] >= 0.8]
            action = max(rested)[1] if rested else (candidates[-1][0] if candidates else ledger.ticks[0]["t"])
            unrested = not rested
    if (run / "crops").exists():
        import shutil
        shutil.rmtree(run / "crops")
    # Something the app has been pulsing since before the action (a skeleton's shimmer, a breathing
    # dot) is not what the action did: found in the seconds before it, named once, and left out of the bursts.
    early_loops = []
    history = {}
    for tick in ledger.ticks:
        if action - 6 <= tick["t"] <= action + 6:
            for key, delta in tick.get("ch", {}).items():
                for field in ("a", "s"):
                    if delta.get(field) is not None:
                        history.setdefault((int(key), field), []).append((tick["t"], delta[field]))
    for (identifier, field), samples in history.items():
        if identifier in ledger.loops or identifier not in ledger.layers:
            continue
        before = [(t, value) for t, value in samples if t < action]
        if len(before) < 12 or before[-1][0] < action - 0.3:
            continue  # (it must have been running right up to the action)
        values = [value for _, value in before]
        turns = [index for index in range(1, len(values) - 1) if (values[index] - values[index - 1]) * (values[index + 1] - values[index]) < 0]
        swings = [abs(values[b] - values[a]) for a, b in zip(turns, turns[1:])]
        if len(turns) >= 3 and min(swings) >= 0.05 and min(swings) >= 0.8 * max(swings):
            period = round(2 * (before[turns[-1]][0] - before[turns[0]][0]) / (len(turns) - 1) * 1000)
            low, high = min(values[index] for index in turns), max(values[index] for index in turns)
            early_loops.append(f"{ledger.label(identifier)}: keeps changing back and forth since before the action, a loop rather than a transition: "
                               f"{field} between {round(low * 100, 1):g} and {round(high * 100, 1):g}, one cycle about {period} ms")
            ledger.loops.add(identifier)
    bursts = find_bursts(ledger.ticks, action, ledger.stalls, ledger.loops)
    declared_only = [d for d in ledger.declared if d["at"] >= action - 0.05 and d["layer"] not in ledger.loops]
    lines, extra, explained = [], {}, []
    resting = {}
    ledger.tree_at(action - 0.02)
    for tick in ledger.ticks:
        if tick["t"] >= action - 0.02 and tick.get("now", action) >= action - 1e-6 and not (tick.get("key") and tick["t"] < action):
            break
        for layer in tick.get("new", []):
            resting[layer["id"]] = dict(layer)
        for key, delta in tick.get("ch", {}).items():
            if int(key) in resting:
                resting[int(key)].update(delta)
        for gone in tick.get("gone", []):
            resting.pop(gone, None)
    width, height = ledger.header["screen"]

    def painted(identifier):
        if identifier in resting and stacking_key(resting[identifier]) is not None:
            return stacking_key(resting[identifier])
        path = []
        while identifier is not None:
            path.append(resting[identifier].get("o", 0) if identifier in resting else 0)
            identifier = ledger.layers.get(identifier, {}).get("parent")
        return tuple(reversed(path))

    def buried(identifier, box):
        """Text under something opaque that is painted later was not on show."""
        key = painted(identifier)
        # (what counts is the part of it on the screen)
        left, top = max(box["x"], 0), max(box["y"], 0)
        box = dict(box, x=left, y=top, w=max(0.0, min(box["x"] + box["w"], width) - left), h=max(0.0, min(box["y"] + box["h"], height) - top))
        return any(
            solid(o) and o.get("a", 0) >= 0.99 and other != identifier
            and identifier not in ledger.ancestors(other) and other not in ledger.ancestors(identifier)
            and covers(o, box) and painted(other) > key
            for other, o in resting.items())

    def on_screen_share(box):
        if box["w"] <= 0 or box["h"] <= 0:
            return 1.0
        return (max(0.0, min(box["x"] + box["w"], width) - max(box["x"], 0)) * max(0.0, min(box["y"] + box["h"], height) - max(box["y"], 0))
                / (box["w"] * box["h"]))

    def covered_share(identifier, box):
        """The largest share of a box that lies under one opaque thing painted later."""
        key, area = painted(identifier), box["w"] * box["h"]
        if area <= 0:
            return 0.0
        return max((overlap(o, box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]) / area
                    for other, o in resting.items()
                    if solid(o) and o.get("a", 0) >= 0.99 and other != identifier and identifier not in ledger.ancestors(other)
                    and other not in ledger.ancestors(identifier) and painted(other) > key), default=0.0)

    shown = [(identifier, box) for identifier, box in sorted(resting.items()) if box.get("txt") and box.get("a", 0) > 0.02 and on_screen_share(box) >= 0.1 and (box.get("v") is None or box["v"] > 0.05)
             and not any(part in box.get("name", "") for part in KEYBOARD_CHROME)
             and not buried(identifier, box)]
    texts, said = [], []
    band = ledger.safe[0] if ledger.safe else 0
    for identifier, box in sorted(shown, key=lambda pair: (round((pair[1]["y"] + pair[1]["h"] / 2) / 10), pair[1]["x"])):
        owner = box.get("name", "")
        entry = (f"{owner} " if informative(owner) else "") + quote(box["txt"][:30])
        if band > 0 and box["y"] + box["h"] <= band + 2:
            entry += " (within the status-bar area)"
        elif on_screen_share(box) < 0.5:
            entry += " (cut off by the screen edge)"
        elif covered_share(identifier, box) >= 0.3:
            entry += " (partly covered)"
        # a label and the view that wraps it both carry the words: said once; two different places with the same words: both
        if not any(text == box["txt"] and (other in ledger.ancestors(identifier) or identifier in ledger.ancestors(other)) for other, text in said):
            said.append((identifier, box["txt"]))
            texts.append(entry)
    if texts:
        lines.append("Before: the screen showed text " + " | ".join(texts[:10]) + (f" (+{len(texts) - 10} more)" if len(texts) > 10 else ""))
    stated = [f"{ledger.label(identifier)} {box['st']}" for identifier, box in sorted(resting.items())
              if box.get("st") and box.get("a", 0) > 0.02 and 0 <= box["x"] < width and 0 <= box["y"] < height and box["st"] != "unchecked"]
    if stated:
        lines.append("Before, by their own account: " + " | ".join(stated[:8]) + (f" (+{len(stated) - 8} more)" if len(stated) > 8 else ""))
    if ledger.gesture and ledger.gesture.get("at"):
        gesture = ledger.gesture
        x, y = gesture["at"]
        if gesture["up"] is None:
            tail = "not lifted by the end of this recording"
        else:
            held = round((gesture["up"] - gesture["t"]) * 1000)
            to = gesture["to"] or gesture["at"]
            far = math.hypot(to[0] - x, to[1] - y) >= 10
            tail = (f"moved to {to[0]:g},{to[1]:g} and " if far else "") + ("taken away by the system" if gesture["cancelled"] else "lifted") + f" {held} ms later"
        taps = gesture.get("taps", 1)
        if taps > 1:
            lines.append(f"Action: {'double' if taps == 2 else str(taps) + ' quick'} tap at {x:g},{y:g} (the first touch is the action), {tail}")
        else:
            lines.append(f"Action: touch at {x:g},{y:g}, {tail}")
    elif ledger.key is not None:
        name = str(ledger.key.get("key") or "")
        what = announced_action.get("what")
        lines.append(f"Action: {'a key that types a character' if name == 'text' else 'the key ' + quote(name) if name else 'a key'}, as the app received it, "
                     f"{round((ledger.key['t'] - announced_action['t']) * 1000)} ms after the driver announced it"
                     + (f" ({quote(what)})" if what and what != "marker" else ""))
    elif announced_action is not None:
        # only whoever performed the action said so: the app saw no touch (a key, a system gesture, or nothing at all)
        what = announced_action.get("what")
        lines.append("Action announced by the driver" + (f": {quote(what)}" if what and what != "marker" else "")
                     + "; the app itself received no touch after that (a key or system gesture, or nothing was delivered)")
    outcome = run / "outcome.txt"
    if outcome.exists() and outcome.read_text().strip():
        lines.append("The driver reported: " + outcome.read_text().strip().splitlines()[0][:200])
    # Without a marker the action's own time is unknown: every time below counts from the first change seen.
    origin = "the first change" if guessed else "the action"
    if guessed:
        lines.append("No action marker, and no rest of 0.8 s or more before the change: times count from a change seen while the app may still have been starting up or settling."
                     if unrested else
                     "No action marker: times count from the first change seen after a rest, so a delay between the action and that change is not in this tape.")
    if not bursts and not declared_only:
        lines.append("No layer of the app changed after the action.")
    elif not bursts:
        # Nothing the recorder samples changed, yet the app started animations: report those.
        lines.append("No sampled property changed, but the app declared:")
        lines += [" " + describe_declared(ledger, d, action)[1] for d in declared_only]
    rendered, looked_at, pulse_lines = [], 0, list(early_loops)
    pending = list(bursts)
    while pending:
        first, last = pending.pop(0)
        looked_at += 1
        # frames of a burst are counted at the fastest refresh rate the display used during it
        # (in force between its first and its last change: a rate the display had only while the
        # screen rested before or after says nothing about how these samples are spaced)
        ledger.fps = max(rate for _, _, rate in ledger.rate_spans(first, last))
        # (cut: the 4 s limit ended it while the change went straight on into what is the next burst)
        cut = last - first >= MAX_BURST_SECONDS or any(0 < other[0] - last <= QUIET_SECONDS for other in bursts)
        carries_on = bool(rendered) and rendered[-1][4] and first - rendered[-1][1] <= QUIET_SECONDS
        burst, built = render_burst(ledger, first, last, cut=cut,
                                    since=action if not rendered and not guessed else None, carries_on=carries_on)
        # a "burst" in which every change was a shimmer too small to see is not one
        if (not built["elements"] and not built["inside_surface"] and not built["unseen"] and not built["chrome"]
                and not any(first - 0.4 <= event["t"] <= last + 0.4 and event["kind"] not in ("action", "active") for event in ledger.events)):
            continue
        # nor is one of which nothing is told: only system chrome changed (a scroll indicator fading out)
        import re
        if not [line for line in burst if not (re.fullmatch(r"\d+x\d+ f0-\d+ @[\d.]+", line) or re.fullmatch(r"\d+ other layers unchanged", line)
                                                or line.startswith(("Declared animations: none", "Declared animations: only on layers of the system")))]:
            continue
        fresh = [identifier for identifier in built["pulsing"] if identifier not in ledger.loops]
        if fresh:
            # a pulse the app drives per frame: said once, then left out of this and every later burst
            pulse_lines += [line for line in burst if "a loop rather than a transition" in line]
            ledger.loops |= set(fresh)
            pending = [span for span in find_bursts(ledger.ticks, action, ledger.stalls, ledger.loops) if span[1] >= first - 1e-6]
            bursts = [(a, b) for a, b in bursts if b < first - 1e-6] + pending
            looked_at -= 1
            continue
        rendered.append((first, last, burst, built, cut, carries_on))
        if len(rendered) == MAX_BURSTS:
            break
    ledger.tree_at(float("inf"))  # what follows speaks of the settled screen
    if bursts and not rendered and not declared_only and not pulse_lines:
        lines.append("No layer of the app changed after the action.")
    lines += [line + " (runs on and on: not listed burst by burst)" for line in dict.fromkeys(pulse_lines)]
    if rendered and not guessed:
        # where the action lies on the frame axis below, said every time (frames alone do not tell it)
        origin_ms = round((rendered[0][3]["start"] - action) * 1000)
        axis = f"f0 below is {origin_ms} ms after the action" if origin_ms >= 0 else f"f0 below is {-origin_ms} ms before the action"
        if rendered[0][0] - action >= 0.1:
            blind = any(stall["to"] > action + 0.001 and stall["from"] < rendered[0][0] - 0.001 for stall in ledger.stalls)
            lines.append(f"The first change in the app's own layers came {round((rendered[0][0] - action) * 1000)} ms after the action"
                         + (" (as first sampled: the main thread did not run for part of that time, so the change may have begun earlier)" if blind else "")
                         + f"; {axis}")
        else:
            lines.append(f"The frames: {axis}")
    for index, (first, last, burst, built, _, carries_on) in enumerate(rendered):
        explained += explained_boxes(ledger, built)
        if index == 0:
            extra = {"clip": built["clip"], "start": built["start"], "truth": ledger.truth}
        elif carries_on:
            burst[0] = (f"Later, {round((first - rendered[0][0]) * 1000)} ms after the first change, the same change going on "
                        f"(frames restart at f0, the next sample after the last frame above):")
        else:
            burst[0] = f"Later, {round((first - rendered[0][0]) * 1000)} ms after the first change (frames restart at f0):"
        lines += burst
    if rendered:
        lines += write_crops(run, rendered[-1][3].get("crops", {}), ledger.header.get("scale", 1))
    if len(bursts) > looked_at:
        lines.append(f"{len(bursts) - looked_at} further bursts of change not shown")
    found_bursts = len(bursts)
    bursts = [(first, last) for first, last, *_ in rendered]
    qa_loops = []
    for identifier in sorted(ledger.loops):
        owned = [d for d in ledger.declared if d["layer"] == identifier and (d.get("repeat", 0) < 0 or d.get("repeat", 0) > 20)]
        kinds = {}
        for decl in owned:
            kinds.setdefault(decl.get("key"), []).append(decl)
        for owned in kinds.values() if owned and not any(part in ledger.label(identifier) for part in KEYBOARD_CHROME) else ():
            # when it really ran: from its declaration until the layer (or something holding it) went away
            begun = min(d["at"] for d in owned)
            within = 0.5 / ledger.header["fps"]  # "with" the action: in the same refresh
            ended = min((ledger.gone_at[other] for other in ledger.ancestors(identifier) if other in ledger.gone_at and ledger.gone_at[other] > begun), default=None)
            replaced = min((d["at"] for d in ledger.declared if d["layer"] == identifier and d["at"] > begun + 0.05
                            and d.get("key") == owned[0].get("key") and not (d.get("repeat", 0) < 0 or d.get("repeat", 0) > 20)), default=None)
            taken_over = replaced is not None and (ended is None or replaced < ended)
            if taken_over:
                ended = replaced
            if ended is not None and ended < action - 0.05:
                continue  # over before the action
            whole = begun <= ledger.ticks[0]["t"] + 0.5
            since = (f"Starts {round((begun - action) * 1000)} ms after {origin}" if begun > action + within
                     else f"Starts with {origin}" if begun >= action - within
                     else f"Running since before {origin}" if whole else f"Running since {round((action - begun) * 1000)} ms before {origin}")
            how = "another animation of the same property takes over" if taken_over else "it is removed"
            until = "" if ended is None else (f", until {how} with {origin}" if abs(ended - action) <= within
                                              else f", until {how} {round((ended - action) * 1000)} ms after {origin}")
            if ended is None and not since.startswith("Running"):
                until = " and keeps running"
            head = "Runs for the whole capture" if whole and ended is None and since.startswith("Running") else since + until
            lines.append(f"{head}: {describe_declared(ledger, owned[0], action)[1]}")
            qa_loops.append({"id": identifier, "begun": begun, "ended": ended, "taken_over": taken_over, "within": within, "key": str(owned[0].get("key") or "")})
            lines[:] = [line.replace("Declared animations: none (values were set per frame)", "Declared animations: none besides the endless one(s) named below (other values were set per frame)")
                        .replace("Declared animations: none", "Declared animations: none besides the endless one(s) named below", 1)
                        if line.startswith("Declared animations: none") and "besides" not in line else line for line in lines]
    final_state = final_layers(ledger)
    spans = [(first - 0.4, last + 0.4) for first, last in bursts[:MAX_BURSTS]]
    for event in ledger.events:
        if any(low <= event["t"] <= high for low, high in spans):
            continue
        if event["t"] < action - 0.05:
            if event["kind"] == "keyboard" and event["t"] >= action - 5:
                line = describe_event(ledger, event, f"{round((action - event['t']) * 1000)} ms before {origin}")
                if line:
                    lines.append(line)
            continue
        line = describe_event(ledger, event, f"{round((event['t'] - action) * 1000)} ms after {origin}")
        if line:
            lines.append(line)
    for event in ledger.events:
        if event["kind"] == "keyboard":
            explained.append(tuple(event["to"]))  # wherever the keyboard was announced, its pixels are accounted for
    surfaces = [(ledger.label(identifier), box, identifier) for identifier, box in final_state.items()
                if box.get("surf") and box["a"] > 0.02 and box["w"] > 1
                and not any(final_state.get(other, {}).get("txt") for other in ledger.ancestors(identifier))]
    told = "\n".join(lines)
    for label, box, host in surfaces[:4]:
        described = any(host in ledger.ancestors(other) and other != host and (inner.get("txt") or informative(ledger.layers[other]["name"]))
                        for other, inner in final_state.items())
        if described:
            # e.g. a Compose host: one canvas to the system, but its semantic tree is what this tape is made of
            lines.append(f"{label} ({box['w']:g}x{box['h']:g} at {box['x']:g},{box['y']:g}) paints its own pixels ({box['surf']}): texts and named elements inside it are listed from its own account; "
                         f"a picture only where the runtime gives it away and custom drawing never, so a text with something drawn over it may still be listed")
        elif f"{label} is a {box['surf']} surface" not in told:
            # (a surface larger than what holds it shows only the part that holder lets through)
            showing = f", of which {round(box['v'] * 100)}% shows: the rest is clipped away" if box.get("v") is not None and box["v"] < 0.9 and on_screen_share(box) - box["v"] > 0.05 else ""
            lines.append(f"{label} is a {box['surf']} surface ({box['w']:g}x{box['h']:g} at {box['x']:g},{box['y']:g}{showing}): what it draws is not in this tape")
    # Texts read from the accessibility tree of SwiftUI-made views (the recorder numbers such nodes from
    # 1000 within their host): how many of the texts on the settled screen they are.
    swift = lambda name: "_UIHostingView" in name or "SwiftUI" in name
    worded = [identifier for identifier, box in final_state.items() if box.get("txt") and box.get("a", 0) > 0.02]
    # (their host may carry a developer's identifier instead of a SwiftUI class name)
    labels = [identifier for identifier in worded if (final_state[identifier].get("o") or 0) >= 1000
              and str(ledger.header.get("platform", "")).startswith("ios")]
    if labels:
        share = "the texts" if len(labels) == len(worded) else f"{len(labels)} of the {len(worded)} texts"
        lines.append(f"SwiftUI draws part of this screen: {share} now on it come from the accessibility tree of SwiftUI-made views, which gives each "
                     "control's label (what a screen reader would say), not the glyphs drawn. There an icon is listed by its label, a label can "
                     "differ from the words on the button, and drawn text that has no label is missing.")
    lines += witness(run, ledger, explained, final_state, action)
    lines += pixel_text(run, ledger, final_state)
    lines += pixel_motion(run)
    if SCREEN_NOW:
        lines += screen_now(run, ledger, final_state, action)
    if os.environ.get("TAPE_QA") == "1":
        try:
            extra["qa"] = qa_summary(run, ledger, action, guessed, rendered, qa_loops, final_state, declared_only, found_bursts)
        except Exception as error:  # (the summary must never cost the tape: a failure only loses its lines)
            extra["qa"] = None
            print(f"tape.py: no QA summary ({type(error).__name__}: {error})", file=sys.stderr)
    return "\n".join(lines) + "\n", extra


# The QA summary (TAPE_QA=1): what a screenshot of the settled screen would miss, in at most six short lines, most
# important first. It is made from the converter's own findings (the bursts, what each one told as appearing,
# removed, flashing or changing text, the endless animations, the main thread's gaps), never from the tape's text.
QA_LINES, QA_WIDTH = 6, 160
QA_LATE = 0.5        # s after the action: content that comes later than this arrived late
QA_FREEZE = 0.25     # s without a frame on the main thread while something was still to be drawn, less the recorder's own walk in
                     # it: a freeze (shorter gaps are common in a debug build); the summary tells one from QA_FREEZE_TOLD
QA_JUMP = 8.0        # pt: a move this large, in one frame, of something that had been still and visible
QA_LOOP_SIZE = 3.0   # pt: an endless animation counts only while its box is at least this wide and high (an equalizer's bars are 3 pt)
QA_FLICKER = 16      # of 255: a colour that flashes counts only if some channel (red, green, blue, alpha) changes this much
QA_NEAR = 24.0       # pt: a text or picture handed over or taken over shows within this distance (x and y of its box) of where it was
QA_HANDOVER = 3      # frames: a text or picture that a new element shows within this many frames of the old one's going was handed over
QA_DRAG = 20.0       # pt: a touch that moved this far between down and up is a drag (a scroll or a fling)
QA_FLING = 2.0       # s after the finger lifted: content still moving out of view then moves with the fling
# what may still change after the capture ended without the final picture being "mid-change" (per box key; a key not
# listed must not change at all): a spring's last sub-point wobble
QA_SETTLED = {"x": 1.0, "y": 1.0, "w": 1.0, "h": 1.0, "ox": 1.0, "oy": 1.0, "a": 0.02, "v": 0.02, "s": 0.01}
QA_ERROR_BEFORE = 5.0  # s: a recorder_error from this long before the action on makes the recording partial
QA_LATE_UNTOUCHED = 1.5  # s after the driver's marker: an action the app received no touch or key for is answered late only after this
QA_PRESS_UNSEEN = 1.5  # s after the driver's marker: a colour flash then, in a press the app received no touch for, is press feedback
QA_VIDEO = 0.25  # s: a video's black placeholder shown this long or longer before its first frame is told (shorter is how a video starts)
QA_AWAY = 1.5  # s: the app not in front for this long or longer is told (a shorter spell is its own dialog or sheet taking the focus)
QA_TOAST = 0.6  # of the screen: a window of its own smaller than this, with words, that came up during the step is told as a toast
# What is late, or a gap of the main thread, is found as above; the summary tells it only when it matters to the step
# (field use, 11k actions: "content arrived late" on 23% of them and gaps on 11%, mostly a debug build loading and
# building screens; FIELD.md, "Witness"). The tape body keeps all of it.
QA_EMPTY = 1.0         # s after the action (as QA_LATE counts): late content is told when by then half or more of what the step brought
QA_EMPTY_SHARE = 0.5   # (texts and pictures, of those it shows at the end) had not come yet: the screen the action opened was still
                       # (mostly) empty; or when what came late is an error ("Payment failed"), whatever came before it
QA_FREEZE_TOLD = 0.7   # s: a spell without frames is told from this long (its longest gap less the recorder's walk, or the whole
                       # spell of back-to-back gaps): Android's "frozen frame"; shorter is what a debug build does as it builds a screen
QA_ERROR_TEXT = __import__("re").compile(r"\b(error|fail(ed|ure|s)?|wrong|invalid|unable|try again|sorry|denied|expired|no internet|"
                                         r"no connection|offline|could ?n[o']t|can ?n[o']t)\b", __import__("re").IGNORECASE)


def qa_short(text, most=30):
    text = " ".join(str(text).split())
    return text if len(text) <= most else text[:most - 1] + "…"


def qa_quote(text, most=30):
    return '"' + qa_short(text, most) + '"'


def qa_name(name):
    """A short name a developer would recognise, or None: ids, framework classes, bare tags and words are no names."""
    import re
    name = re.sub(r"#\d+", "", str(name or "")).replace(" (its container)", "").split(" holding ")[0]
    last = name.split(">")[-1].strip()
    if (not last or not informative(last) or last in HTML_TAGS or last.startswith('"') or ":" in last or len(last) > 32
            or last in ("SemanticsNode", "View", "CALayer", "Text", "Image", "content")
            or re.fullmatch(r"([A-Za-z_]\w*\.)+[A-Z]\w*", last) or re.search(r"[0-9a-f]{8}", last)):
        return None
    return last


def qa_black(path):
    """Whether a screenshot is (nearly) black all over: the screen was off, or nothing was drawn."""
    try:
        from PIL import Image
        picture = np.asarray(Image.open(path).convert("L").resize((60, 130)), dtype=float)
    except Exception:
        return False
    return float(picture.mean()) < 6 and float(picture.std()) < 4


def qa_icons(ledger):
    """The texts of the ledger that are icon-font glyphs, each with the place (x, y) of the first box that showed it: one
    or two code points of a private-use area; or letters of a script that no longer text of the ledger uses, drawn in a
    square box (width within 25% of height) about the font's size (an icon font that maps its icons onto CJK code
    points, as some apps' icon fonts do: the recogniser never reads a CJK letter there)."""
    import unicodedata
    script = lambda ch: (unicodedata.name(ch, "?").split(" ")[0] if ch.isalpha() else None)
    found, worded, states = {}, set(), {}

    def consider(box):
        text = str(box.get("txt") or "").strip()
        if not text:
            return
        if len(text) > 2:
            worded.update(filter(None, map(script, text)))
            return
        if text in found:
            return
        if all(unicodedata.category(ch) == "Co" for ch in text):
            found[text] = (None, box.get("x", 0), box.get("y", 0))
            return
        scripts = set(map(script, text))
        try:
            size = float(str(box.get("font") or "").split()[0])
        except (ValueError, IndexError):
            return
        w, h = box.get("w") or 0, box.get("h") or 0
        if (len(scripts) == 1 and None not in scripts and "LATIN" not in scripts and w > 0 and h > 0
                and abs(w - h) <= 0.25 * max(w, h) and 0.6 * size <= h <= 1.5 * size):
            found[text] = (scripts.pop(), box.get("x", 0), box.get("y", 0))

    for tick in ledger.ticks:
        for box in tick.get("new", []):
            states[box["id"]] = dict(box)
            consider(states[box["id"]])
        for key, change in (tick.get("ch") or {}).items():
            state = states.get(int(key))
            if state is not None:
                state.update(change)
                if "txt" in change or (len(str(state.get("txt") or "").strip()) <= 2 and ("w" in change or "h" in change)):
                    consider(state)  # (an icon that grows in is seen at its full size later)
    return {text: (x, y) for text, (kind, x, y) in found.items() if kind not in worded}


def qa_summary(run, ledger, action, guessed, rendered, loops, final_state, declared_only, found_bursts):
    """Up to QA_LINES lines of plain English (see QA_* above and FIELD.md, "Witness"), most important first: what the
    recorder said of its own failures, then what the recording shows (qa_findings)."""
    lines = qa_findings(run, ledger, action, guessed, rendered, loops, final_state, declared_only, found_bursts)
    foreign = getattr(ledger, "qa_foreign", None) or []
    # (where the app is not in front at the end, the window in front, a permission prompt say, is that text: the
    # witness's first line says so already)
    focus = [event for event in ledger.events if event["kind"] in ("inactive", "active")]
    if foreign and not (focus and focus[-1]["kind"] == "inactive"):
        # (text the recogniser read surely on the settled screen, new since the "before" picture, in no element: a
        # system toast is drawn in a window of its own, which the recorder cannot see; nor was the action without effect)
        said = " | ".join(qa_quote(text, 70) for text, _, _ in foreign[:2]) + (f" (+{len(foreign) - 2} more)" if len(foreign) > 2 else "")
        lines = [qa_short(f"text on the screen that is in none of the app's layers (a toast or a system window?): {said}", QA_WIDTH)] + [
            line for line in lines if line != "nothing a screenshot would miss" and not line.startswith("the action had no visible effect")][:QA_LINES - 1]
    failed =[event for event in ledger.events if event["kind"] == "recorder_error" and event.get("t", action) >= action - QA_ERROR_BEFORE]
    if not failed:
        return lines
    # (the recorder caught something it could not do and wrote it down: from there on, what it records may lack parts,
    # or nothing at all once it stopped; so nothing it did not see can be said to be absent)
    moment = round((failed[0].get("t", action) - action) * 1000)
    since = "the first change" if guessed else "the action"
    when = f"{moment} ms after {since}" if moment >= 0 else f"{-moment} ms before {since}"
    where = ": ".join(str(failed[0][key]) for key in ("where", "error") if failed[0].get(key))
    more = f"; +{len(failed) - 1} more" if len(failed) > 1 else ""
    stopped = next((event for event in failed if event.get("stopped")), None)
    if stopped is not None:
        # (it gave up after too many failures: nothing after this was recorded, so a quiet ledger says nothing)
        moment = round((stopped.get("t", action) - action) * 1000)
        when = f"{moment} ms after {since}" if moment >= 0 else f"{-moment} ms before {since}"
        said = f"the recording is partial: the recorder stopped {when} after failing ({where}{more}); nothing later was recorded"
    else:
        said = f"the recording {'is' if moment >= 0 else 'may be'} partial: the recorder failed {when}" + (f" ({where}{more})" if where else "")
    return [qa_short(said, QA_WIDTH)] + [line for line in lines if line != "nothing a screenshot would miss"][:QA_LINES - 1]


def wide_turns(values, least):
    """How many times the values turn back after going at least `least` one way (a zigzag at that size): a swing that
    goes on turns again and again; a pull one way and back once under the finger, in steps with small steps back (that
    the loop finder counts as reversals), then let go to where it rests, turns at most twice."""
    if least <= 0 or len(values) < 2:
        return 0
    turns, way, high, low, far = 0, 0, values[0], values[0], values[0]
    for value in values[1:]:
        if way == 0:
            high, low = max(high, value), min(low, value)
            if value - low >= least:
                way, far = 1, value
            elif high - value >= least:
                way, far = -1, value
        elif (value - far) * way > 0:
            far = value
        elif abs(far - value) >= least:
            turns, way, far = turns + 1, -way, value
    return turns


def qa_findings(run, ledger, action, guessed, rendered, loops, final_state, declared_only, found_bursts):
    """What the recording shows (see qa_summary)."""
    width, height = ledger.header["screen"]
    since = "the first change" if guessed else "the action"
    # (a driver that only waited, with no touch of the app: nothing is answered, so nothing can be late or without effect)
    announced = [event for event in ledger.events if event["kind"] == "action"]
    waited = (not guessed and not (ledger.gesture or {}).get("at") and bool(announced)
              and str(announced[-1].get("what") or "").strip().lower() == "wait")
    import re
    # (an action the app received no touch and no key for is timed from the driver's marker, which comes before the
    # driver delivers it: up to about a second on a slow phone, so it is no measure of how late the app answered)
    untouched = (not guessed and not waited and ledger.gesture is None and ledger.key is None and bool(announced)
                 and not isinstance(ledger.truth.get("t0"), (int, float)) and abs(announced[-1]["t"] - action) < 1e-6)
    pressing = untouched and bool(re.search(r"\b(press|tap|click|longpress|dblclick)", str(announced[-1].get("what") or ""), re.IGNORECASE))
    # how long the recorder followed the app after the action: its last record of any kind
    observed = max([tick["t"] for tick in ledger.ticks] + [record["t"] for record in ledger.perf if isinstance(record.get("t"), (int, float))]
                   + [stall["to"] for stall in ledger.stalls] + [event["t"] for event in ledger.events if isinstance(event.get("t"), (int, float))])
    # spells in which the app was not in front (another app or a system screen over it): (from, to or None)
    unfocused = []
    for event in ledger.events:
        if event["kind"] == "inactive":
            back = next((other["t"] for other in ledger.events if other["kind"] == "active" and other["t"] > event["t"]), None)
            unfocused.append((event["t"], back, event))

    def in_front(begin, end):
        """Whether the app was in front all the way from begin to end (a spell without focus shorter than QA_FREEZE is
        the app's own dialog or sheet taking it)."""
        return not any(start < end + 0.02 and (back is None or back > begin - 0.02) and (back is None or back - start >= QA_FREEZE)
                       for start, back, _ in unfocused)

    def away_during(begin, end):
        """Whether the app was not in front for (nearly) all of a gap in the frames: it left at most QA_FREEZE after the
        gap began and came back at most QA_FREEZE before it ended (a window that is not shown draws no frames)."""
        return any(start <= begin + QA_FREEZE and (back is None or back >= end - QA_FREEZE) and (back is None or back > begin)
                   for start, back, _ in unfocused)

    def ms(moment):
        value = round((moment - action) * 1000)
        return 0 if -50 < value < 0 else value  # (a refresh stamp can lie a frame before the change it shows)

    def gap_before(moment, fps):
        """Whether the moment was first sampled after a gap in the frames: what changed then may have changed earlier."""
        return any(stall["from"] < moment - 0.5 / fps and stall["to"] > moment - 1.5 / fps and stall["to"] - stall["from"] > 1.6 / fps
                   for stall in ledger.stalls)

    def at(moment, fps):
        return f"{ms(moment)} ms" + (" (about)" if gap_before(moment, fps) else "")

    def lasting(begin, end, fps):
        about = gap_before(begin, fps) or gap_before(end, fps)
        return f"{max(1, round((end - begin) * 1000))} ms" + (" (about)" if about else "")

    def on_screen(box):
        return (box is not None and not box.get("gone") and (box.get("a") or 0) > 0.02 and (box.get("v") is None or box["v"] > 0.01)
                and box["w"] > 0 and box["h"] > 0 and min(box["x"] + box["w"], width) - max(box["x"], 0) >= 1
                and min(box["y"] + box["h"], height) - max(box["y"], 0) >= 1)

    def area(box):
        return max(0.0, min(box["x"] + box["w"], width) - max(box["x"], 0)) * max(0.0, min(box["y"] + box["h"], height) - max(box["y"], 0))

    # -- a recording that cannot say anything ------------------------------------------------------------------------
    if not ledger.ticks:
        return ["recording unusable: the recorder wrote no frame of the app (attach the recorder, then repeat the step)"]
    pixels = getattr(ledger, "qa_pixels", None) or {"share": 0.0, "regions": []}
    lost = [event for event in ledger.events if event["kind"] == "inactive" and event["t"] >= action - 0.05 and not event.get("why") and not event.get("txt")
            and not any(other["kind"] == "active" and other["t"] > event["t"] for other in ledger.events)]
    # (a final screenshot that is black all over says something only when the app drew nothing new and the "before"
    # one was not black: where every screenshot is black, the screen cannot be captured, a secure window say)
    if (not rendered and (run / "final.png").exists() and qa_black(run / "final.png")
            and (run / "before.png").exists() and not qa_black(run / "before.png")):
        return ["the app drew nothing new, but the screen went black: it turned off, or something black covers the app"]
    if pixels["share"] > 0.3 and not rendered:
        # (the app has the focus again at the end: what changed the pixels was something in front of it going away, a
        # permission prompt closed by a back, say)
        focus = [event for event in ledger.events if event["kind"] in ("inactive", "active") and event["t"] >= action - 0.05]
        # (the system keyboard came up or went away, a back that closes it say: that is what changed the pixels, and
        # the app keeps the focus all along)
        keys = [event for event in ledger.events if event["kind"] == "keyboard" and event["t"] >= action - 0.05]
        if keys and not (focus and focus[-1]["kind"] == "inactive"):
            went = "came up" if keys[-1].get("show") else "went away"
            return [f"the app drew nothing new; the system keyboard {went} {ms(keys[-1]['t'])} ms after {since} "
                    f"({round(pixels['share'] * 100)}% of the screen changed)"]
        if focus and focus[-1]["kind"] == "active":
            return [f"the app drew nothing new, but {round(pixels['share'] * 100)}% of the screen changed: what was in front of it "
                    f"(a system prompt or another app) went away, and the app has the focus again"]
        return [f"the app drew nothing new, but {round(pixels['share'] * 100)}% of the screen changed: a system prompt or another app is in front of it"]
    if lost and not rendered:
        return [f"the app lost focus {ms(lost[0]['t'])} ms after {since} and did not get it back: a system prompt or another app is in front of it"]

    def no_effect_reason(room):
        """Why an action may have had no effect, when the run holds it: the app was not in front at the action; the
        touch landed on an element that is disabled; or the driver's own report says something besides what it did
        (the lines of action.txt after the command: "Already at bottom", a warning)."""
        focus = [event for event in ledger.events if event["kind"] in ("inactive", "active") and event["t"] < action - 0.05]
        if focus and focus[-1]["kind"] == "inactive":
            return "the app was not in front at the action (another window had the focus)"
        at = (ledger.gesture or {}).get("at")
        if at:
            under = [(box["w"] * box["h"], identifier) for identifier, box in final_state.items()
                     if "disabled" in str(box.get("st") or "") and on_screen(box)
                     and box["x"] <= at[0] <= box["x"] + box["w"] and box["y"] <= at[1] <= box["y"] + box["h"]]
            if under:
                identifier = min(under)[1]
                words = next((box["txt"] for other, box in sorted(final_state.items()) if box.get("txt") and identifier in ledger.ancestors(other)), None)
                who = qa_name(ledger.label(identifier)) or (qa_quote(words, 24) if words else "an element")
                return f"the touch landed on {who}, which is disabled"
        said = (run / "action.txt").read_text(errors="replace").splitlines()[1:] if (run / "action.txt").exists() else []
        plain = re.compile(r"(Tapped|Filled|Panned|Typed|Scrolled|Long pressed|Keyboard|Home|Back|Pressed|Swiped|Dragged|Flung|Opened|Launched)\b")
        report = [line.strip() for line in said if line.strip() and not plain.match(line.strip())]
        return f"the driver said: {qa_quote(report[0], max(24, room - len('the driver said: ') - 2))}" if report else None

    # -- 1. no visible effect ----------------------------------------------------------------------------------------
    events = [event for event in ledger.events if event["t"] >= action - 0.05 and event["kind"] not in ("action", "active")]
    started = [loop for loop in loops if loop["begun"] >= action - loop["within"] or (loop["ended"] is not None and loop["ended"] >= action - 0.05)]
    if not rendered and not declared_only and not events and not started:
        regions = [region for region in pixels["regions"] if region[2] * region[3] >= 64]
        if regions:
            left, top, w, h, where = max(regions, key=lambda region: region[2] * region[3])
            return [qa_short(f"no layer of the app changed after {since}; the screenshots differ only at {left},{top} ({w}x{h}){where}, "
                             f"where the recorder cannot see", QA_WIDTH)]
        # (said with how long the recorder followed the app: a quiet step observes only a second or two)
        window = max(0, round((observed - action) * 1000))
        if waited:
            return [f"nothing in the app changed during the wait ({window} ms observed)"]
        said = f"the action had no visible effect: nothing in the app changed in the {window} ms observed after it"
        why = no_effect_reason(QA_WIDTH - len(said) - 2)
        return [qa_short(said + (f"; {why}" if why else ""), QA_WIDTH)]

    items = []  # (category, moment, line)
    # the snapshots of every burst on one clock: (time, burst index, slot); base[index]: where burst index starts in it
    frames = [(built["start"] + slot / built["clip"].fps, index, slot)
              for index, (_, _, _, built, _, _) in enumerate(rendered) for slot in range(len(built["snapshots"]))]
    base = [0]
    for _, _, _, built, _, _ in rendered:
        base.append(base[-1] + len(built["snapshots"]))

    def snap(k):
        """The snapshot at position k of frames."""
        return rendered[frames[k][1]][3]["snapshots"][frames[k][2]]

    def seen_from(identifier, index, slot):
        """(first, gone) for something that arrived at (burst, slot), as positions in frames: when it was first on
        the screen from then on (a box whose clip still hides all of it is not), and the first frame after that
        without it (None while it was still there at the end of the last burst; first is None if never seen)."""
        first = None
        for k in range(base[index] + slot, len(frames)):
            shown = on_screen(snap(k).get(identifier))
            if first is None and shown:
                first = k
            elif first is not None and not shown:
                return first, k
        return first, None

    def held_by(snapshot, outer, inner):
        """Whether inner is outer or lies inside it, as the tree stood in that snapshot."""
        hop, hops = inner, 0
        while hop is not None and hops < 64:
            if hop == outer:
                return True
            hop, hops = (snapshot.get(hop) or {}).get("p"), hops + 1
        return False

    def readable(box):
        return on_screen(box) and (box.get("v") is None or box["v"] > 0.01)

    def picture_of(box):
        """A picture's size and, when the recorder knows it, its content ("WxH#hash"); None for no picture or one under 24 px."""
        value = str(box.get("img") or "")
        size = value.split("#")[0].split("x")
        if len(size) != 2 or not all(part.isdigit() for part in size) or min(int(size[0]), int(size[1])) < 24:
            return None
        return value.split("#")[0] if "#~" in value or "#" not in value else value  # ("#~<id>" names the layer, not the content)

    def close_by(one, other):
        return abs(one["x"] - other["x"]) <= QA_NEAR and abs(one["y"] - other["y"]) <= QA_NEAR

    def concentric(one, other):
        """Whether each box holds the other's centre: the same spot, whatever their sizes."""
        inside = lambda box, x, y: box["x"] <= x <= box["x"] + box["w"] and box["y"] <= y <= box["y"] + box["h"]
        return (inside(one, other["x"] + other["w"] / 2, other["y"] + other["h"] / 2)
                and inside(other, one["x"] + one["w"] / 2, one["y"] + one["h"] / 2))

    def handed_over(identifier, texts, first_k, gone_k):
        """Of the texts (and pictures) something showed, those that another element took over as it went: within
        QA_HANDOVER frames of its last one, a new holder shows the same words, or a picture of the same size and box
        size, on the screen where it showed them (within QA_NEAR). A new holder is one that did not show it the frame before this one first showed (one
        that came with it counts: two layers of a screen coming back, one of which goes again). A part of it that is
        still on the screen after it was taken out of the tree (handed to another parent) kept what it showed too.
        Returns (texts handed over or kept, whether every picture it showed was)."""
        if gone_k is None:
            return set(), False
        last = snap(gone_k - 1)
        pictures = [(picture_of(box), box) for other, box in sorted(last.items())
                    if held_by(last, identifier, other) and readable(box) and picture_of(box)]
        words = [box for other, box in sorted(last.items()) if held_by(last, identifier, other) and box.get("txt") in texts]
        handed, moved = set(), [False] * len(pictures)
        for k in range(gone_k, min(gone_k + QA_HANDOVER, len(frames))):
            now, then = snap(k), snap(first_k - 1 if first_k >= 1 else first_k)
            removed = now.get(identifier) is None or bool(now[identifier].get("gone"))
            for other, box in sorted(now.items()):
                if box.get("gone") or not readable(box):
                    continue
                # (what it held may outlive it: a part handed to another parent when it was taken out of the tree)
                kept = held_by(now, identifier, other)
                if kept and (other == identifier or not removed):
                    continue
                if (box.get("txt") in texts and any(old["txt"] == box["txt"] and close_by(old, box) for old in words)
                        and (kept or not (other in then and then[other].get("txt") == box["txt"] and readable(then[other])))):
                    handed.add(box["txt"])
                # (an icon replaced in place by another icon: one icon that changes, a wheel's centre turning; also by
                # one that was there before it, on the very spot, and comes back as it goes)
                if is_icon(box.get("txt")):
                    shown_before = other in then and is_icon(then[other].get("txt")) and readable(then[other])
                    handed.update(old["txt"] for old in words if is_icon(old["txt"]) and close_by(old, box)
                                  and (kept or not shown_before or concentric(old, box)))
                for n, (picture, old) in enumerate(pictures):
                    if (picture_of(box) == picture and abs(box["w"] - old["w"]) <= 1 and abs(box["h"] - old["h"]) <= 1 and close_by(old, box)
                            and (kept or not (other in then and picture_of(then[other]) == picture and readable(then[other])))):
                        moved[n] = True
        return handed, bool(pictures) and all(moved)

    def taken_over(identifier, k):
        """Whether something that arrived at frame k only took over what other elements showed shortly before: every
        text and picture (as in handed_over) it shows was on the screen in one of the QA_HANDOVER frames before, in the
        same place, held by something else (a bar rebuilt under a new identifier, still showing the same icons; a list
        remade with the same rows after a blank). Returns the position of the last such frame (k - 1 when nothing was
        missing in between), or None (also when it shows neither)."""
        if k < 1:
            return None
        now = snap(k)
        mine = [box for other, box in sorted(now.items()) if held_by(now, identifier, other) and not box.get("gone") and readable(box)
                and (box.get("txt") or picture_of(box))]
        if not mine:
            return None
        # (further back than the frame before only within the burst: frames of another one lie far apart in time)
        for j in range(k - 1, max(-1, k - 1 - QA_HANDOVER), -1):
            if j < k - 1 and frames[j][1] != frames[k][1]:
                break
            before = snap(j)
            theirs = [box for other, box in sorted(before.items()) if not held_by(now, identifier, other) and not box.get("gone") and readable(box)]
            if all(any(close_by(old, box) and ((box.get("txt") and old.get("txt") == box["txt"]) or (not box.get("txt") and picture_of(old) == picture_of(box)
                       and abs(old["w"] - box["w"]) <= 1 and abs(old["h"] - box["h"]) <= 1)) for old in theirs) for box in mine):
                return j
        return None

    def offset(box):
        return (box.get("ox") or 0, box.get("oy") or 0)

    def scrolled(identifier, k):
        """How far something holding it scrolled from frame k - 1 to frame k (ox, oy: the content moved by minus
        that), or None if nothing did or the two frames lie in different bursts (an offset worked out from the
        common movement of a lazy list's children starts again at 0 with every burst)."""
        if k < 1 or frames[k - 1][1] != frames[k][1]:
            return None
        one, other = snap(k - 1), snap(k)
        for holder in sorted(ledger.ancestors(identifier) - {identifier}):
            if holder in one and holder in other and offset(one[holder]) != offset(other[holder]):
                return (offset(other[holder])[0] - offset(one[holder])[0], offset(other[holder])[1] - offset(one[holder])[1])
        return None

    def scrolling(identifier, k, dx, dy):
        """Whether its move by dx, dy from frame k - 1 to frame k went with a scroll: something holding it scrolled in
        that frame by just as much (its content moves by minus the change of offset); or the action was a drag
        (QA_DRAG) along that way whose finger lifted at most QA_FLING s before, and something holding it, or beside it
        in what holds it, moved with it in that frame (a list's rows, where no offset is told)."""
        if k < 1 or frames[k - 1][1] != frames[k][1]:
            return False
        one, other = snap(k - 1), snap(k)
        along = lambda mx, my: abs(dx - mx) <= max(2.0, 0.25 * math.hypot(mx, my)) and abs(dy - my) <= max(2.0, 0.25 * math.hypot(mx, my))
        moves = [(offset(other[holder])[0] - offset(one[holder])[0], offset(other[holder])[1] - offset(one[holder])[1])
                 for holder in sorted(ledger.ancestors(identifier) - {identifier})
                 if holder in one and holder in other and offset(one[holder]) != offset(other[holder])]
        if moves and (any(along(-mx, -my) for mx, my in moves) or along(-sum(mx for mx, _ in moves), -sum(my for _, my in moves))):
            return True
        gesture = ledger.gesture or {}
        if not gesture.get("at") or not gesture.get("to") or frames[k][0] > (gesture.get("up") or gesture["t"]) + QA_FLING:
            return False
        across, down = gesture["to"][0] - gesture["at"][0], gesture["to"][1] - gesture["at"][1]
        if math.hypot(across, down) < QA_DRAG or not (across * dx > 0 if abs(across) > abs(down) else down * dy > 0):
            return False
        live = lambda box: box is not None and not box.get("gone")
        if moves:
            return True  # (what holds it scrolled with the drag, if not by just as much)
        if any(live(one.get(holder)) and live(other.get(holder)) and (abs(other[holder]["x"] - one[holder]["x"]) >= 1 or abs(other[holder]["y"] - one[holder]["y"]) >= 1)
               and along(other[holder]["x"] - one[holder]["x"], other[holder]["y"] - one[holder]["y"]) for holder in sorted(ledger.ancestors(identifier) - {identifier})):
            return True
        parent = (one.get(identifier) or {}).get("p")
        return parent is not None and any(
            live(box) and live(other.get(beside)) and box.get("p") == parent and beside != identifier
            and (abs(other[beside]["x"] - box["x"]) >= 1 or abs(other[beside]["y"] - box["y"]) >= 1)
            and along(other[beside]["x"] - box["x"], other[beside]["y"] - box["y"]) for beside, box in sorted(one.items()))

    def placed_on_screen(box):
        """Whether some of its box lies on the screen, whatever its opacity or clip."""
        return min(box["x"] + box["w"], width) - max(box["x"], 0) >= 1 and min(box["y"] + box["h"], height) - max(box["y"], 0) >= 1

    def left_view(identifier, first_k, gone_k):
        """How something left the view, between its last frame on the screen and the next: "scroll" when it moved
        (1 pt or more) out of the screen or its clip with what holds it in a scroll or fling (content passing through
        the viewport); "moved" when it moved out of view otherwise and is still there, out of view, at the end of the
        recording (pushed out by a layout change); None when it went where it was (removed, faded, covered). Something dropped from the tree
        as it left counts as moving out when it was already partly past the edge it was moving to."""
        if gone_k is None or gone_k < 1:
            return None
        last, out = snap(gone_k - 1).get(identifier), snap(gone_k).get(identifier)
        if last is None or not on_screen(last):
            return None
        present = out is not None and not out.get("gone") and (out.get("a") or 0) > 0.02
        if (out is not None and (abs(out["x"] - last["x"]) >= 1 or abs(out["y"] - last["y"]) >= 1)
                and (not placed_on_screen(out) or (out.get("v") is not None and out["v"] <= 0.01))):
            dx, dy, moving = out["x"] - last["x"], out["y"] - last["y"], gone_k
        elif not present and scrolled(identifier, gone_k) is not None and not placed_on_screen(
                dict(last, x=last["x"] - scrolled(identifier, gone_k)[0], y=last["y"] - scrolled(identifier, gone_k)[1])):
            return "scroll"  # (dropped from the tree as the scroll of what holds it took it out of view: where it would be now)
        elif not present:
            earlier = snap(gone_k - 2).get(identifier) if gone_k >= 2 else None
            if earlier is None or earlier.get("gone"):
                return None
            dx, dy, moving = last["x"] - earlier["x"], last["y"] - earlier["y"], gone_k - 1
            if (abs(dx) < 1 and abs(dy) < 1) or not (
                    (dy < 0 and last["y"] < 0) or (dy > 0 and last["y"] + last["h"] > height) or (dx < 0 and last["x"] < 0)
                    or (dx > 0 and last["x"] + last["w"] > width) or (last.get("v") is not None and last["v"] < 0.99)):
                return None
        else:
            return None
        if scrolling(identifier, moving, dx, dy):
            return "scroll"
        # (still there at the end of the recording, out of view: one that was taken away later was gone all the same)
        kept = final_state.get(identifier)
        return "moved" if present and kept is not None and (kept.get("a") or 0) > 0.02 and not on_screen(kept) else None

    def scrolled_in(identifier, first_k):
        """Whether something came into view by a scroll (see left_view): the frame before, it was there but out of
        view, and it moved by 1 pt or more with a scroll."""
        if first_k is None or first_k < 1:
            return False
        before, now = snap(first_k - 1).get(identifier), snap(first_k).get(identifier)
        if before is None or now is None or before.get("gone") or (before.get("a") or 0) <= 0.02 or on_screen(before):
            return False
        dx, dy = now["x"] - before["x"], now["y"] - before["y"]
        return (abs(dx) >= 1 or abs(dy) >= 1) and scrolling(identifier, first_k, dx, dy)

    def paint_order(identifier):
        if identifier in final_state and stacking_key(final_state[identifier]) is not None:
            return stacking_key(final_state[identifier])
        path, hops = [], 0
        while identifier is not None and hops < 64:
            path.append(final_state[identifier].get("o", 0) if identifier in final_state else 0)
            identifier, hops = ledger.layers.get(identifier, {}).get("parent"), hops + 1
        return tuple(reversed(path))

    def visible_at_end(identifier, own_paint=False):
        """On the settled screen, and not wholly under something opaque painted over it (with own_paint, what
        changes is the element's own background, which what it holds also paints over)."""
        box = final_state.get(identifier)
        if box is None or not on_screen(box):
            return False
        mine = paint_order(identifier)
        def hides(other, other_box):
            # (a picture held inside it is painted over its own background, opaque or not as the recorder may not know)
            return solid(other_box) or (own_paint and identifier in ledger.ancestors(other) and bool(other_box.get("img")))
        return not any(hides(other, other_box) and (other_box.get("a") or 0) >= 0.99 and other != identifier
                       and (own_paint or identifier not in ledger.ancestors(other)) and other not in ledger.ancestors(identifier)
                       and covers(other_box, box) and paint_order(other) > mine for other, other_box in final_state.items())

    def label(built, identifier):
        return qa_name(built["names"].get(identifier) or ledger.label(identifier))

    def spinner(name):
        return bool(name) and any(word in name.lower() for word in ("spinner", "activityindicator", "progress", "loading", "loader"))

    # (an icon font's glyph is named as an icon: its code point means nothing to a reader)
    icons = qa_icons(ledger)

    def is_icon(text):
        return text is not None and str(text).strip() in icons

    def qa_text(text, most=30):
        return "an icon" if is_icon(text) else qa_quote(text, most)

    def icon_place(text, box=None):
        x, y = (box["x"], box["y"]) if box else icons[str(text).strip()]
        return f" at {x:.0f},{y:.0f}"

    told = set()  # elements a line has been written about

    # -- 1. a toast: a small window of its own, with words, that came up during the step ------------------------------
    # (told even while it is still on the screen at the end: a reader of the screenshot misses a toast easily. A dialog,
    # a menu or a popup the action opened on purpose is not one: their windows hold a DecorView (a dialog's, a
    # PopupWindow's) or a Compose host; a toast's window is the bare view the app hands the window manager.)
    if str(ledger.header.get("platform") or "").startswith("android"):
        born_at = {}
        for tick in ledger.ticks:
            for layer in tick.get("new", []):
                # (what a keyframe holds was there at the marker already: the "before" picture shows it)
                born_at.setdefault(layer["id"], float("-inf") if tick.get("key") else tick["t"])
        for root in sorted(born_at, key=lambda identifier: (born_at[identifier], identifier)):
            if (root not in ledger.layers or ledger.layers[root].get("parent") is not None or born_at[root] < action - 0.02
                    or root in ledger.loops):
                continue
            window = sorted(other for other in ledger.layers if root in ledger.ancestors(other))
            classes = [plain_class(str(ledger.layers[other]["name"])) for other in window]
            if any(name.endswith("DecorView") or name in ("AndroidComposeView", "ComposeView") for name in classes):
                continue
            first_k = next((k for k in range(len(frames)) if frames[k][0] >= born_at[root] - 0.02 and on_screen(snap(k).get(root))), None)
            if first_k is not None:
                gone_k = next((k for k in range(first_k + 1, len(frames)) if not on_screen(snap(k).get(root))), None)
                shots = [snap(k) for k in range(first_k, gone_k if gone_k is not None else len(frames))]
                fps, begin = rendered[frames[first_k][1]][3]["clip"].fps, frames[first_k][0]
            elif on_screen(final_state.get(root)):
                # (it came after the last frame recorded, and is on the settled screen: the screenshot holds it)
                gone_k, shots, fps, begin = None, [final_state], rendered[-1][3]["clip"].fps, born_at[root]
            else:
                continue
            if area(shots[0][root]) >= QA_TOAST * width * height:
                continue
            # (its words: those of the first frame in which any of them can be read)
            words = next((said for said in ([box["txt"] for inner, box in sorted(shot.items(), key=lambda pair: (round(pair[1]["y"] / 10), pair[1]["x"]))
                                             if box.get("txt") and str(box["txt"]).strip() and readable(box)
                                             and (held_by(shot, root, inner) or (shot is final_state and root in ledger.ancestors(inner)))]
                                            for shot in shots) if said), None)
            if not words:
                continue
            what = "a toast" if any("toast" in str(ledger.layers[other]["name"]).lower() for other in window) else "a small window of its own (a toast?)"
            span = (f"was gone {lasting(begin, frames[gone_k][0], fps)} later" if gone_k is not None else "is still on the screen")
            said = " | ".join(qa_quote(text, 70) for text in list(dict.fromkeys(words))[:2])
            items.append((1, begin, f"{what} appeared at {at(begin, fps)} and {span}: {said}"))
            told.update(window)

    # -- 2. shown and gone again before the screen settled (and 4: a plain frame over the screen) ------------------------
    gone_again = []  # (category, begin, end, fps, what, moved): grouped into lines below (moved: it moved out of view, still there)
    small = []  # (begin, end, fps, picture) of unnamed things without words that came and went (picture: it showed one)

    def opacity(box):
        """How much of what lies behind a box its own fill hides: its opacity times its colour's alpha (0 without a fill)."""
        colour = str(box.get("bg") or "") if box else ""
        return (box.get("a") or 0) * (int(colour[6:8], 16) / 255 if len(colour) == 8 else 1) if colour else 0.0

    def part_of_shown(identifier, first_k, gone_k):
        """Whether something holding it was on the screen already, in the same place (within 2 pt), the frame before
        it first showed, and was no longer on the screen once it had gone (or at the end, if it never went): it is a layer of what was there and went
        away (a menu's platter remade for its closing), not a new frame over the screen."""
        if first_k is None or first_k < 1 or frames[first_k - 1][1] != frames[first_k][1]:
            return False
        before, now = snap(first_k - 1), snap(first_k)
        after = snap(gone_k) if gone_k is not None else snap(len(frames) - 1)
        mine = now.get(identifier)
        for holder in sorted(ledger.ancestors(identifier) - {identifier}):
            was = before.get(holder)
            if (mine is None or was is None or was.get("gone") or (was.get("a") or 0) < 0.5 or not on_screen(was)
                    or any(abs(was[key] - mine[key]) > 2 for key in ("x", "y", "w", "h"))):
                continue
            if not on_screen(after.get(holder)):
                return True
        return False

    def video_placeholder(identifier):
        """Whether it is a video player's shutter (ExoPlayer's exo_shutter, black until the first frame), or holds the
        surface a video is drawn on (a SurfaceView or a TextureView)."""
        name = str(ledger.layers.get(identifier, {}).get("name") or "")
        return "shutter" in name.lower() or any(
            str(layer.get("name") or "").endswith(("SurfaceView", "TextureView")) and identifier in ledger.ancestors(other)
            for other, layer in ledger.layers.items())

    def bared(k, identifier):
        """(shown, bare): the area of it on the screen in the snapshot at position k of frames, and how much of that
        no one opaque thing painted over it there hides (the tape's "under X", cover_of, as the tree stood in that
        snapshot; two covers that each hide a part are not added up, so bare may be more than what showed)."""
        shot, built = snap(k), rendered[frames[k][1]][3]
        box = shot.get(identifier)
        if not on_screen(box):
            return 0.0, 0.0
        turn = math.radians(box.get("r") or 0)
        if abs(math.sin(turn)) > 0.01:
            wide = abs(box["w"] * math.cos(turn)) + abs(box["h"] * math.sin(turn))
            high = abs(box["w"] * math.sin(turn)) + abs(box["h"] * math.cos(turn))
            box = dict(box, x=box["x"] + (box["w"] - wide) / 2, y=box["y"] + (box["h"] - high) / 2, w=wide, h=high)
        left, top = max(box["x"], 0), max(box["y"], 0)
        right, bottom = min(box["x"] + box["w"], width), min(box["y"] + box["h"], height)
        shown, key = max(0.0, right - left) * max(0.0, bottom - top), built["paint_key"](shot, identifier)
        hidden = max((cover_overlap(o, left, top, right, bottom) for other, o in shot.items()
                      if solid(o) and not o.get("gone") and (o.get("a") or 0) >= 0.99 and other != identifier
                      and not held_by(shot, identifier, other) and not held_by(shot, other, identifier)
                      and built["paint_key"](shot, other) > key), default=0.0)
        return shown, max(0.0, shown - hidden)

    def seen_bare(identifier, first_k, gone_k, enough):
        """Whether something that came and went was really seen: enough(shown, bare) (see bared) in at least 2 of its
        snapshots from first_k up to gone_k (the end, when None), or in its only one. A frame painted under an opaque
        screen, or bared only along a thin rim while a dialog grows over it, is no blank moment a viewer saw; nor is one
        bared for a single refresh of a longer stay (too short to tell from the recorder catching a hand-over half done)."""
        if first_k is None:
            return True
        span = range(first_k, gone_k if gone_k is not None else len(frames))
        return not span or sum(bool(enough(*bared(k, identifier))) for k in span) >= min(2, len(span))

    def transient(built, identifier, texts, box, begin, end, fps, fills, boxes=(), first_k=None, gone_k=None, called=None):
        """Notes something that was shown and gone again; False when it shows nothing worth naming. boxes: its
        boxes while it was shown, for how much of the screen behind it its fill hid at most. first_k, gone_k: its
        first frame on the screen and the first one after without it, as positions in frames, when known. called: a
        name for it when it has none of its own."""
        name = label(built, identifier) or called
        texts = [text for text in dict.fromkeys(texts) if text and text.strip()]
        left = left_view(identifier, first_k, gone_k) if first_k is not None else None
        if left == "scroll":
            return False  # (content that passed through the view in a scroll: still there, out of view)
        if first_k is not None:
            handed, pictures = handed_over(identifier, texts, first_k, gone_k)
            if (handed and len(handed) == len(texts)) or (pictures and not texts):
                return False  # (what it showed is still on the screen, held by something new: a hand-over, not a going)
            texts = [text for text in texts if text not in handed]
        if not texts and video_placeholder(identifier):
            # (a video player's black shutter, shown until the video's first frame: told only when it lasts)
            if end is not None and end - begin < QA_VIDEO:
                return False
            if not seen_bare(identifier, first_k, gone_k, lambda shown, bare: bare >= 0.5 * shown > 0):
                told.add(identifier)  # (said for: nothing else is to be told of what was never on show)
                return False  # (mostly under something opaque painted over it: the black was never on show)
            share = round(100 * max(area(shown) for shown in [box, *boxes] if shown) / (width * height)) if box is not None else None
            items.append((4, begin, f"a video's black placeholder{f' (over {share}% of the screen)' if share else ''} showed from {at(begin, fps)}"
                                    + (f" for {lasting(begin, end, fps)}, until the video's first frame" if end is not None else ", and was gone before the end")))
        elif texts:
            said = [qa_text(text, 40 if len(texts) == 1 else 24) for text in texts]
            said = [one for k, one in enumerate(said) if one != "an icon" or "an icon" not in said[:k]]  # (several icons: said once)
            what = " | ".join(said[:3]) + (f" (+{len(said) - 3} more)" if len(said) > 3 else "")
            if said == ["an icon"] and not name:
                what += icon_place(texts[0], box)
            gone_again.append((2, begin, end, fps, what + (f" ({name})" if name else ""), left == "moved"))
        elif box is not None and area(box) >= 0.3 * width * height and fills and part_of_shown(identifier, first_k, gone_k):
            return False
        elif (box is not None and area(box) >= 0.3 * width * height and fills and max([opacity(other) for other in boxes if other] or [opacity(box)]) > 0
                and not seen_bare(identifier, first_k, gone_k, lambda shown, bare: bare >= 0.3 * width * height)):
            # (a frame is one over 30% of the screen or more: so must the part of it be that nothing opaque hid; what
            # was never on show is said for all the same, so that nothing else, its content come late say, is told of it)
            told.add(identifier)
            return False  # (a frame painted under an opaque screen while it was there: no blank moment on the screen)
        elif box is not None and area(box) >= 0.3 * width * height and fills and max([opacity(other) for other in boxes if other] or [opacity(box)]) > 0:
            # (a frame needs a fill of its own: what it holds may paint only a small part of it)
            colour = str(box.get("bg") or "")[:6]
            share = round(100 * area(box) / (width * height))
            peak = max([opacity(other) for other in boxes if other] or [opacity(box)])
            if peak >= 0.75:
                strength = f" ({round(100 * peak)}% opaque)" if peak < 0.95 else ""
                gone_again.append((4, begin, end, fps, f"a plain {colour + ' ' if colour else ''}frame over {share}% of the screen{strength}", left == "moved"))
            else:
                # (a dimming backdrop, say: the screen stays seen through it, so it is no blank moment)
                gone_again.append((2, begin, end, fps, f"a translucent {colour + ' ' if colour else ''}layer (at most {round(100 * peak)}% opaque) over {share}% of the screen", left == "moved"))
        elif name and box is not None and area(box) >= 400:
            gone_again.append((2, begin, end, fps, name, left == "moved"))
        elif box is not None and area(box) >= 0.3 * width * height and fills:
            return False  # (a large box without a fill of its own, nor a name: no small shape, and no frame either)
        elif box is not None and area(box) >= 16:
            if not left:
                # (a picture of its own, or one held inside it, while it was shown: a tile, a thumbnail)
                shown = [snap(k) for k in range(first_k, gone_k if gone_k is not None else len(frames))] if first_k is not None else []
                picture = any(picture_of(other) for other in [box, *boxes] if other) or any(
                    picture_of(inner_box) and held_by(shot, identifier, inner) and on_screen(inner_box)
                    for shot in shown for inner, inner_box in shot.items())
                small.append((begin, end, fps, picture))
            return False
        else:
            return False
        told.add(identifier)
        return True

    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps, qa, snapshots = built["clip"].fps, built.get("qa", {}), built["snapshots"]
        when = lambda slot: built["start"] + slot / fps
        for flash in qa.get("flashes", []):
            identifier = flash["id"]
            if flash["pushed"] or identifier in ledger.loops or identifier in told:
                continue
            box = snapshots[flash["from"]].get(identifier)
            gone_k = base[index] + flash["to"] + 1 if flash["to"] + 1 < len(snapshots) else None
            transient(built, identifier, flash["texts"], box, when(flash["from"]), when(flash["to"] + 1), fps, flash["fills"],
                      [shot.get(identifier) for shot in snapshots[flash["from"]:flash["to"] + 1]], base[index] + flash["from"], gone_k)
        for arrival in qa.get("appears", []):
            identifier = arrival["id"]
            if visible_at_end(identifier) or identifier in told or identifier in ledger.loops:
                continue
            box = snapshots[-1].get(identifier)
            first_k, gone_k = seen_from(identifier, index, arrival["slot"]) if arrival["slot"] >= 0 else (None, None)
            if first_k is not None:
                transient(built, identifier, arrival["texts"], box, frames[first_k][0], None if gone_k is None else frames[gone_k][0], fps, arrival["fills"],
                          [shot.get(identifier) for shot in snapshots[max(0, arrival["slot"]):]], first_k, gone_k)
        # (the tape folds what arrives in a scrolling container, keeping its place in its content, into the scroll: such a
        # thing that showed words and then, on its own, jumped out of view, while nothing holding it moved that way or
        # scrolled by as much, came and went all the same: an error banner pushed aside while its list was nudged. So
        # did one that went where it was, faded out or taken away, while what carries it stayed on the screen: a
        # "Preparing" bar on a screen that slid in. Of a holder and what it holds that both came and went so, the outer
        # one is told, under the name of an inner one when it has none of its own.)
        qualified = {}
        for identifier in sorted(built["riders"], key=lambda identifier: (len(ledger.ancestors(identifier)), identifier)):
            slot = built["born"].get(identifier, 0)
            if (slot <= 0 or identifier in told or identifier in ledger.loops or visible_at_end(identifier)
                    or any(holder in told or holder in qualified for holder in ledger.ancestors(identifier) - {identifier})):
                continue
            first_k, gone_k = seen_from(identifier, index, slot)
            left = left_view(identifier, first_k, gone_k) if first_k is not None else None
            if first_k is None or gone_k is None or frames[first_k][0] < action - 0.02 or left not in ("moved", None):
                continue
            one, other = snap(gone_k - 1), snap(gone_k)
            if left == "moved":
                mine = (other[identifier]["x"] - one[identifier]["x"], other[identifier]["y"] - one[identifier]["y"])
                if any(holder in one and holder in other and abs(other[holder]["x"] - one[holder]["x"] - mine[0]) < 1
                       and abs(other[holder]["y"] - one[holder]["y"] - mine[1]) < 1 for holder in ledger.ancestors(identifier) - {identifier}):
                    continue  # (it moved with something holding it)
            else:
                carrier = built["owner_of"](identifier)
                if gone_k - first_k < 2 or carrier == identifier or not on_screen(other.get(carrier)):
                    continue  # (a frame's glimpse; or what carries it left the screen with it)
                # (it went where it stood: still for its last frames, and not moved as it went; content sliding away
                # with a screen is not this)
                last = [snap(k).get(identifier) for k in range(max(first_k, gone_k - 3), gone_k + 1)]
                if any(box is None or abs(box["x"] - one[identifier]["x"]) >= 1 or abs(box["y"] - one[identifier]["y"]) >= 1
                       for box in last if box is not None and not box.get("gone")) or any(box is None for box in last[:-1]):
                    continue
                # (nor a text that another one replaced on the spot, at once or fading across: "Preparing" becoming
                # "Uploading" in the same bar; the other one is new since it came)
                held = [box for inner, box in one.items() if box.get("txt") and held_by(one, identifier, inner) and readable(box)]
                before = snap(first_k - 1) if first_k >= 1 else {}
                if any(box.get("txt") and readable(box) and not held_by(snap(k), identifier, inner) and any(close_by(old, box) for old in held)
                       and not (inner in before and readable(before[inner]))
                       for k in range(first_k, min(gone_k + QA_HANDOVER, len(frames))) for inner, box in snap(k).items()):
                    continue
            # (what it showed: the words of the first frame in which any of them could be read, which may come after
            # the thing itself, as it fades in)
            for k in range(first_k, gone_k):
                shot = snap(k)
                words = [box["txt"] for inner, box in sorted(shot.items(), key=lambda pair: (round(pair[1]["y"] / 10), pair[1]["x"]))
                         if box.get("txt") and not box.get("gone") and held_by(shot, identifier, inner) and readable(box)]
                if words:
                    qualified[identifier] = (words, snap(first_k).get(identifier), first_k, gone_k)
                    break
        for identifier, (words, box, first_k, gone_k) in qualified.items():
            # (an unnamed holder: named after the outermost named thing inside it)
            inner = next((label(built, other) for other in sorted(snap(first_k), key=lambda other: (len(ledger.ancestors(other)), other))
                          if other != identifier and held_by(snap(first_k), identifier, other) and label(built, other)), None)
            transient(built, identifier, words, box, frames[first_k][0], frames[gone_k][0], fps, [], [], first_k, gone_k, inner)
    small = [one for one in small if one[1] is None or one[1] - one[0] >= 0.1]
    if len(small) >= 3:
        first_in, last_out = min(one[0] for one in small), max((one[1] for one in small if one[1] is not None), default=None)
        # (pictures when every one of them showed one: tiles of a wheel, thumbnails; shapes otherwise)
        kind = "pictures" if all(one[3] for one in small) else "shapes without text"
        gone_again.append((2, first_in, last_out, small[0][2], f"{len(small)} small unnamed {kind}", False))
    groups = {}
    for category, begin, end, fps, what, moved in gone_again:
        groups.setdefault((category, round(begin * 40), None if end is None else round(end * 40), moved), []).append((begin, end, fps, what))
    for (category, _, _, moved), group in groups.items():
        begin, end, fps, _ = group[0]
        whats = list(dict.fromkeys(what for *_, what in group))
        what = ", ".join(whats[:2]) + (f" and {len(whats) - 2} more" if len(whats) > 2 else "")
        several = len(whats) > 1 or whats[0][:1].isdigit()
        if moved:
            # (pushed out of the screen by a change of layout, or sliding away: no longer in view, but still there)
            span = f"at {at(begin, fps)} and {'were' if several else 'was'} moved out of view {lasting(begin, end, fps)} later"
        else:
            span = f"at {at(begin, fps)}" + (f" and {'were' if several else 'was'} gone {lasting(begin, end, fps)} later" if end is not None
                                             else f" and {'were' if several else 'was'} gone before the end")
        # (a long list of what showed is cut short, never the end of the line that says when it went)
        items.append((category, begin, qa_short(f"{qa_short(what, max(40, QA_WIDTH - len(' appeared ' + span)))} appeared {span}", QA_WIDTH)))
    # endless animations (a spinner, a placeholder's shimmer): when their element was really on the screen
    def shown_spans(identifier):
        """[from, to] stretches in which the layer itself was on the screen; to is None while it still was at the end."""
        state, spans, was = None, [], False
        for tick in ledger.ticks:
            for layer in tick.get("new", []):
                if layer["id"] == identifier:
                    state = dict(layer)
            if state is not None and str(identifier) in tick.get("ch", {}):
                state.update(tick["ch"][str(identifier)])
            if identifier in tick.get("gone", []):
                state = None
            now = state is not None and min(state.get("w") or 0, state.get("h") or 0) >= QA_LOOP_SIZE and on_screen(state)
            if now != was:
                if now:
                    spans.append([tick["t"], None])
                else:
                    spans[-1][1] = tick["t"]
                was = now
        return spans

    spun, keeps, spinners = {}, [], []  # spinners: (element, when it went) of the endless animations told as come and gone
    first_begun = {}
    for loop in loops:
        first_begun[loop["id"]] = min(first_begun.get(loop["id"], loop["begun"]), loop["begun"])
    recorded_until = max(tick["t"] for tick in ledger.ticks)
    for loop in {loop["id"]: loop for loop in loops}.values():
        spans = shown_spans(loop["id"])
        begun_at = first_begun[loop["id"]]
        if begun_at >= action - loop["within"]:
            # (on the screen already, perhaps, but still until its endless animation began with or after the action)
            spans = [[max(begin, begun_at), end] for begin, end in spans if end is None or end > begun_at]
        if not spans or any(begin <= action - 0.02 and (end is None or end > action) for begin, end in spans):
            continue  # (never seen, or moving on the screen already when the action came: the "before" picture shows it)
        later = [(begin, end) for begin, end in spans if begin >= action - 0.02]
        if not later:
            continue
        if later[-1][1] is None:
            # (an animation the recorder saw move frame by frame, and then saw no more, was stopped without its end being
            # declared: a spinner that became a check mark)
            stopped = begun_at < ledger.last_change.get(loop["id"], 0) < recorded_until - 0.5
            if visible_at_end(loop["id"], "background" in loop["key"].lower()) and not stopped:
                keeps.append((later[0][0], qa_name(ledger.label(loop["id"])), final_state[loop["id"]]))
            continue
        begun, ended = later[0][0], later[0][1]
        if any(other in told for other in sorted(ledger.ancestors(loop["id"]) - {loop["id"]})):
            continue  # (it came and went inside something already told as shown and gone: a spinner's own container)
        spun.setdefault((round(begun * 20), round(ended * 20)), []).append((loop, begun, ended))
    for group in spun.values():
        _, begun, ended = group[0]
        names = list(dict.fromkeys(filter(None, (qa_name(ledger.label(loop["id"])) for loop, _, _ in group))))
        what = (f"{len(group)} looping animations (a loading shimmer or spinners" + (f": {', '.join(names[:2])}" if names else "") + ")"
                if len(group) > 1 else f"a looping animation ({names[0] if names else 'a spinner or shimmer'})")
        told.update(loop["id"] for loop, _, _ in group)
        spinners += [(loop["id"], ended) for loop, _, _ in group]
        items.append((2, begun, f"{what} showed from {ms(begun)} ms to {ms(ended)} ms after {since}, then {'were' if len(group) > 1 else 'was'} gone"))

    def colour_apart(one, other):
        """The largest difference of two colours (rrggbb or rrggbbaa; none is transparent) in one channel, 0 to 255."""
        def channels(value):
            value = str(value or "")
            if len(value) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in value):
                return None if value else [0, 0, 0, 0]
            return [int(value[k:k + 2], 16) for k in (0, 2, 4)] + [int(value[6:8], 16) if len(value) == 8 else 255]
        a, b = channels(one), channels(other)
        return 255 if a is None or b is None else max(abs(x - y) for x, y in zip(a, b))

    def overlap(one, other):
        return (one is not None and other is not None and min(one["x"] + one["w"], other["x"] + other["w"]) > max(one["x"], other["x"])
                and min(one["y"] + one["h"], other["y"] + other["h"]) > max(one["y"], other["y"]))
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps, snapshots = built["clip"].fps, built["snapshots"]
        for identifier, slot in built.get("qa", {}).get("loops_removed", []):
            born = next((tick["t"] for tick in ledger.ticks if not tick.get("key") and any(layer["id"] == identifier for layer in tick.get("new", []))), None)
            if identifier in told or born is None or born < action - 0.02:
                continue
            gone = built["start"] + slot / fps
            # (another layer of a spinner already told, going with it: a refresh control's spinner and its seed view;
            # or the spinner inside something told as shown and gone)
            if any(other in told for other in sorted(ledger.ancestors(identifier) - {identifier})):
                continue
            if slot >= 1 and any(abs(ended - gone) <= 2 / fps and overlap(snapshots[slot - 1].get(identifier), snapshots[slot - 1].get(other))
                                 for other, ended in spinners):
                continue
            told.add(identifier)
            spinners.append((identifier, gone))
            name = label(built, identifier) or "a spinner"
            items.append((2, born, f"{name} (an endless animation) showed from {ms(born)} ms until {ms(built['start'] + slot / built['clip'].fps)} ms"))
    # a dialog of the system's that came and went
    for event in events:
        if event["kind"] == "inactive" and (event.get("why") or event.get("txt")):
            back = next((other["t"] for other in ledger.events if other["kind"] == "active" and other["t"] > event["t"]), None)
            if back is not None:
                said = f" {qa_quote(event['txt'], 40)}" if event.get("txt") else ""
                why = event.get("why", "system")
                items.append((2, event["t"], f"{'an' if why[:1] in 'aeiou' else 'a'} {why} dialog{said} appeared at {ms(event['t'])} ms and was gone {round((back - event['t']) * 1000)} ms later"))
    # another app or a system screen in front of the app for a while, gone again: the recording does not show it
    for start, back, event in unfocused:
        if start >= action - 0.05 and back is not None and back - start >= QA_AWAY and not (event.get("why") or event.get("txt")):
            items.append((2, start, f"the app was not in front from {ms(start)} ms to {ms(back)} ms (another app or a system screen over it): "
                                    f"what showed then is not in the recording"))

    # -- 3. a text that changed more than once, or came back -------------------------------------------------------------
    texts = {}
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps = built["clip"].fps
        for identifier, (subject, changes) in built.get("qa", {}).get("texts", {}).items():
            entry = texts.setdefault(identifier, {"subject": subject, "changes": [], "fps": fps})
            entry["changes"] += [(built["start"] + slot / fps, old, new) for slot, old, new in changes]
    import re
    said = (run / "action.txt").read_text(errors="replace").split("\n", 1)[0] if (run / "action.txt").exists() else ""
    typed = bool(re.search(r"\b(type|typed|fill|filled)\b", said, re.IGNORECASE))
    # the words typed, as the driver's command gives them ("type <text>", "fill <target> <text>")
    command = re.search(r"\b(type|fill)\s+(.*)$", said, re.IGNORECASE)
    typed_text = None
    if command:
        words = command.group(2).split(";")[0].strip()
        if command.group(1).lower() == "fill":
            words = re.sub(r"^(-?[\d.]+\s+-?[\d.]+|\S+)\s*", "", words, count=1)
        typed_text = words.strip().strip("'\"") or None

    def echo(old, new):
        """Whether a text that changed in a type or fill step only shows what was typed: the words themselves, a part of
        them or their start, added to what the field held, or a password field's dots. (Without the typed words known:
        any text that only grew.)"""
        old, new = str(old or ""), str(new or "")
        if typed_text is None:
            return new.startswith(old)
        shown = new.strip()
        added = new[len(old):].strip() if new.startswith(old) else None
        return (not shown or set(shown) <= set("•●*·∙") or shown in typed_text or typed_text in shown
                or (added is not None and (not added or added in typed_text)))
    retold, sequences = set(), {}
    for identifier, entry in sorted(texts.items(), key=lambda pair: qa_name(pair[1]["subject"].rsplit(" text", 1)[0].replace("a text in ", "")) is None):
        changes = sorted(entry["changes"])
        if len(changes) < 2 or identifier in told:
            continue
        values = [changes[0][1]] + [new for _, _, new in changes]
        if typed and all(str(new or "").startswith(str(old or "")) for _, old, new in changes):
            continue  # letters typed one by one
        if all(not value or is_icon(value) for value in values):
            continue  # (one icon changing into another in place: a toggle, a wheel's centre turning)
        subject = entry["subject"].rsplit(" text", 1)[0]
        name = qa_name(subject.replace("a text in ", ""))
        who = (f"a text in {name}" if subject.startswith("a text in ") else name) if name else "a text"
        shown = lambda value: qa_text(value or "", 20) if value else "(empty)"
        fps, first, last = entry["fps"], changes[0][0], changes[-1][0]
        back = values[-1] == values[0]
        if len(values) <= 4:
            steps = " -> ".join(shown(value) for value in values)
            brief = [f"{shown(values[k + 1])} for {lasting(changes[k][0], changes[k + 1][0], fps)}" for k in range(len(changes) - 1)
                     if changes[k + 1][0] - changes[k][0] <= 0.25]
            line = (f"{who} went {steps} between {at(first, fps)} and {at(last, fps)}" + (", back where it started" if back else "")
                    + (f"; showed {brief[0]}" if brief else ""))
        else:
            steps = " -> ".join(shown(value) for value in values[:3]) + " ... -> " + shown(values[-1])
            line = f"{who} changed {len(changes)} times between {at(first, fps)} and {at(last, fps)}: {steps}" + (" (back where it started)" if back else "")
        retold.add(identifier)
        if (tuple(values), round(first * 20)) in sequences:
            continue  # (a label and the control around it holding the same words: said once, by the one with a name)
        sequences[(tuple(values), round(first * 20))] = line
        items.append((3, first, line))

    # -- 4. flicker: something that vanished and came back, a colour that flashed, an entrance played twice ----------------
    # (what was remade under new identifiers after a blank of a few frames: the same words or pictures in the same place,
    # gone in between)
    remade = {}
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps = built["clip"].fps
        for arrival in built.get("qa", {}).get("appears", []):
            k = base[index] + arrival["slot"]
            if arrival["slot"] < 0 or arrival["id"] in told or arrival["id"] in ledger.loops or frames[k][0] < action - 0.02:
                continue
            j = taken_over(arrival["id"], k)
            if j is None or j >= k - 1:
                continue
            told.add(arrival["id"])
            name = label(built, arrival["id"])
            what = qa_text(arrival["texts"][0], 24) if arrival["texts"] else "a picture"
            remade.setdefault(round(frames[j + 1][0] * 20), []).append((frames[j + 1][0], frames[k][0], fps, what + (f" ({name})" if name else "")))
    for group in remade.values():
        begin, end, fps, _ = group[0]
        whats = list(dict.fromkeys(what for *_, what in group))
        what = ", ".join(whats[:2]) + (f" and {len(whats) - 2} more" if len(whats) > 2 else "")
        items.append((4, begin, f"{what} {'all ' if len(whats) > 1 else ''}vanished and came back: gone {lasting(begin, end, fps)} at {at(begin, fps)}"))
    def went_busy(identifier, snapshots, alpha, first, last, fps):
        """For something that was out of sight from slot first to last of a burst: the slot at which it went disabled,
        from half a second before, if it did (its state "st"); and what took its place while it was out, if something
        did: an element on the same spot, outside it, that was not seen as it began to fade and is seen in the middle
        of the gap ("a small unnamed element (a spinner?)" for an unnamed one of 32 pt or less)."""
        busy = next((slot for slot in range(max(0, first - round(0.5 * fps)), last + 1)
                     if "disabled" in str((snapshots[slot].get(identifier) or {}).get("st") or "")), None)
        began = next((slot for slot in range(first - 1, -1, -1) if alpha[slot] >= 0.95), None)
        mine = snapshots[first - 1].get(identifier) if first >= 1 else None
        if began is None or mine is None:
            return busy, None
        middle = snapshots[(first + last) // 2]
        seen = lambda box: box is not None and not box.get("gone") and (box.get("a") or 0) >= 0.5 and on_screen(box)
        for other, box in sorted(middle.items()):
            if (other == identifier or other in ledger.ancestors(identifier) or identifier in ledger.ancestors(other) or not seen(box)
                    or not concentric(mine, box) or area(box) >= area(mine) * 1.5
                    or ((snapshots[began].get(other) or {}).get("a") or 0) > 0.05 or seen(snapshots[-1].get(other))):
                continue
            name = qa_name(ledger.label(other))
            if name:
                return busy, name
            return busy, ("a small unnamed element (a spinner?)" if max(box["w"], box["h"]) <= 32 else f"an element at {box['x']:.0f},{box['y']:.0f}")
        return busy, None

    for index, (first_change, last_change, _, built, _, _) in enumerate(rendered):
        fps, clip, snapshots = built["clip"].fps, built["clip"], built["snapshots"]
        when = lambda slot: built["start"] + slot / fps
        by_name = {name: identifier for identifier, name in built["names"].items()}
        blinked, faded = {}, {}
        for name, values in sorted(clip.tracks.items(), key=lambda pair: len(ledger.ancestors(by_name.get(pair[0])))):
            identifier = by_name.get(name)
            if identifier is None or identifier in ledger.loops:
                continue
            alpha, count = values[:, 4], len(values)
            low = alpha <= 0.05
            slot = 1
            dips = []
            while slot < count - 1:
                if low[slot] and alpha[:slot].max() >= 0.5 and not low[slot - 1]:
                    end = slot
                    while end + 1 < count and low[end + 1]:
                        end += 1
                    swapped = any(str(snapshots[slot - 1].get(identifier, {}).get(key)) != str(snapshots[min(end + 1, count - 1)].get(identifier, {}).get(key))
                                  for key in ("txt", "img"))
                    # (a blink goes and comes back abruptly with the same content; otherwise it faded out and back in,
                    # often to new content: a designed transition, still a moment without it)
                    reach = max(1, round(0.05 * fps))
                    abrupt = alpha[max(0, slot - reach):slot].max() >= 0.5 and end + 1 < count and alpha[end + 1:end + 1 + reach].max() >= 0.5
                    # (a brief fade to new content is how a value is swapped: a number rolls, a list is replaced)
                    if (end + 1 < count and alpha[end + 1:].max() >= 0.5 and when(slot) >= action - 0.02
                            and (not swapped or (end + 1 - slot) / fps >= 0.15)):
                        dips.append((slot, end, abrupt and not swapped, swapped))
                    slot = end + 1
                else:
                    slot += 1
            box = snapshots[dips[0][0] - 1].get(identifier) if dips else None
            if not dips or box is None or not on_screen(box) or (area(box) < 400 and not box.get("txt")):
                continue
            if any(blinked.get(other) == dips[0][0] for other in ledger.ancestors(identifier) - {identifier}):
                continue  # (it went with something that holds it)
            blinked[identifier] = dips[0][0]
            inside = [shot_box.get("txt") for other, shot_box in snapshots[dips[0][0] - 1].items()
                      if shot_box.get("txt") and not shot_box.get("gone") and identifier in ledger.ancestors(other) and on_screen(shot_box)]
            who = label(built, identifier)
            what = (qa_text(inside[0], 24) + (f" (+{len(inside) - 1} more)" if len(inside) > 1 else "")) if inside else None
            whole = area(box) >= 0.4 * width * height
            thing = (f"the main content ({who or what or 'a large area'})" if whole else
                     f"{who} ({what})" if who and what else who or what or f"the box at {box['x']:g},{box['y']:g}")
            spans = ", ".join(f"{lasting(when(a), when(b + 1), fps)} at {at(when(a), fps)}" for a, b, *_ in dips[:3])
            times = f" {len(dips)} times" if len(dips) > 1 else ""
            busy, stand_in = went_busy(identifier, snapshots, alpha, dips[0][0], dips[0][1], fps) if len(dips) == 1 else (None, None)
            if busy is not None or stand_in is not None:
                # (a button that went busy: disabled, and something small in its place while it was out, a spinner)
                a, b = dips[0][0], dips[0][1]
                enabled = "disabled" not in str((snapshots[-1].get(identifier) or {}).get("st") or "")
                how = ((f"went disabled at {at(when(busy), fps)} and " if busy is not None else "")
                       + (f"was replaced by {stand_in}" if stand_in else "vanished") + f" for {lasting(when(a), when(b + 1), fps)} from {at(when(a), fps)}, "
                       + f"then came back{' enabled' if busy is not None and enabled else ''}")
                told.add(identifier)
            elif any(blink for _, _, blink, _ in dips):
                how = f"vanished and came back{times}: gone {spans}"
                told.add(identifier)
            else:
                # (what it shows after a fade to new content may still have come late: that is told too)
                how = f"faded out and back in{' to new content' if any(new for *_, new in dips) else ''}{times}: invisible {spans}"
            faded.setdefault((how, round(when(dips[0][0]) * 20)), []).append((when(dips[0][0]), thing))
        for (how, _), group in faded.items():
            things = [thing for _, thing in group]
            several = len(things) > 1
            what = ", ".join(things[:2]) + (f" and {len(things) - 2} more" if len(things) > 2 else "")
            items.append((4, group[0][0], what + " " + (how.replace("vanished", "all vanished").replace("faded", "all faded") if several else how)))
        for identifier, (name, changes) in built.get("qa", {}).get("colors", {}).items():
            for k in range(len(changes) - 1):
                (slot, old, new), (back, _, again) = changes[k], changes[k + 1]
                if again == old and old != new and (back - slot) / fps <= 0.15 and colour_apart(old, new) >= QA_FLICKER:
                    # (a control that lights up under the finger while it is pressed is press feedback, not a flicker)
                    gesture, box = ledger.gesture or {}, snapshots[slot].get(identifier) or {}
                    touched = gesture.get("at") and box and box["x"] <= gesture["at"][0] <= box["x"] + box["w"] and box["y"] <= gesture["at"][1] <= box["y"] + box["h"]
                    if touched and gesture["t"] - 0.05 <= when(slot) <= (gesture["up"] or gesture["t"]) + 0.15:
                        continue
                    # (nor, in a press the app received no touch for, one that came soon after the driver's marker:
                    # no touch says where the finger was, and a control's pressed colour looks just like this)
                    if pressing and action - 0.05 <= when(slot) <= action + QA_PRESS_UNSEEN:
                        continue
                    who = qa_name(name) or "an element"
                    # (rrggbb, or rrggbbaa where only the alpha differs)
                    keep = 6 if str(old)[:6] != str(new)[:6] else 8
                    items.append((4, when(slot), f"{who} flickered: its colour went {str(old)[:keep] or 'none'} -> {str(new)[:keep] or 'none'} and back, "
                                                 f"for {lasting(when(slot), when(back), fps)} at {at(when(slot), fps)}"))
                    break
        for identifier, name, begin, end, text in built.get("qa", {}).get("hidden", []):
            shown = lambda slots: any(on_screen(snapshots[slot].get(identifier)) and (snapshots[slot][identifier].get("v") is None or snapshots[slot][identifier]["v"] > 0.5)
                                      for slot in slots)
            if not (shown(range(0, begin)) and shown(range(end + 1, len(snapshots)))):
                continue  # (not seen before it was hidden, or not after: it was coming in or going, not hidden for a while)
            items.append((4, when(begin), f"the text {qa_quote(text, 30)} was hidden (clipped) for {lasting(when(begin), when(end + 1), fps)} "
                                          f"at {at(when(begin), fps)}, then shown again"))
        # an entrance that played twice: it reached its end, went most of the way back, and arrived again
        pulsing = {name for burst in rendered for name, _ in burst[3].get("qa_looping", [])}
        # (not in a change that goes on past this burst, cut short or carried on in the next one: what keeps coming
        # and going there, a carousel turning, says nothing about an entrance played twice)
        cycling = bool(rendered[index][4]) or (index + 1 < len(rendered) and bool(rendered[index + 1][5]))
        for name, values in (() if cycling else clip.tracks.items()):
            identifier = by_name.get(name)
            last_box = snapshots[-1].get(identifier) or {}
            if identifier is None or identifier in ledger.loops or name in pulsing or (area(last_box) < 400 and not last_box.get("txt")) if last_box else True:
                continue
            for field, least in ((0, QA_JUMP), (1, QA_JUMP), (2, QA_JUMP), (3, QA_JUMP), (4, 0.5), (5, 0.2)):
                series = values[:, field]
                travel = series[-1] - series[0]
                if abs(travel) < least:
                    continue
                near = np.abs(series - series[-1]) <= 0.1 * abs(travel)
                reached = int(np.argmax(near)) if near.any() else None
                if reached is None or values[reached, 4] < 0.5:
                    continue  # (an arrival nobody saw: it was still transparent then)
                away = [slot for slot in range(reached + 1, len(series)) if (series[0] - series[-1]) * (series[slot] - series[-1]) > 0
                        and abs(series[slot] - series[-1]) >= 0.5 * abs(travel)]
                again = [slot for slot in range(away[0] + 1, len(series)) if near[slot]] if away else []
                if away and again:
                    place = snapshots[-1].get(identifier) or {}
                    who = label(built, identifier) or (qa_text(place["txt"], 24) if place.get("txt") else
                                                       f"the element at {place.get('x', 0):g},{place.get('y', 0):g} ({place.get('w', 0):g}x{place.get('h', 0):g})")
                    told.add(identifier)
                    items.append((4, when(reached), f"{who} played its change twice: it reached its end at {at(when(reached), fps)}, went back, "
                                                    f"and arrived again at {at(when(again[0]), fps)}"))
                    break

    # -- 5. content that jumped after it had been still and visible ------------------------------------------------------
    jumps = {}
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps, snapshots = built["clip"].fps, built["snapshots"]
        when = lambda slot: built["start"] + slot / fps
        still = max(3, round(0.05 * fps))
        jumped = {}
        # (every element told as changed, also the inner parts the tape sums up: what a late banner pushes down;
        # outer ones first, so that what moves with something that jumped is not told again)
        for identifier in sorted(built["elements"], key=lambda identifier: len(ledger.ancestors(identifier))):
            if identifier in ledger.loops or identifier in told:
                continue
            boxes = [shot.get(identifier) for shot in snapshots]
            if any(box is None or box.get("gone") for box in boxes):
                continue
            for field, key in ((0, "x"), (1, "y")):
                series = np.array([box[key] for box in boxes], dtype=float)
                for slot in range(still, len(series) - still + 1):
                    moved = series[slot] - series[slot - 1]
                    if abs(moved) < QA_JUMP or abs(moved) >= 0.8 * (width if field == 0 else height):
                        continue
                    if np.ptp(series[slot - still:slot]) > 0.5 or np.ptp(series[slot:slot + still]) > 0.5:
                        continue
                    if built["born"].get(identifier, 0) > slot - still or any((box.get("a") or 0) < 0.5 or not on_screen(box) for box in boxes[slot - still:slot]):
                        continue
                    if (when(slot) - action < 0.15 or abs(boxes[slot]["w"] - boxes[slot - 1]["w"]) >= 1 or abs(boxes[slot]["h"] - boxes[slot - 1]["h"]) >= 1
                            or boxes[slot].get("txt") != boxes[slot - 1].get("txt")):
                        continue  # (the action's own immediate response; or a box that changed size, as a new text does)
                    if any(stall["from"] < when(slot + still) and stall["to"] > when(slot - still) for stall in ledger.stalls):
                        continue  # (a value held through a gap in the frames is not seen to be still: a motion could hide in it)
                    group = (round(when(slot) * 100), field, round(moved))
                    if any(jumped.get(other) == group for other in ledger.ancestors(identifier) - {identifier}):
                        jumped[identifier] = group
                        break
                    jumped[identifier] = group
                    box = boxes[slot - 1]
                    jumps.setdefault(group, {"names": [], "moment": when(slot), "fps": fps, "moved": moved, "field": field})
                    jumps[group]["names"].append(label(built, identifier) or (qa_text(box["txt"], 20) if box.get("txt") else
                                                                              f"the box at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})"))
                    break
    for jump in jumps.values():
        names = [name for name in dict.fromkeys(jump["names"]) if name]
        who = ", ".join(names[:2]) + (f" and {len(names) - 2} more" if len(names) > 2 else "")
        way = ("right" if jump["moved"] > 0 else "left") if jump["field"] == 0 else ("down" if jump["moved"] > 0 else "up")
        items.append((5, jump["moment"], f"{who} jumped {way} by {abs(jump['moved']):.0f} pt at {ms(jump['moment'])} ms, "
                                         f"in one frame, after being still and visible"))

    # -- 6. content that arrived late ----------------------------------------------------------------------------------
    late = []
    gesture = ledger.gesture or {}
    lifted = gesture.get("up") if gesture.get("up") is not None and gesture["up"] - gesture["t"] >= 0.3 else None
    reference = max(action, lifted or action)  # (a long press is answered when it is held long enough or lifted)
    opening = None
    if untouched:
        # (timed from the driver's marker: only a first change long after it is late, and what came later is late
        # when it came long after that first change)
        if rendered and rendered[0][0] - action > QA_LATE_UNTOUCHED and in_front(action, rendered[0][0]):
            opening = f"the app's first change came only {ms(rendered[0][0])} ms after the driver's marker (no touch or key reached the app: that includes the driver's own delay)"
        reference = rendered[0][0] if rendered else action
    elif rendered and rendered[0][0] - reference > QA_LATE and not guessed and in_front(reference, rendered[0][0]):
        opening = f"the app's first change came only {ms(rendered[0][0])} ms after the action"
    # when each element came and moved (its place changed), for what arrives inside something still moving in
    moves = {}
    for tick in ledger.ticks:
        for layer in tick.get("new", []) if not tick.get("key") else ():
            moves.setdefault(layer["id"], []).append(tick["t"])
        for key, change in (tick.get("ch") or {}).items():
            if "x" in change or "y" in change:
                moves.setdefault(int(key), []).append(tick["t"])

    def moving_in(identifier, moment):
        """Whether it arrived inside something (or as part of something) that came or began to move within QA_LATE of
        the action and went on moving after it came: a sheet or a screen sliding in, whose content shows as it comes into
        view (moves 0.35 s or less apart, a debug build's gaps between frames, are one move). What comes once the move
        is over is late as ever (the tags of a post that arrive once its screen stands, pushing it a last time)."""
        for holder in sorted(ledger.ancestors(identifier)):
            times = [t for t in moves.get(holder, []) if t >= reference - 0.05]
            if not times or times[0] > reference + QA_LATE:
                continue
            end = times[0]
            for t in times[1:]:
                if t - end > 0.35:
                    break
                end = t
            if moment < end - 0.001:
                return True
        return False

    # a label of relative time ("now", "3 m", "2h", "5 days ago"): it ticks on its own
    relative_time = lambda text: bool(re.fullmatch(r"(just\s+)?now|\d+\s*(s|sec|secs|m|min|mins|h|hr|hrs|d|w|y|day|days|week|weeks)(\s+ago)?",
                                                   str(text or "").strip(), re.IGNORECASE))
    # what the step brought that the final screen shows, and when: (moment, texts and pictures), for QA_EMPTY
    brought = []
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        fps = built["clip"].fps
        when = lambda slot: built["start"] + slot / fps
        qa = built.get("qa", {})
        for arrival in qa.get("appears", []):
            moment = when(arrival["slot"])
            if arrival["id"] in told or not (arrival["texts"] or arrival["images"]):
                continue
            if moment - reference <= QA_LATE:
                if (moment >= action - 0.05 and visible_at_end(arrival["id"]) and not (arrival["slot"] >= 0 and (
                        scrolled_in(arrival["id"], base[index] + arrival["slot"]) or taken_over(arrival["id"], base[index] + arrival["slot"]) is not None))):
                    brought.append((moment, len(arrival["texts"]) + (arrival["images"] or 0)))
                continue
            if arrival["slot"] >= 0 and (scrolled_in(arrival["id"], base[index] + arrival["slot"]) or taken_over(arrival["id"], base[index] + arrival["slot"]) is not None):
                continue  # (it was there all along, out of view, and a scroll brought it in; or it took over what was shown)
            if moving_in(arrival["id"], moment):
                continue  # (it came into view with a sheet or a screen still sliding in)
            if arrival["texts"] and all(is_icon(text) for text in arrival["texts"]) and not visible_at_end(arrival["id"]):
                continue  # (an icon that another icon replaced on the spot: one icon changing, not content come late)
            # (what it said when it came, which may not be what it says at the end)
            shot = built["snapshots"][min(max(arrival["slot"], 0), len(built["snapshots"]) - 1)]
            then = [box["txt"] for other, box in sorted(shot.items(), key=lambda pair: (round(pair[1]["y"] / 10), pair[1]["x"]))
                    if box.get("txt") and arrival["id"] in ledger.ancestors(other) and on_screen(box)]
            said = then or arrival["texts"]
            what = qa_text(said[0], 24) if said else "a picture"
            late.append((moment, what, fps, len(arrival["texts"]) + (arrival["images"] or 0), list(said)))
        for identifier, (subject, changes) in qa.get("texts", {}).items():
            if identifier in retold or identifier in told:
                continue
            moment = when(changes[0][0])
            if typed and echo(changes[0][1], changes[0][2]):
                continue  # (the letters being typed, as the field shows them)
            # (only a text seen at the end, and not a clock of relative time ticking: "3 m" -> "4 m")
            if (moment - reference > QA_LATE and changes[0][2] and not relative_time(changes[0][2]) and visible_at_end(identifier)
                    and not moving_in(identifier, moment)):
                late.append((moment, qa_text(changes[0][2], 24), fps, 1, [changes[0][2]]))
            elif action - 0.05 <= moment <= reference + QA_LATE and changes[0][2] and not relative_time(changes[0][2]) and visible_at_end(identifier):
                brought.append((moment, 1))
        for identifier, name, loaded in qa.get("images", []):
            for slot, value in loaded[:1]:
                moment = when(slot)
                size = str(value).split("#")[0]
                if moment - reference > QA_LATE and identifier not in told and not moving_in(identifier, moment):
                    late.append((moment, f"a picture ({size} px{', in ' + qa_name(name) if qa_name(name) else ''})", fps, 1, []))
                elif action - 0.05 <= moment <= reference + QA_LATE and identifier not in told and visible_at_end(identifier):
                    brought.append((moment, 1))
    # (a picture or text that arrives inside something kept in an endless animation, such as a placeholder's
    # shimmer, is left out of the bursts with it: its own arrival is found here)
    endless = {decl["layer"] for decl in ledger.declared if decl.get("repeat", 0) < 0 or decl.get("repeat", 0) > 20}
    for identifier in sorted(ledger.loops - endless - told):
        layer = ledger.layers.get(identifier, {})
        box = final_state.get(identifier) or {}
        picture = str(box.get("img") or "").split("#")[0].split("x")
        if not ((len(picture) == 2 and all(part.isdigit() for part in picture) and min(map(int, picture)) >= 24) or box.get("txt")):
            continue
        spans = shown_spans(identifier)
        if not spans or spans[-1][1] is not None or any(begin <= action - 0.02 for begin, _ in spans) or not visible_at_end(identifier):
            continue
        moment = spans[0][0]
        if moment - reference > QA_LATE:
            late.append((moment, qa_text(box["txt"], 24) if box.get("txt") else f"a picture ({box['img'].split('#')[0]} px)", ledger.fps,
                         1, [box["txt"]] if box.get("txt") else []))
    # (what came after a spell in which the app was not in front came when the app was back: no measure of lateness)
    late = [entry for entry in late if in_front(reference, entry[0])]
    if late and not opening:
        # told only when it is what the step was about: the screen was still (mostly) empty QA_EMPTY after the action
        # (what came by then fills less than QA_EMPTY_SHARE of what the final screen shows of the step), or it is an
        # error; else it is a debug build loading what it shows (a picture, a count, a row), and the tape has it
        brought += [(moment, weight) for moment, _, _, weight, _ in late]
        missing = sum(weight for moment, weight in brought if moment - reference > QA_EMPTY)
        erroneous = any(QA_ERROR_TEXT.search(str(text)) for _, _, _, _, said in late for text in said)
        if missing < QA_EMPTY_SHARE * sum(weight for _, weight in brought) and not erroneous:
            late = []
    if (late or opening) and not waited:
        moments = {}
        for moment, what, fps, _, _ in sorted(late, key=lambda entry: entry[0]):
            moments.setdefault(round(moment * 20), []).append((moment, what, fps))
        told_late = []
        for group in moments.values():
            whats = list(dict.fromkeys(what for _, what, _ in group if not what.startswith("a picture")))
            pictures = sum(1 for _, what, _ in group if what.startswith("a picture"))
            whats += ["a picture" if pictures == 1 else f"{pictures} pictures"] if pictures else []
            told_late.append(", ".join(whats[:2]) + (f" and {len(whats) - 2} more" if len(whats) > 2 else "") + f" at {at(group[0][0], group[0][2])}")
        rest = "; ".join(told_late[:2]) + (f" (+{len(told_late) - 2} more times)" if len(told_late) > 2 else "")
        line = (opening + ("; content: " + rest if rest else "")) if opening else "content arrived late: " + rest
        if untouched and rest:
            line += f" (over {round(QA_LATE * 1000)} ms after the app's first change at {ms(reference)} ms; no touch or key reached the app)"
        items.append((6, min([entry[0] for entry in late] or [rendered[0][0]]), line))

    # -- 7. not settled when the final picture was taken -----------------------------------------------------------------
    end_of_recording = max(tick["t"] for tick in ledger.ticks)
    if keeps:
        keeps.sort(key=lambda keep: keep[0])
        begun, name, box = keeps[0]
        who = name if name else f"something at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})"
        more = f" (and {len(keeps) - 1} more)" if len(keeps) > 1 else ""
        items.append((7, begun, f"still moving at the end: {who}{more} kept animating without end from {ms(begun)} ms, so the final picture shows one moment of it"))
    swinging = []
    for index, (_, _, _, built, _, _) in enumerate(rendered):
        by_name = {name: identifier for identifier, name in built["names"].items()}
        for name, values in built.get("qa_looping", []):
            identifier = by_name.get(name)
            if identifier is None or identifier in told or not visible_at_end(identifier) or ledger.last_change.get(identifier, 0) < end_of_recording - 0.5:
                continue
            spread = np.ptp(values[len(values) // 2:, :6], axis=0) * np.array([1, 1, 1, 1, 100, 100])  # (the swing, not the way in)
            field = int(np.argmax(spread))
            if wide_turns(values[:, field], 0.5 * float(np.ptp(values[len(values) // 2:, field]))) < 3:
                continue  # (a pull one way and back once, then at rest: no swing, whatever small steps back it took)
            told.add(identifier)
            box = final_state[identifier]
            where = qa_name(name) or (qa_text(box["txt"], 24) if box.get("txt") else f"the element at {box['x']:g},{box['y']:g} ({box['w']:g}x{box['h']:g})")
            swinging.append((built["start"], where, f"{encoder.FIELDS[field]} by about {spread[field]:.0f} {'pt' if field < 4 else '%'}"))
    if swinging:
        begun, where, how = swinging[0]
        more = f" (and {len(swinging) - 1} more)" if len(swinging) > 1 else ""
        items.append((7, begun, f"{where}{more} never settled: {'they keep' if more else 'it keeps'} moving back and forth ({how}) to the end of the recording"))
    last_burst = rendered[-1] if rendered else None
    captured = ledger.truth.get("t1") if isinstance(ledger.truth.get("t1"), (int, float)) else None
    def settled_by(built, moment):
        """Whether, from the given moment to the end of the burst, every element stayed within QA_SETTLED of how it
        ends: less than 1 pt in place, size or scroll, 0.02 in opacity or visible share, 0.01 in scale, and nothing
        else changed at all (a spring still wobbling by a fraction of a point). Only a change the recorder saw after
        that moment says it was not: where it did not follow the screen past it, nothing is known, and nothing is told."""
        snapshots, fps = built["snapshots"], built["clip"].fps
        slot = math.floor((moment - built["start"]) * fps)
        if slot < 0:
            return False  # (the whole burst came after that moment)
        final = snapshots[-1]
        for shot in snapshots[slot:-1]:
            for identifier in sorted(set(shot) | set(final)):
                one, other = shot.get(identifier), final.get(identifier)
                if one is None or other is None:
                    return False
                for key in sorted(set(one) | set(other)):
                    a, b = one.get(key), other.get(key)
                    if a == b:
                        continue
                    least = QA_SETTLED.get(key)
                    if least is None or not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or abs(a - b) >= least:
                        return False
        return True

    if (last_burst and captured is not None and last_burst[1] >= captured - 0.1 and found_bursts == len(rendered)
            and not settled_by(last_burst[3], captured)):
        # (the end of the capture is known only when the driver wrote it down)
        items.append((7, last_burst[1], f"the screen was still changing when the capture ended, {ms(captured)} ms after {since}: "
                                        f"the final picture may show a moment mid-change"))
    elif last_burst and last_burst[4]:
        items.append((7, last_burst[1], f"the screen kept changing for over {MAX_BURST_SECONDS:g} s without a pause"
                                        f"{' (and later again)' if found_bursts > len(rendered) else ''}: the final picture may show a moment mid-change"))

    # -- 8. the main thread ran no frame while something was still to be drawn ----------------------------------------
    if rendered:
        drawing_until = max(last for _, last, *_ in rendered)
        # (not while the app was not in front: a window that is not shown draws no frames, and the recorder notes the
        # gap when it comes back)
        gaps = sorted((stall for stall in ledger.stalls if stall["to"] > action and stall["from"] < drawing_until
                       and stall["to"] <= drawing_until + 0.05 and not away_during(stall["from"], stall["to"])), key=lambda stall: stall["from"])
        refresh = 1 / (ledger.fps or 60)

        def own_walk(stall):
            """The recorder's own share of a gap: it reads the tree from a frame callback, so at most one walk lies in a
            gap; the longest walk of the second its perf record covers (the first record written at or after the gap began)."""
            record = next((record for record in sorted(ledger.perf, key=lambda record: record.get("t", 0))
                           if isinstance(record.get("t"), (int, float)) and record["t"] >= stall["from"] - 0.001), None)
            walk = (record or {}).get("walk_ms_max")
            return min(stall["to"] - stall["from"], walk / 1000) if isinstance(walk, (int, float)) else 0.0

        # long gaps (QA_FREEZE / 2 or more) that follow each other with a frame or two between them are one spell: the
        # thread drew a frame now and then (shorter gaps, a frame or a few dropped, are not part of it)
        chains = []
        for stall in gaps:
            if stall["to"] - stall["from"] < QA_FREEZE / 2:
                continue
            if chains and stall["from"] - chains[-1][-1]["to"] <= 2 * refresh + 0.001:
                chains[-1].append(stall)
            else:
                chains.append([stall])
        # (a chain is told when one of its gaps, less the recorder's own walk in it, is still QA_FREEZE or more)
        long_enough = lambda stall: stall["to"] - stall["from"] - own_walk(stall) >= QA_FREEZE
        told_chains = [chain for chain in chains if any(long_enough(stall) for stall in chain)]
        # (and only one a user would feel: a gap of QA_FREEZE_TOLD or more, less the recorder's walk, or a spell of
        # back-to-back gaps that long in which the thread drew a frame now and then)
        felt = lambda chain: (max(stall["to"] - stall["from"] - own_walk(stall) for stall in chain) >= QA_FREEZE_TOLD
                              or (len(chain) > 1 and chain[-1]["to"] - chain[0]["from"] >= QA_FREEZE_TOLD))
        told_chains = [chain for chain in told_chains if felt(chain)]
        if told_chains:
            gap_ms = lambda stall: round((stall["to"] - stall["from"]) * 1000)
            # (a chain that ended before the app's first change came before anything changed: the answer was held up)
            early = [chain[-1]["to"] <= rendered[0][0] + 0.001 for chain in told_chains]

            def spell(chain, first):
                begin = ms(max(chain[0]["from"], action))
                if len(chain) == 1:
                    said = f"for {gap_ms(chain[0])} ms from {begin} ms"
                else:
                    shown = [gap_ms(stall) for stall in chain]
                    said = (f"{len(chain) - 1} frame{'s' if len(chain) > 2 else ''} in {(chain[-1]['to'] - chain[0]['from']):.1f} s from {begin} ms "
                            f"(gaps of {', '.join(map(str, shown[:5]))}{' ...' if len(shown) > 5 else ''} ms)")
                return said + (" (before its first change)" if first and not all(early) else "")
            when_ = " before the app's first change" if all(early) else "" if any(early) else " while the app was still changing"
            if len(told_chains) == 1 and len(told_chains[0]) > 1:
                line = f"the main thread drew only {spell(told_chains[0], early[0])}{when_}"
            elif len(told_chains) == 1:
                line = f"the main thread ran no frame {spell(told_chains[0], early[0])}{when_}"
            else:
                spells = ", ".join((spell(chain, first) if len(chain) == 1 else "drew only " + spell(chain, first))
                                   for chain, first in zip(told_chains[:3], early))
                more = f" (+{len(told_chains) - 3} more)" if len(told_chains) > 3 else ""
                line = f"the main thread ran no frame {len(told_chains)} times{when_}: {spells}{more}"
            items.append((8, told_chains[0][0]["from"], line))

    if not items:
        return ["nothing a screenshot would miss"]
    items.sort(key=lambda item: (item[0], item[1]))
    # at most two lines of one kind before every other kind has had its turn
    chosen, waiting = [], []
    for item in items:
        (chosen if sum(1 for other in chosen if other[0] == item[0]) < 2 else waiting).append(item)
    chosen = sorted((chosen + waiting)[:QA_LINES], key=lambda item: (item[0], item[1])) if len(chosen) < QA_LINES else chosen[:QA_LINES]
    return [qa_short(line, QA_WIDTH) for _, _, line in chosen]


USAGE = """usage: witness-tape <run dir>   (python3 tape.py <run dir>)
Writes <run dir>/tape.txt from the ledger recorded there (ledger.jsonl) and prints it; TAPE_QA=1: prints only the QA
summary. A run dir is one the witness made for a recorded action: <witness home>/runs/<YYYYmmdd-HHMMSS>-<verb>/."""

if __name__ == "__main__" and (len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help")):
    asked = sys.argv[1:] in (["-h"], ["--help"])
    print(USAGE, file=sys.stdout if asked else sys.stderr)
    sys.exit(0 if asked else 2)
if __name__ == "__main__" and not Path(sys.argv[1]).is_dir():
    print(f"witness-tape: {sys.argv[1]} is not a folder (a run dir)\n{USAGE}", file=sys.stderr)
    sys.exit(2)
if __name__ == "__main__" and os.environ.get("TAPE_QA") == "1":
    # The QA summary: the tape is written as always; only the summary is printed (see qa_summary).
    run = Path(sys.argv[1])
    try:
        text, extra = render(run)
    except (Exception, SystemExit) as error:
        said = str(error).replace(f"{run / 'ledger.jsonl'}: ", "").replace(str(run), "the run") or type(error).__name__
        print(qa_short(f"recording unusable: {said}", QA_WIDTH))
        sys.exit(1)
    if os.environ.get("TAPE_BRIEF") != "1":
        (run / "tape.txt").write_text(text)
    if extra.get("qa"):  # (None when the summary failed: then nothing is printed, and the tape stands)
        print("\n".join(extra["qa"]))
elif __name__ == "__main__":
    run = Path(sys.argv[1])
    text, _ = render(run)
    if os.environ.get("TAPE_BRIEF") != "1":
        (run / "tape.txt").write_text(text)
    print(text, end="")
    print(f"[{len(text)} chars, ~{len(text) / 3.5:.0f} tokens]")
