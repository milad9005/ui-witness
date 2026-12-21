"""The motion encoder tape.py writes its "Motion" rows with: the threshold-tape and its cohort form.

Each element's track (x, y, w, h, opacity, scale, z, content per frame) is split into phases; a phase is written as
one row: its frames, the fields that moved, their end values and the frames at which 25 %, 50 % and 75 % of the
travel was reached (the "gates"). Elements whose rows share one structure are written once as a cohort, with the
values that differ between them as a + d*k formulas, holes or overrides (see legend()).

This is the part of the lab's benchmark encoders (benchmark/round2/symbolic/build.py and
benchmark/round3/build.py) that tape.py uses, moved here unchanged in what it writes: the tape mode only, without
the noisy-observation fitter, the knot form or the benchmark's own scoring.
"""
from __future__ import annotations

import dataclasses
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

FIELDS = "xywhasz"
EPS = 1e-8
MEANINGFUL = (1, 1, 1, 1, 0.01, 0.01)
CURVES = {
    "linear": lambda u: u,
    "ease-out": lambda u: 1 - (1 - u)**3,
    "ease-in": lambda u: u**3,
    "ease-in-out": lambda u: np.where(u < .5, 4*u**3, 1 - 4*(1-u)**3),
}
CREEP = None  # a caller may set, per field, the largest travel in 7 frames that still counts as creeping


@dataclass
class Clip:
    fps: int
    size: tuple[int, int]
    frames: np.ndarray
    tracks: dict[str, np.ndarray]
    missing: int | None = None


@dataclass
class Phase:
    field: int
    start: int
    end: int
    initial: float
    final: float
    midpoint: float
    shape: str
    percent: int
    hits: tuple[int, ...]
    turns: tuple[tuple[int, float], ...]
    jump: tuple[float, int, float] | None
    samples: tuple[tuple[int, float], ...]


# =============================================================================
# Phases of one field's track
# =============================================================================

def split_phases(values, creep=0):
    sizes = np.abs(np.diff(values))
    steps = sizes > EPS
    active = np.flatnonzero(steps)
    if not len(active):
        return []
    broad = np.ptp(values) / 4

    def creeping(a, b):
        """The pause lies inside a slow creep (a value moving a pixel at a time, with rests
        between the steps): slow for 7 frames on either side of it. Such a pause ends no phase."""
        return creep and sizes[max(0, a - 7):a].sum() <= creep and sizes[b:b + 7].sum() <= creep

    gaps = ((a + 1, b) for a, b in zip(active, active[1:]) if b - a >= 7)
    stops = [(a, b) for a, b in gaps
             if abs(values[a] - values[0]) >= broad and abs(values[b] - values[-1]) >= broad and not creeping(a, b)]
    return list(zip([active[0], *(b for _, b in stops)], [*(a for a, _ in stops), active[-1]+1]))


def turning_points(values, field):
    sign = np.sign(np.diff(values))
    changes = np.flatnonzero(np.abs(np.diff(values)) > EPS)
    candidates = [(a+1) for a, b in zip(changes, changes[1:]) if sign[a] != sign[b]]
    floor = MEANINGFUL[field]
    turns = []
    for index, point in enumerate(candidates):
        prev = candidates[index-1] if index else 0
        after = candidates[index+1] if index+1 < len(candidates) else len(values)-1
        if min(abs(values[point]-values[prev]), abs(values[point]-values[after])) >= floor:
            turns.append(point)
    return turns


def classify(frames, progress, turns, initial, final):
    if any((value - final) * (final - initial) > 0 for _, value in turns):
        return "spring-like"
    time = (frames - frames[0]) / (frames[-1] - frames[0])
    residuals = {label: float(np.sqrt(np.mean((progress - curve(time))**2)))
                 for label, curve in CURVES.items()}
    winner = min(residuals, key=residuals.get)
    return winner if residuals[winner] <= .09 and not turns else "irregular"


def describe_phase(field, frames, values):
    initial, final = float(values[0]), float(values[-1])
    start, end = int(frames[0]), int(frames[-1])
    turns = tuple((int(frames[i]), float(values[i])) for i in turning_points(values, field))
    mid = float(np.interp((start+end)/2, frames, values))
    # For equal endpoints the relative thresholds are undefined.
    signed_range = final - initial
    progress = ((values - initial) / signed_range if abs(signed_range) > EPS
                else np.zeros(len(values)))
    hits = tuple(int(frames[np.flatnonzero(progress >= level - EPS)[0]])
                 for level in (.25, .50, .75)) if abs(signed_range) > EPS else ()
    percent = round(100 * (mid - initial) / signed_range) if abs(signed_range) > EPS else 0
    shape = classify(frames, progress, turns, initial, final)
    jump = None
    if len(values) >= 5:
        steps = np.abs(np.diff(values))
        if steps[-1] >= max(MEANINGFUL[field], .018 * abs(signed_range),
                            3 * max(steps[-4:-1])):
            jump = (float(values[-2]), int(frames[-2]), float(values[-1] - values[-2]))
    samples = tuple((int(frame), float(value)) for frame, value in zip(frames, values))
    return Phase(field, start, end, initial, final, mid, shape, percent, hits, turns, jump, samples)


def get_phases(clip, track):
    """The track's first state and its phases (x, y, w, h, opacity, scale), in order of start, end and field."""
    phases = []
    initial = track[0].copy()
    for field in range(6):
        values = track[:, field]
        for first, last in split_phases(values, CREEP[field] if CREEP else 0):
            phases.append(describe_phase(field, clip.frames[first:last+1], values[first:last+1]))
    return initial, sorted(phases, key=lambda p: (p.start, p.end, p.field))


# =============================================================================
# Values and whole-clip lines
# =============================================================================

def num(value, digits=1):
    rounded = round(float(value), digits)
    return f"{rounded:g}" if rounded else "0"


def field_value(field, value):
    multiplier = 100 if field in (4, 5) else 1
    return num(multiplier * value)


def baseline(initial, size):
    if np.max(np.abs(initial[:4] - [0, 0, *size])) <= EPS:
        pieces = ["screen"]
    else:
        pieces = [field_value(i, val) for i, val in enumerate(initial[:4])]
    for field, val, default in zip(range(4, 8), initial[4:], (1, 1, 0, 0)):
        if abs(val-default) > EPS:
            key = FIELDS[field] if field < 7 else "content"
            pieces.append(f"{key}={field_value(field, val)}")
    return " ".join(pieces)


def runs(flags):
    indices = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return zip(indices[::2], indices[1::2])


def repeats(clip):
    if clip.missing is not None:
        return []
    values = np.column_stack(list(clip.tracks.values()))
    steps = np.abs(np.diff(values, axis=0))
    still = (steps <= EPS).all(axis=1)
    result = []
    for first, stop in runs(still):
        if stop-first < 2 or not (first and stop < len(steps)):
            continue
        moved = np.minimum(steps[first-1], steps[stop])
        significant = np.tile([2, 2, 2, 2, .035, .035, 1, 1], len(clip.tracks))
        if not (moved >= significant).any():
            continue
        state = []
        for offset, name in enumerate(clip.tracks):
            for field in range(6):
                col = offset*8 + field
                if moved[col] >= significant[col]:
                    state.append(f"{name}.{FIELDS[field]}={field_value(field, values[first, col])}")
        begin, end, reference = clip.frames[first+1], clip.frames[stop], clip.frames[first]
        result.append(f"Repeat {begin}-{end}={reference} " + " ".join(state))
    return result


def group_by(phases, key):
    groups = defaultdict(list)
    for phase in phases:
        groups[key(phase)].append(phase)
    return groups.values()


# =============================================================================
# Records: one per element, built from its phases
# =============================================================================

@dataclass
class Row:
    start: int
    end: int
    fields: str
    ends: list
    shape: tuple            # absolute gate frames
    extras: list            # [(field, turns, jump)]
    phases: list
    net: bool = True        # False: initial and final values coincide


@dataclass
class Record:
    name: str
    initial: np.ndarray
    rows: list
    events: list = dataclasses.field(default_factory=list)   # (key, value, begin, end)


def element_events(clip, values):
    """The element's z and content changes."""
    out = []
    for column, key in ((6, "z"), (7, "content")):
        changes = np.r_[0, np.flatnonzero(np.diff(values[:, column])) + 1, len(values)]
        for start, stop in zip(changes[1:-1], changes[2:]):
            if num(values[start, column]) == num(values[0, column]):
                continue
            out.append((key, num(values[start, column]), int(clip.frames[start]),
                        int(clip.frames[stop - 1])))
    return out


def tape_rows(phases):
    rows = []
    for group in group_by(phases, lambda p: (p.start, p.end, p.hits)):
        p = group[0]
        rows.append(Row(p.start, p.end, "".join(FIELDS[q.field] for q in group),
                        [q.final for q in group], tuple(p.hits),
                        [(q.field, q.turns, q.jump) for q in group], group, bool(p.hits)))
    return rows


def records(clip):
    out = []
    for name, track in clip.tracks.items():
        initial, phases = get_phases(clip, track)
        out.append(Record(name, initial, tape_rows(phases), element_events(clip, track)))
    return out


# =============================================================================
# Formatting helpers
# =============================================================================

def fv(field_index, value):
    return field_value(field_index, value)


def shape_text(row, relative_to=None):
    base = 0 if relative_to is None else relative_to
    sign = (lambda f: f"+{f - base}") if relative_to is not None else (lambda f: str(f))
    return " ".join(sign(f) for f in row.shape) or "-"


def extra_texts(row, relative=False):
    """Turns and final steps. Relative form: frame offset, value minus end."""
    out = []
    for fi, turns, jump in row.extras:
        final = row.ends[row.fields.index(FIELDS[fi])]
        if turns:
            if relative:
                body = " ".join(f"+{f - row.start}:{signed(fv(fi, v - final))}" for f, v in turns)
            else:
                body = " ".join(f"{f}:{fv(fi, v)}" for f, v in turns)
            out.append(f"{FIELDS[fi]} turns {body}")
        if jump:
            before, frame, delta = jump
            if relative:
                out.append(f"{FIELDS[fi]} step +{frame - row.start}:{signed(fv(fi, before - final))} "
                           f"delta {fv(fi, delta)}")
            else:
                out.append(f"{FIELDS[fi]} step {frame}:{fv(fi, before)} delta {fv(fi, delta)}")
    return out


def signed(text):
    return text if text.startswith("-") else "+" + text


def state_text(rec, size):
    return f"{rec.name}: {baseline(rec.initial, size)}"


def singleton(rec, size):
    lines = [state_text(rec, size)]
    for row in rec.rows:
        ends = " ".join(fv(FIELDS.index(c), v) for c, v in zip(row.fields, row.ends))
        lines.append(f" {row.start}-{row.end} {row.fields} {ends} / {shape_text(row)}")
        lines += [" " + t for t in extra_texts(row)]
    return lines


def event_line(name, ev):
    key, value, begin, end = ev
    return f"{name} {key}={value} @{begin if begin == end else f'{begin}-{end}'}"


# =============================================================================
# Cohorts: factor shared timing and structure across many elements
# =============================================================================

def structure(rec):
    return (tuple((r.fields, r.net, tuple((fi, len(t), j is not None) for fi, t, j in r.extras))
                  for r in rec.rows),
            tuple(ev[0] for ev in rec.events))


def ap_text(a, d, kind):
    fmt = (lambda v: str(int(round(v)))) if kind == "f" else (lambda v: num(v))
    if abs(d) < 1e-9:
        return fmt(a)
    return f"{fmt(a)}{'+' if d > 0 else '-'}{fmt(abs(d))}k"


def resolve(texts, numbers, kind):
    """Return (template text, holes:set(index), overrides:{index: text}) for one column.

    const: all members print the same text. ap: value = a + d*k for every member.
    majority: const or ap for >= 75 % of members (n >= 4); the rest are labelled overrides.
    hole: every member supplies its own value.
    """
    n = len(texts)
    if len(set(texts)) == 1:
        return texts[0], False, {}
    best = None
    if numbers is not None:
        vals = np.array(numbers, float)
        tol = .51 if kind == "f" else .051
        for i in range(n):
            for j in range(i + 1, n):
                d = (vals[j] - vals[i]) / (j - i)
                a = vals[i] - d * i
                if kind != "f":
                    d = round(d, 1)
                    a = round(a, 1)
                else:
                    # a frame formula is printed in whole frames, so it has to hold in whole frames:
                    # a fractional step that rounds well for most members puts the others a frame off
                    d, a, tol = round(d), round(a), .01
                fit = np.abs(a + d * np.arange(n) - vals) <= tol
                if best is None or fit.sum() > best[0].sum():
                    best = (fit, a, d)
        fit, a, d = best
        if fit.all():
            return ap_text(a, d, kind), False, {}
    common, count = Counter(texts).most_common(1)[0]
    candidates = [(count, common, [t == common for t in texts])]
    if best is not None:
        candidates.append((int(best[0].sum()), ap_text(best[1], best[2], kind), list(best[0])))
    # Labelled overrides for the misfits, or a hole every member fills: whichever is shorter.
    hole_cost = sum(len(t) + (3 if kind == "c" else 1) for t in texts)
    options = []
    for count, text, fit in candidates:
        if count >= 2 and count * 2 > n:
            cost = len(text) + sum(len(label_hint) + len(texts[k]) + 2
                                   for k in range(n) if not fit[k] for label_hint in ["label"])
            options.append((cost, text, fit))
    if options:
        cost, text, fit = min(options, key=lambda o: o[0])
        if cost < hole_cost:
            return text, False, {k: texts[k] for k in range(n) if not fit[k]}
    return "?", True, {}


def name_range(names):
    """Comma list in member order; runs like Row 01, Row 02, ... Row 30 collapse to Row 01..30."""
    items, i = [], 0
    while i < len(names):
        m = re.match(r"^(.*?)(\d+|[A-Z])$", names[i])
        j = i
        if m:
            prefix, key = m.group(1), m.group(2)
            while j + 1 < len(names):
                nxt = re.match(r"^(.*?)(\d+|[A-Z])$", names[j + 1])
                cur = re.match(r"^(.*?)(\d+|[A-Z])$", names[j]).group(2)
                if not nxt or nxt.group(1) != prefix or nxt.group(2).isdigit() != key.isdigit():
                    break
                a, b = cur, nxt.group(2)
                if a.isdigit():
                    padded = a.startswith("0") or b.startswith("0")
                    if int(b) != int(a) + 1 or (padded and len(a) != len(b)):
                        break
                elif ord(b) != ord(a) + 1:
                    break
                j += 1
        if j - i >= 2:
            last = re.match(r"^(.*?)(\d+|[A-Z])$", names[j]).group(2)
            items.append(f"{names[i]}..{last}")
        else:
            items += names[i:j + 1]
        i = j + 1
    return ", ".join(items)


def cohort_lines(members, size):
    """Template rows with const / a+dk / ? columns, then member rows for holes and overrides."""
    n = len(members)
    columns = []  # (label, texts, numbers, kind, slot)

    def add(label, texts, numbers, kind, slot):
        columns.append((label, texts, numbers, kind, slot))

    screen = all(np.max(np.abs(m.initial[:4] - [0, 0, *size])) <= EPS for m in members)
    if screen:
        add("screen", ["screen"] * n, None, "g", ("state", "geom"))
    else:
        for fi in range(4):
            add(FIELDS[fi], [fv(fi, m.initial[fi]) for m in members],
                [float(fv(fi, m.initial[fi])) for m in members], "g", ("state", fi))
    for fi, key, default in ((4, "a", 1), (5, "s", 1), (6, "z", 0), (7, "content", 0)):
        vals = [m.initial[fi] for m in members]
        if all(abs(v - default) <= EPS for v in vals):
            continue
        texts = [fv(fi, v) if fi < 7 else num(v) for v in vals]
        add(key, texts, [float(t) for t in texts], "g", ("state", fi))
    template_rows = members[0].rows
    for r, row in enumerate(template_rows):
        sfx = "" if r == 0 else str(r + 1)
        rows = [m.rows[r] for m in members]
        add("start" + sfx, [str(x.start) for x in rows], [x.start for x in rows], "f", ("row", r, "start"))
        add("end" + sfx, [str(x.end) for x in rows], [x.end for x in rows], "f", ("row", r, "end"))
        for j, c in enumerate(row.fields):
            fi = FIELDS.index(c)
            texts = [fv(fi, x.ends[j]) for x in rows]
            add(c + "end" + sfx, texts, [float(t) for t in texts], "g", ("row", r, "ends", j))
        add("shape" + sfx, [shape_text(x, x.start) for x in rows], None, "c", ("row", r, "shape"))
        for e in range(len(row.extras)):
            texts = [" ; ".join(extra_texts(Row(x.start, x.end, x.fields, x.ends, x.shape,
                                                [x.extras[e]], x.phases), True)) for x in rows]
            add("extra" + sfx + "." + str(e), texts, None, "c", ("row", r, "extra", e))
    for e, ev in enumerate(members[0].events):
        evs = [m.events[e] for m in members]
        add(f"ev{e + 1}", [v[1] for v in evs], [float(v[1]) for v in evs], "g", ("ev", e, "value"))
        add(f"ev{e + 1}from", [str(v[2]) for v in evs], [v[2] for v in evs], "f", ("ev", e, "begin"))
        add(f"ev{e + 1}to", [str(v[3]) for v in evs], [v[3] for v in evs], "f", ("ev", e, "end"))

    resolved = {}
    hole_order, overrides = [], [dict() for _ in range(n)]
    for label, texts, numbers, kind, slot in columns:
        text, hole, ov = resolve(texts, numbers, kind)
        resolved[slot] = "(?)" if hole and kind == "c" else text
        if hole:
            hole_order.append((label, texts, kind))
        for k, t in ov.items():
            overrides[k][label] = t

    names = [m.name for m in members]
    label = name_range(names)
    if bool(hole_order) and len(label) > 12:
        label = f"{n} members"  # every member has its own line, in order
    state = resolved[("state", "geom")] if screen else " ".join(resolved[("state", fi)] for fi in range(4))
    for fi, key in ((4, "a"), (5, "s"), (6, "z"), (7, "content")):
        if ("state", fi) in resolved:
            state += f" {key}={resolved[('state', fi)]}"
    lines = [f"[{label}] k=0..{n - 1}: {state}"]
    for r, row in enumerate(template_rows):
        ends = " ".join(resolved[("row", r, "ends", j)] for j in range(len(row.fields)))
        lines.append(f" {resolved[('row', r, 'start')]}..{resolved[('row', r, 'end')]} {row.fields} "
                     f"{ends} / {resolved[('row', r, 'shape')]}")
        for e in range(len(row.extras)):
            text = resolved[("row", r, "extra", e)]
            if text:
                lines.append(" " + text)
    for e, ev in enumerate(members[0].events):
        lines.append(f" {ev[0]}={resolved[('ev', e, 'value')]} @{resolved[('ev', e, 'begin')]}.."
                     f"{resolved[('ev', e, 'end')]}")
    for k, m in enumerate(members):
        parts = []
        for lab, texts, kind in hole_order:
            parts.append(f"({texts[k]})" if kind == "c" else texts[k])
        parts += [f"{lab}={val}" for lab, val in overrides[k].items()]
        if parts:
            lines.append(f" {m.name}: " + " ".join(parts))
    return lines


def compact_repeats(clip):
    """repeats(), with the per-element state list dropped when it names > 4 fields."""
    out = []
    for line in repeats(clip):
        rest = line.split(" ", 2)
        entries = re.findall(r"\S+\.[xywhas]=\S+", line)
        if len(entries) > 4:
            moving = len({e.split(".")[0] for e in entries})
            out.append(f"{rest[0]} {rest[1]} (all tracked states; {moving} elements were moving)")
        else:
            out.append(line)
    return out


def encode_cohort(clip):
    """The clip's motion as tape text: element lines (or cohorts), then z/content events, then repeats."""
    recs = records(clip)
    groups = {}
    for rec in recs:
        groups.setdefault(structure(rec), []).append(rec)
    emitted, body = set(), []
    for rec in recs:
        if rec.name in emitted:
            continue
        group = groups[structure(rec)]
        lines = None
        if len(group) >= 3:
            single = [line for m in group for line in singleton(m, clip.size)]
            single += [event_line(m.name, ev) for m in group for ev in m.events]
            factored = cohort_lines(group, clip.size)
            if len("\n".join(factored)) < len("\n".join(single)):
                lines = factored
                emitted |= {m.name for m in group}
        if lines is None:
            lines = singleton(rec, clip.size)
            emitted.add(rec.name)
            tail = [event_line(rec.name, ev) for ev in rec.events]
            body.append((lines, tail))
        else:
            body.append((lines, []))
    text = [line for lines, _ in body for line in lines]
    text += [line for _, tail in body for line in tail]
    text += compact_repeats(clip)
    return "\n".join(text) + "\n"


# =============================================================================
# Legend
# =============================================================================

COMMON = """Frames are frame indices at the rate the header gives after "@" (ms = frame * 1000 / rate). No header is sent.
Each element line gives its initial state: x y width height in screen points, or screen =
the whole viewport. a is opacity percent, s is relative scale percent. Omitted a=100,
s=100, z=0, content=0. Higher z draws in front. Values hold outside listed changes.
An indented row belongs to the element above it. A range start-end moves after start and
reaches the listed end values at end. Field letters match the end values in order.
"Name key=V @A-B" lines are discrete z/content overrides, inclusive. "Repeat A-B=R" means all
tracked states repeat frame R over frames A through B inclusive. Without such lines no
z/content change or repeated pose was observed."""

TAPE_SHAPE = """After /, the first sampled frames through 25%, 50%, 75% of each field's start-to-end
displacement, shared by the fields on that row; progress counts toward the end value even
for decreasing values. "-" means initial and final values coincide. Even gates suggest
linear motion, early gates ease-out, late gates ease-in. "turns" are significant extrema
(frame:value) in order; alternating extrema indicate oscillation. "step F:V delta D" means
value V at frame F, then a sharp change of D."""

COHORT = """[Names] k=0..N-1 is a cohort sharing the indented rows below it; k is the member's
position in that list (Row 01..30 expands in order; "N members" = the member lines' order).
Cohort ranges are start..end. a+dk means a + d*k. ? is filled from the member's own line in
template order, (?) by a bracketed group. On a member line label=value overrides one value
(x y w h a s z content start end shape ev1 ev1from ev1to; xend, yend, ... = that field's end value
in the row; a digit after a label means a later row: start2, xend2 = second row; extra.0 / extra2.0 =
the first turn or step line under the first / second row, written out in full for that member).
Gates and knots are +frames after the member's start. Turns, steps and return-to-start knots
give +frames after start and values relative to that member's end value."""


def legend(cohort=True):
    """How to read encode_cohort's text; the cohort paragraph only for readers whose text has a cohort."""
    parts = [COMMON, TAPE_SHAPE]
    if cohort:
        parts.append(COHORT)
    return "\n\n".join(parts) + "\n"
