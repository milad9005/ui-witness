"""A fake agent-device launcher for tests/test_witness.py (no phone).

The fake phone is the folder FAKE_PHONE: <package>/pid is the app's running process, <package>/files/ledger.jsonl
its ledger. Every call is logged to FAKE_PHONE/device.log (one JSON list per line).
  open <package>       starts a new process of the package (a new pid; FAKE_IOS=1: only when it is not running, or
                       with --relaunch)
  screenshot <path>    writes tests/fixtures/screen.png there; FAKE_DRAW=<package>: the app draws meanwhile
                       (FAKE_DRAW_LINE: the ledger line it writes then, by default a frame)
  any other verb       prints "fake <verb>: ok" on stdout and "fake <verb>: note" on stderr
FAKE_SHOW=<package>:<text>: any other verb opens a screen that shows <text> (the app's recorder writes it into its
ledger, every picture taken while it is up holds it, and FAKE_PHONE/shown-at says when it opened); FAKE_SHOW=<package>:
the verb closes that screen again.
FAKE_STDOUT: what any other verb prints on stdout instead. FAKE_COMMANDS=<verb,...>: `help commands` prints a catalog of
those verbs (as agent-device's), else it is a verb like any other.
Exit code: FAKE_EXIT_<VERB> (e.g. FAKE_EXIT_PRESS=3), else 0. FAKE_SLEEP: seconds every command takes.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

phone = Path(os.environ["FAKE_PHONE"])
args = sys.argv[1:]
with open(phone / "device.log", "a") as log:
    log.write(json.dumps(args) + "\n")
verb = next((arg for arg in args if not arg.startswith("-")), "")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))


def show(spec):
    """(FAKE_SHOW) The screen with the text opens, or closes (no text)."""
    package, _, text = spec.partition(":")
    app = phone / package
    if text:
        (phone / "shown-at").write_text(repr(time.time()))
    ios = (app / "recorder").exists()
    path = Path((app / "recorder").read_text()) if ios else app / "files/ledger.jsonl"
    last = 0.0
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        for value in (row, *row.values()):
            # (fake_sim.py's recorder clock: its heartbeat's, which its markers come just after)
            if isinstance(value, dict) and isinstance(value.get("t"), (int, float)) and (not ios or "perf" in row):
                last = max(last, value["t"])
    if text:
        row = {"f": 950, "t": round(last + 0.01, 6), "new": [{"id": 950, "name": "android.widget.TextView", "parent": 5, "depth": 5, "x": 20,
                                                              "y": 420, "w": 320, "h": 40, "a": 1, "s": 1, "r": 0, "o": 5, "v": 1, "txt": text}]}
        (phone / "screen-text").write_text(text)
    else:
        row = {"f": 951, "t": round(last + 0.01, 6), "gone": [950]}
        (phone / "screen-text").unlink(missing_ok=True)
    with open(path, "a") as ledger:
        ledger.write(json.dumps(row, separators=(",", ":")) + "\n")


if args == ["help", "commands"] and os.environ.get("FAKE_COMMANDS"):
    print("fake-device 1.0 commands\n\nCommands:\n" + "".join(f"  {name:<20} does {name}\n" for name in os.environ["FAKE_COMMANDS"].split(","))
          + "\nGlobal Flags:\n  --json                JSON output")
elif verb == "open" and len(args) > 1 and os.environ.get("FAKE_IOS") == "1" and (phone / args[1] / "pid").exists() and "--relaunch" not in args:
    print(f"Opened: {args[1]}")  # (a simulator app that runs already is only brought to the front)
elif verb == "open" and len(args) > 1:
    app = phone / args[1]
    app.mkdir(exist_ok=True)
    (app / "recorder").unlink(missing_ok=True)  # (fake_sim.py: started without the recorder)
    counter = phone / "next-pid"
    pid = int(counter.read_text()) if counter.exists() else 4000
    counter.write_text(str(pid + 1))
    (app / "pid").write_text(str(pid))
    print(f"Opened: {args[1]}")
elif verb == "screenshot" and len(args) > 1:
    drawing = os.environ.get("FAKE_DRAW")
    if drawing:
        with open(phone / drawing / "files/ledger.jsonl", "a") as ledger:
            ledger.write(os.environ.get("FAKE_DRAW_LINE", '{"f":999,"t":0}') + "\n")
    shutil.copy(Path(__file__).parent / "fixtures/screen.png", args[1])
    if (phone / "screen-text").exists():
        with open(args[1], "ab") as picture:
            picture.write((phone / "screen-text").read_bytes())  # (after the PNG's end: still a picture)
    print(f"Saved screenshot: {args[1]}")
else:
    # an action that ends the app's turn in front: FAKE_CRASH=<package> (its process dies), FAKE_LEAVE=<window> (another
    # window takes the focus, fake_adb.py), FAKE_INACTIVE=<bundle> (fake_sim.py's app says "inactive" in its ledger);
    # FAKE_SECURE=<bundle>: a type or fill goes into a secure field of fake_sim.py's app (bullets in its ledger)
    if os.environ.get("FAKE_SHOW") is not None:
        show(os.environ["FAKE_SHOW"])
    if os.environ.get("FAKE_CRASH"):
        (phone / os.environ["FAKE_CRASH"] / "pid").unlink(missing_ok=True)
    if os.environ.get("FAKE_LEAVE"):
        (phone / "focus").write_text(os.environ["FAKE_LEAVE"])
    if os.environ.get("FAKE_SECURE") and verb in ("type", "fill"):
        # (fake_sim.py's app: the text went into a secure field, which the recorder writes as bullets)
        with open((phone / os.environ["FAKE_SECURE"] / "recorder").read_text(), "a") as ledger:
            ledger.write(json.dumps({"f": 900, "t": 411140.0, "ch": {"5": {"txt": "\u2022" * 8}}}, ensure_ascii=False, separators=(",", ":")) + "\n")
    if os.environ.get("FAKE_INACTIVE"):
        with open((phone / os.environ["FAKE_INACTIVE"] / "recorder").read_text(), "a") as ledger:
            ledger.write('{"ev":{"kind":"inactive","t":411140.0}}\n')
    # (type and fill say what they typed, as a driver may; FAKE_STDOUT: this on stdout instead, e.g. JSON)
    if os.environ.get("FAKE_STDOUT"):
        print(os.environ["FAKE_STDOUT"])
    else:
        print(f"fake {verb}: ok" + (f" typed {' '.join(args[2 if verb == 'fill' else 1:])}" if verb in ("type", "fill") else ""))
    print(f"fake {verb}: note", file=sys.stderr)
sys.exit(int(os.environ.get("FAKE_EXIT_" + verb.upper().replace("-", "_"), "0")))
