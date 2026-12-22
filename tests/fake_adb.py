"""A fake adb for tests/test_witness.py (no phone): answers what session.py and the witness ask.

The fake phone is the folder FAKE_PHONE (see fake_device.py). <package>/nodebug makes run-as refuse the package.
screencap writes tests/fixtures/screen.png (-p: as a PNG, else raw; FAKE_SCREENCAP_FAIL=1: fails). am attach-agent "loads" the recorder: <package>/attached holds the pid, and the ledger starts as
tests/fixtures/ledger.jsonl. The marker (am broadcast lab.motion.ACTION) makes the recorder write a keyframe and the
action event (FAKE_NO_MARKER=1: nothing, as a recorder that stopped; FAKE_RECORDER_ERROR=1: also a recorder_error).
date: the phone's time, a little after the last line of the ledger (as a running recorder's clock would be).
Every call is logged to FAKE_PHONE/adb.log. FAKE_ADB_FAIL=<word>: any call containing that word fails as a lost
device would. FAKE_ADB_SLEEP=<word>:<seconds>[,...]: any call containing that word first sleeps (a phone on a half-open
connection). FAKE_POWER: the screen's state (see dumpsys power below). FAKE_IME: the keyboard and the field it types
into ("shown", "shown:0x81": with that input type; default: hidden, no field).
One argument longer than ARG_LIMIT bytes fails as on Android ("Argument list too long"): adb's own (the phone's sh -c
gets the command as one argument), a phone command's in a script, and printf's (a program on Android, not a built-in).
A shell script (a command with ; | or $) runs in the Mac's own sh, with the phone's commands (pidof, run-as,
dumpsys, am, date, ...) answered by this fake: each is logged as a call of its own, ["shell", <its words>...].
version and devices (FAKE_DEVICES: "<serial>[:<state>],..."; default emulator-5554, ready) answer as adb's own;
pm path <package>: installed when the fake phone has its folder; getprop: FAKE_SDK (default 34), FAKE_ABI.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

phone = Path(os.environ["FAKE_PHONE"])
FIXTURE = Path(__file__).parent / "fixtures/ledger.jsonl"
# (Linux's MAX_ARG_STRLEN: one argument of a program the phone runs)
ARG_LIMIT = 131072
TOO_LONG = "Argument list too long"
PHONE_COMMANDS = ("pidof", "run-as", "dumpsys", "am", "date", "getprop", "input", "screencap")
args = sys.argv[1:]
inner = args[:1] == ["--inner"]  # (a phone command inside a script)
if inner:
    args = ["shell"] + args[1:]
if args[:1] == ["-s"]:
    args = args[2:]
with open(phone / "adb.log", "a") as log:
    log.write(json.dumps(args) + "\n")
if any(len(arg.encode()) > ARG_LIMIT for arg in args):
    sys.stderr.write(f"/system/bin/sh: {args[1] if inner and len(args) > 1 else 'sh'}: {TOO_LONG}\n")
    sys.exit(126)
failing = os.environ.get("FAKE_ADB_FAIL")
if failing and failing in " ".join(args) and not inner:
    sys.exit("error: device offline")
for slow in filter(None, os.environ.get("FAKE_ADB_SLEEP", "").split(",")):
    word, _, seconds = slow.rpartition(":")
    if word in " ".join(args) and not inner:
        import time
        time.sleep(float(seconds))
mode, rest = args[0], [arg for arg in args[1:] if arg != "-T"]
if mode == "version" and not inner:
    print("Android Debug Bridge version 1.0.41\nVersion 35.0.2-fake")
    sys.exit(0)
if mode == "devices" and not inner:
    print("List of devices attached")
    for entry in filter(None, os.environ.get("FAKE_DEVICES", "emulator-5554").split(",")):
        name, _, state = entry.partition(":")
        print(f"{name}\t{state or 'device'}")
    print()
    sys.exit(0)
command = rest if inner else shlex.split(" ".join(rest))
out = sys.stdout.buffer


def shims():
    """A folder of stand-ins for the phone's commands, for scripts run in the Mac's sh."""
    folder = phone / ".bin"
    if not (folder / "stat").exists():
        folder.mkdir(exist_ok=True)
        for name in PHONE_COMMANDS:
            (folder / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{Path(__file__).resolve()}" --inner {name} "$@"\n')
        # (toybox's stat -c %s: the size)
        (folder / "stat").write_text('#!/bin/sh\nfor last; do :; done\n[ -f "$last" ] || { echo "stat: $last: No such file" >&2; exit 1; }\n'
                                     'wc -c < "$last" | tr -d " "\n')
        for path in folder.iterdir():
            path.chmod(0o755)
    return folder


def script(text, cwd=None):
    """Runs a shell script as the phone's sh would."""
    env = dict(os.environ, PATH=f"{shims()}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    if "screencap" in text:
        env["FAKE_IN_SCREENCAP"] = "1"  # (date, in a screenshot's call: FAKE_SHOT_EARLIER below)
    sys.stdout.flush()
    # (printf is a program on Android (toybox), not the shell's own: one argument over ARG_LIMIT fails)
    limit = (f'printf() {{ for a do if [ ${{#a}} -gt {ARG_LIMIT} ]; then echo "/system/bin/sh: /system/bin/printf: {TOO_LONG}" >&2; '
             'return 126; fi; done; command printf "$@"; }\n')
    sys.exit(subprocess.run(["/bin/sh", "-c", limit + text], cwd=cwd, env=dict(env, LC_ALL="C")).returncode)


def ledger_state(path):
    """(the header, every element as the ledger leaves it, the last frame number, the last time written)"""
    header, state, frame, last = None, {}, 0, 0.0
    with open(path) as ledger:
        for line in ledger:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "hdr" in row:
                header = row["hdr"]
                continue
            stamp = row.get("t", next((value.get("t") for value in row.values() if isinstance(value, dict) and "t" in value), None))
            if isinstance(stamp, (int, float)):
                last = max(last, stamp)
            if "f" in row:
                frame = row["f"]
                if row.get("key"):
                    state = {}
                for layer in row.get("new", []):
                    state[layer["id"]] = dict(layer)
                for key, delta in row.get("ch", {}).items():
                    state.setdefault(int(key), {}).update(delta)
                for key in row.get("gone", []):
                    state.pop(key, None)
    return header, state, frame, last


def phone_now():
    """The recorder's time now and the phone's wall time: just after the last line of the newest ledger (at least 2 s
    after its start), else 2 s after the fixture's start."""
    ledgers = sorted(phone.glob("*/files/ledger.jsonl"), key=lambda path: path.stat().st_mtime)
    header, _, _, last = ledger_state(ledgers[-1] if ledgers else FIXTURE)
    now = max(header["t0"] + 2, last + 0.05)
    return now, header["wall"] + now - header["t0"]


def marker(app, what):
    """The recorder's answer to the marker: a keyframe (every element, "key": 1) and the action event."""
    root = phone / app
    path = root / "files/ledger.jsonl"
    if not (root / "attached").exists() or not path.exists() or os.environ.get("FAKE_NO_MARKER") == "1":
        return
    _, state, frame, _ = ledger_state(path)
    now, _ = phone_now()
    lines = [{"f": frame, "t": round(now - 0.03, 6), "key": 1, "new": list(state.values())},
             {"ev": {"what": what, "kind": "action", "t": round(now, 6)}}]
    if os.environ.get("FAKE_RECORDER_ERROR") == "1":
        lines.append({"ev": {"kind": "recorder_error", "t": round(now + 0.01, 6), "where": "sample", "error": "IllegalStateException: boom"}})
    with open(path, "a") as ledger:
        ledger.write("".join(json.dumps(line, separators=(",", ":")).replace("/", "\\/") + "\n" for line in lines))


def run_as(app, command):
    root = phone / app
    if (root / "nodebug").exists() or not root.exists():
        sys.stderr.write(f"run-as: package not debuggable: {app}\n")
        sys.exit(1)
    name, *rest = command
    path = lambda text: root / text  # noqa: E731
    if name == "id":
        print("10234")
    elif name == "stat":
        target = path(rest[-1])
        if not target.exists():
            sys.stderr.write(f"stat: '{rest[-1]}': No such file or directory\n")
            sys.exit(1)
        print(target.stat().st_size)
    elif name == "rm":
        path(rest[-1]).unlink(missing_ok=True)
    elif name in ("mkdir", "touch"):
        target = path(rest[-1])
        if name == "mkdir":
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.touch()
    elif name == "chmod":
        pass
    elif name == "head":
        with open(path(rest[-1]), "rb") as source:
            out.write(source.readline())
    elif name == "tail":
        start = int(rest[1].lstrip("+"))
        out.write(path(rest[-1]).read_bytes()[start - 1:])
    elif name == "cat":
        out.write(path(rest[-1]).read_bytes())
    elif name == "sh" and rest[:1] == ["-c"]:
        script(rest[1], cwd=root)
    elif name == "grep":
        pid = rest[-1].split("/")[2]
        attached = (root / "attached").read_text() if (root / "attached").exists() else ""
        print("1" if attached == pid else "0")
        sys.exit(0 if attached == pid else 1)
    else:
        sys.exit(f"fake adb: run-as {name} not known")


if mode in ("shell", "exec-out") and not inner and any(mark in " ".join(rest) for mark in (";", "|", "$")):
    script(" ".join(rest))
elif mode == "logcat":
    # (FAKE_LOGCAT: what logcat -d -v epoch has to say, lines separated by "|")
    print("\n".join(os.environ.get("FAKE_LOGCAT", "").split("|")))
elif command[0] == "pidof":
    pid = phone / command[-1] / "pid"
    if pid.exists():
        print(pid.read_text())
    else:
        sys.exit(1)
elif command[0] == "run-as":
    run_as(command[1], command[2:])
elif command[:2] == ["am", "attach-agent"]:
    pid = command[2]
    app = next(path.parent for path in phone.glob("*/pid") if path.read_text() == pid)
    (app / "attached").write_text(pid)
    (app / "files").mkdir(exist_ok=True)
    shutil.copy(FIXTURE, app / "files/ledger.jsonl")
elif command[:2] == ["am", "broadcast"]:
    if "lab.motion.ACTION" in command and "-p" in command:
        what = command[command.index("what") + 1] if "what" in command[:-1] else "marker"
        marker(command[command.index("-p") + 1], what)
    print("Broadcast completed: result=0")
elif command[0] == "screencap":
    # (the same picture as the fake launcher's screenshot; FAKE_SCREENCAP_FAIL=1: none, as a phone that refuses)
    if os.environ.get("FAKE_SCREENCAP_FAIL") == "1":
        sys.exit("screencap: failed")
    if "-p" in command:
        out.write((Path(__file__).parent / "fixtures/screen.png").read_bytes())
        if (phone / "screen-text").exists():
            out.write((phone / "screen-text").read_bytes())  # (fake_device.py's FAKE_SHOW: the screen shows it)
    else:
        # (the raw form: width, height, format 1 (RGBA_8888), colour space, then the pixels)
        from PIL import Image
        image = Image.open(Path(__file__).parent / "fixtures/screen.png").convert("RGBA")
        out.write(b"".join(n.to_bytes(4, "little") for n in (*image.size, 1, 0)) + image.tobytes())
elif command[0] == "getprop":
    if "ro.build.version.sdk" in command:
        print(os.environ.get("FAKE_SDK", "34"))
    else:
        print(os.environ.get("FAKE_ABI", "arm64-v8a,armeabi-v7a,armeabi"))
elif command[:2] == ["pm", "path"]:
    if not (phone / command[2]).is_dir():
        sys.exit(1)
    print(f"package:/data/app/~~fake/{command[2]}-1/base.apk")
elif command[0] == "date":
    # (FAKE_SHOT_EARLIER=<seconds>: a screenshot's call says a time that much earlier, as a picture taken before a slow check)
    # (FAKE_SLEPT=<seconds>: the phone slept that long since the recorder started: its wall clock is that far ahead of
    # the recorder's, which stops in sleep)
    earlier = float(os.environ.get("FAKE_SHOT_EARLIER", "0")) if os.environ.get("FAKE_IN_SCREENCAP") else 0.0
    print(f"{phone_now()[1] - earlier + float(os.environ.get('FAKE_SLEPT', '0')):.6f}")
elif command[:2] == ["dumpsys", "power"]:
    # FAKE_POWER: on (default), dozing (until a KEYCODE_WAKEUP), dim (a 30 s timeout running out), battery (on, 30 s)
    power = os.environ.get("FAKE_POWER", "on")
    if power == "dozing" and not (phone / "woken").exists():
        print("  mWakefulness=Dozing\n  mStayOn=false\n  mScreenOffTimeoutSetting=30000\nDisplay Power: state=DOZE_SUSPEND")
    elif power in ("dozing", "dim", "battery"):
        summary = "0x2" if power == "dim" else "0x1"
        print(f"  mWakefulness=Awake\n  mUserActivitySummary={summary}\n  mStayOn=false\n  mScreenOffTimeoutSetting=30000\nDisplay Power: state=ON")
    else:
        print("Display Power: state=ON")
elif command[:3] == ["input", "keyevent", "KEYCODE_WAKEUP"]:
    (phone / "woken").touch()
elif command[:2] == ["dumpsys", "input_method"]:
    ime = os.environ.get("FAKE_IME", "")
    print(f"  mInputShown={'true' if ime.startswith('shown') else 'false'}")
    if ":" in ime:
        print(f"  curEditorInfo:\n    inputType={ime.split(':', 1)[1]} imeOptions=0x6 privateImeOptions=null")
    print("  history:\n    inputType=0x81 imeOptions=0x6\n    inputType=0x0 imeOptions=0x0")  # (earlier fields: not the one edited)
elif command[:2] == ["dumpsys", "window"]:
    focus = (phone / "focus").read_text() if (phone / "focus").exists() else os.environ.get("FAKE_FOCUS", "com.example.app/com.example.app.Main")
    if command[2:3] == ["windows"] and focus != "none" and os.environ.get("FAKE_FOCUS_PACKAGE"):
        # (the focused window's entry, as AOSP's WindowState dump writes it; FAKE_FOCUS_PACKAGE: the package that owns it)
        print("WINDOW MANAGER WINDOWS (dumpsys window windows)\n  Window #0 Window{9c0d u0 StatusBar}:\n    mDisplayId=0 mSession=Session{77 900:1000}\n"
              "    mOwnerUid=10050 showForAllUsers=true package=com.android.systemui appop=NONE\n"
              "  Window #1 Window{1a2b u0 " + focus + "}:\n    mDisplayId=0 rootTaskId=7 mSession=Session{8c1f 4000:u0a345} mClient=android.os.BinderProxy@9e2\n"
              "    mOwnerUid=10345 showForAllUsers=false package=" + os.environ["FAKE_FOCUS_PACKAGE"] + " appop=NONE")
    # (FAKE_FOCUS=none: no window has the focus)
    print("  mCurrentFocus=null" if focus == "none" else "  mCurrentFocus=Window{1a2b u0 " + focus + "}")
elif command[0] in ("dumpsys", "input"):
    pass
else:
    sys.exit(f"fake adb: {' '.join(command)} not known")
