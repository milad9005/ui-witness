#!/usr/bin/env python3
"""Drives a real app with the recorder attached, one action at a time, and writes a tape per action.

  session.py android attach <package>
      Stage the recorder in a debuggable app that is already running and attach it (no source change).
  session.py ios launch <bundle id>
      Launch an app on the simulator with the recorder injected (no source change).
  session.py <android|ios> step <package or bundle id> <out dir> <agent-device arguments...>
      Take the "before" picture, mark the action, perform it through agent-device, wait for the
      screen to go quiet, take the settled picture, fetch the ledger and write <out dir>/tape.txt.
      With no agent-device arguments nothing is performed: the step records what happens by itself.

Environment: AGENT_DEVICE (the launcher bound to the device by device_open), ANDROID_SERIAL or UDID. adb is $ADB, else
platform-tools/adb under $ANDROID_HOME or $ANDROID_SDK_ROOT, else adb on PATH, else ~/Library/Android/sdk's (find_adb;
LAB_ADB, tests: before all of them). WITNESS_SERIALS: a file of the phones a step may use (unset: any; emulators always);
WITNESS_GATE: a command prefix asked `<prefix> --check` before a simulator step (exit 75: busy; unset: not asked).
Run as a script, the witness's config file (bin/witness.py: witness.conf) gives them defaults. bin/witness calls attach
and step from Python.
Every UI action and screenshot goes through agent-device; adb and simctl only stage files, attach,
launch with the injection variable, check the screen and the focused window, wake a screen that
went off (never an unlock), post the marker, and watch and fetch the ledger. (bin/witness takes
the step's own Android pictures with adb's screencap: the same pixels, sooner; see Screencap.)

Android, for speed (bin/witness): the checks are one adb call; the ledger is watched from the phone
during the wait (the recorder's once-a-second heartbeat is not motion); the tape is written while the
check picture is taken; and a step's settled picture serves as the next step's "before" while the
ledger shows the screen unchanged.

Android, keep-awake (a phone on battery that turns its screen off by itself, e.g. an older Android 10 phone after 30 s):
the check wakes a screen that is off or dozing (KEYCODE_WAKEUP; a lock screen then stops the step,
it is never unlocked), gives a dimmed screen a key the apps ignore (KEYCODE_UNKNOWN, which restarts
the timeout), and a step still waiting close to the timeout sends that key again (KeepAwake). No
setting is changed.

Checks (review of 2026-12-13): every call to the phone or the simulator has a timeout (TIMEOUT; on expiry the step
stops: "adb did not answer within N s"); a step is recorded only when its own marker reached the ledger, and the
recorder's own errors in its part are passed on (notices); the Android ledger is kept from HISTORY seconds before the
marker or from the "before" picture's own time (before.t), whichever is earlier; a settled picture is not reused when
the keyboard is up or a surface the recorder cannot see into is on the screen; what is typed into a password field is
hidden (HIDDEN) in the marker, action.txt and outcome.txt.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
DEVICE = os.environ.get("AGENT_DEVICE", "")
SERIAL = os.environ.get("ANDROID_SERIAL", "")
UDID = os.environ.get("UDID", "")
DEFAULT_ADB = "~/Library/Android/sdk/platform-tools/adb"


def find_adb(env=None):
    """(adb's path, where it was found): $LAB_ADB (tests), $ADB, platform-tools/adb under $ANDROID_HOME, then under
    $ANDROID_SDK_ROOT, adb on PATH, else Android Studio's default place on a Mac (which may not exist)."""
    env = os.environ if env is None else env
    for name in ("LAB_ADB", "ADB"):
        if env.get(name):
            return os.path.expanduser(env[name]), name
    for name in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if env.get(name):
            path = os.path.join(os.path.expanduser(env[name]), "platform-tools", "adb")
            if os.access(path, os.X_OK):
                return path, name
    found = shutil.which("adb", path=env.get("PATH", os.defpath))
    if found:
        return found, "PATH"
    return os.path.expanduser(DEFAULT_ADB), "default"


ADB = [find_adb()[0], "-s", SERIAL]
# WITNESS_SERIALS: a file naming the phones (adb serials) a step may use, emulators aside; unset: any device.
# WITNESS_GATE: a command prefix asked "<prefix> --check" before a simulator step (exit 75: the Mac is busy); unset: no
# check. (bin/witness sets both from its environment and config file: configure)
SERIALS = os.environ.get("WITNESS_SERIALS") or None
GATE = os.environ.get("WITNESS_GATE") or None


def configure(env):
    """The settings bin/witness resolved (its environment over its config file): adb, the serial allow-list, the gate."""
    global ADB, SERIALS, GATE
    ADB = [find_adb(env)[0], "-s", SERIAL]
    SERIALS = env.get("WITNESS_SERIALS") or None
    GATE = env.get("WITNESS_GATE") or None
QUIET_SECONDS, LONGEST_WAIT = 0.8, 6.0
# the screen counts as settled when two pictures 0.6 s apart differ by less than this (grey levels, on
# average); a screen that never stops moving (a live background) is taken after PIXEL_WAIT more seconds
PIXEL_STILL, PIXEL_WAIT, PIXEL_GAP = 1.5, 6.0, 0.6
# Android: the ledger's quiet counts only from this long after the action returned (the app has had time to answer
# an input the driver dispatched)
AFTER_ACTION = 0.4
# Android: the settled picture is asked for once the ledger has been quiet this long (a screenshot reads the screen
# a few tenths of a second after it is asked for), and kept only if the ledger stays quiet for QUIET_SECONDS in all
QUIET_EARLY = 0.3
# Android: the settled picture of one step serves as the "before" picture of the next for this long, when the
# ledger shows no motion in between and the app is still in front
REUSE_SECONDS = 60.0
# The recorder writes three kinds of line on a still screen too: its cost line once a second ("perf"), a note when
# the refresh rate changes ("rate"), and a record of refreshes the app missed ("stall"). They are not motion. (grep -v
# patterns, inside a shell's double quotes)
HEARTBEAT = '-e "^{.perf.:" -e "kind.:.rate" -e "^{.stall.:"'
# Android: the ledger a step fetches starts this many seconds before its marker (or at its "before" picture, when that
# is earlier): an animation already running before the action (an idle pulse) is then known as one, and not blamed on
# the action. The rest of the ledger is left on the phone, so a step stays as cheap late in a day as early.
HISTORY = 4.0
# Timeouts in seconds for each call to the phone (adb) or the simulator (simctl): a phone on Wi-Fi whose connection
# is half open, or a stuck simctl, never answers, and the agent's own command must still run. On expiry the step
# stops: "adb did not answer within N s" (bin/witness: "not recorded: ...", and the command runs as it is).
TIMEOUT = {"probe": 8, "marker": 6, "screencap": 8, "small": 5, "push": 20, "attach": 10, "fetch": 20, "full": 60,
           "screenshot": 30, "simctl": 10, "launch": 30, "logcat": 10, "end": 10, "local": 10}
# (LAB_TIMEOUTS, tests: e.g. "probe=1,marker=1" in place of those)
TIMEOUT.update({name: float(seconds) for name, _, seconds in (part.partition("=") for part in os.environ.get("LAB_TIMEOUTS", "").split(",")) if name in TIMEOUT and seconds})
# the words of a type or fill command that are typed text, as the marker, action.txt and the tape show them when
# the field is a password field
HIDDEN = "[hidden]"
TYPING = ("type", "fill")
# (the most of the ledger's motion since the last settled picture a step's check brings back)
PROBE_TAIL = 262144
# iOS screenshots come at one pixel per point unless asked otherwise: text recognition wants the device's own pixels
DENSITY = {"ios": ["--pixel-density", "3"], "android": []}


class Stop(Exception):
    """An attach or a step cannot go on; the message says why (the command line exits with it)."""


class Cut:
    """The end of a step that still waits after its action, when the next action has started (bin/witness,
    WITNESS_WAIT=async: the step settles in a background process, and the next action does not wait for it).

    set(): from then on the step's waits end at once; a final picture taken before that moment, while the screen had
    not settled, is taken again at once (the screen as the next action came), and the ledger kept for the step ends
    at the next action's marker (trim_at_next_marker). fixed(): the step calls it once its final picture is fixed
    (settled, or taken again after the cut); on_fixed(early) is then called once, as soon as both happened (early:
    the cut came before the final picture was fixed). A step with CUT None (session.py's own, the sync witness) is
    never cut.

    set(private=True): the next command is a WITNESS=0 one (a private screen): the ledger's size is measured first
    (MEASURE, which the step sets once it watches the ledger) and the ledger kept for the step ends there (`limit`,
    private_limit), since no marker of the next command will come to end it; the step's end check is not made. The
    caller runs the private command only once on_fixed was called, so whatever the step captured before that moment
    shows the screen before it."""

    def __init__(self, on_fixed=None):
        self.event = threading.Event()
        self.at = None
        self.early = False
        self.done = False
        self.told = False
        self.on_fixed = on_fixed
        self.lock = threading.Lock()
        self.private = False
        self.limit = None

    def set(self, private=False):
        if self.event.is_set():
            return
        if private:
            # (before the event: a fetch that sees the cut also sees the limit; unknown: 0, nothing is kept)
            try:
                size = MEASURE() if MEASURE else -1
            except Exception:  # noqa: BLE001
                size = -1
            self.limit = size if isinstance(size, int) and size >= 0 else 0
            self.private = True
        with self.lock:
            if self.event.is_set():
                return
            self.at = time.time()
            self.event.set()
            self.early = not self.done
        self.tell()

    def is_set(self):
        return self.event.is_set()

    def wait(self, seconds):
        """Sleeps up to `seconds`; True at once when the step is cut."""
        return self.event.wait(max(0.0, seconds))

    def fixed(self):
        with self.lock:
            self.done = True
        self.tell()

    def tell(self):
        with self.lock:
            if self.told or not (self.done and self.event.is_set()):
                return
            self.told = True
        if self.on_fixed:
            try:
                self.on_fixed(self.early)
            except Exception:  # noqa: BLE001 (the step goes on)
                pass


CUT = None  # a Cut while bin/witness runs a step in the background
MEASURE = None  # (the step under way: its ledger's size now, for a Cut by a WITNESS=0 command)


def cut_now():
    return CUT is not None and CUT.is_set()


def private_limit():
    """The ledger's size when a WITNESS=0 command cut the step (the ledger kept ends there), else None."""
    return CUT.limit if CUT is not None and CUT.is_set() and CUT.private else None


def kept_until(data, start, limit):
    """The ledger bytes `data` (from the ledger's offset `start` on) up to the ledger's size `limit`, ending with a
    whole line; limit None: all of them."""
    if limit is None:
        return data
    data = data[:max(0, limit - start)]
    return data[:data.rfind(b"\n") + 1]


# After a WITNESS=0 command (a private screen), the ledger a step keeps starts at its own marker for this long: the
# recorder records on between commands, and the seconds kept from before a marker (HISTORY, IOS_HISTORY, the "before"
# picture's) may hold the private screen
PRIVATE_HISTORY = 120.0
# (a window whose end was never written, its command stopped: as if it lasted this long)
PRIVATE_OPEN = 600.0


def after_private(private, now=None):
    """Whether a WITNESS=0 command ran less than PRIVATE_HISTORY ago (or runs still). private: the windows bin/witness
    keeps, [Mac time it began, ended (None: not yet), recorder clock (CLOCK_UPTIME_RAW) it began, ended]."""
    now = time.time() if now is None else now
    for window in private or ():
        try:
            began, ended = float(window[0]), window[1]
            ended = began + PRIVATE_OPEN if ended is None else float(ended)
        except (TypeError, ValueError, IndexError):
            return True  # (a window that cannot be read: as if it were recent)
        if ended > now - PRIVATE_HISTORY:
            return True
    return False


def private_spans(private):
    """The windows' spans on the simulator recorder's clock (CLOCK_UPTIME_RAW): [(began, ended or None), ...]."""
    spans = []
    for window in private or ():
        try:
            spans.append((float(window[2]), None if window[3] is None else float(window[3])))
        except (TypeError, ValueError, IndexError):
            continue
    return spans


def in_spans(moment, spans):
    return any(began <= moment and (ended is None or moment <= ended) for began, ended in spans)


def from_own_marker(data):
    """(a step soon after a WITNESS=0 command) The ledger lines `data` (from the size just before the step's marker)
    from the keyframe the recorder wrote at the marker on (else from the marker): nothing of what came before it."""
    at = 0
    lines = []
    for line in data.split(b"\n"):
        lines.append((at, line))
        at += len(line) + 1
    for index, (offset, line) in enumerate(lines):
        if line.startswith(b'{"ev"') and b'"kind":"action"' in line:
            start = offset
            for back in range(index - 1, max(-1, index - 6), -1):
                if b'"key":1' in lines[back][1]:
                    start = lines[back][0]
                    break
            return data[start:]
    return data


def pause(seconds):
    """time.sleep, ended at once when the step is cut."""
    if CUT is not None:
        CUT.wait(seconds)
    else:
        time.sleep(max(0.0, seconds))


def trim_at_next_marker(data, own_t):
    """The ledger lines `data` (bytes) up to the next action's marker: the first action event after the step's own
    marker (recorder time `own_t`), with the keyframe the recorder wrote for it just before (a cut step's ledger must
    not hold the next action: tape.py takes the last marker as the action)."""
    if not isinstance(own_t, (int, float)):
        return data
    lines = data.split(b"\n")
    offsets, at = [], 0
    for line in lines:
        offsets.append(at)
        at += len(line) + 1

    def stamp(line):
        try:
            row = json.loads(line)
        except ValueError:
            return None
        value = row.get("t") if isinstance(row, dict) else None
        if value is None and isinstance(row, dict) and isinstance(row.get("ev"), dict):
            value = row["ev"].get("t")
        return value if isinstance(value, (int, float)) else None

    for index, line in enumerate(lines):
        if line.startswith(b'{"ev"') and b'"kind":"action"' in line and (stamp(line) or 0) > own_t + 1e-6:
            start = index
            for back in range(index - 1, max(-1, index - 6), -1):
                if b'"key":1' in lines[back] and (stamp(lines[back]) or 0) > own_t + 1e-6:
                    start = back
            return data[:offsets[start]]
    return data



def link_or_copy(source, dest):
    """Dest becomes a hard link to source (same disk), or a copy where linking fails."""
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)

def tool(command):
    """The name a timeout message gives a command: adb, simctl, devicectl, agent-device, ..."""
    name = os.path.basename(str(command[0]))
    if name == "xcrun" and len(command) > 1:
        return str(command[1])
    return "agent-device" if DEVICE and command[0] == DEVICE else name


def run(command, timeout=None, text=True, **options):
    """A command's CompletedProcess (text, unless text=False). timeout: seconds; on expiry the command is killed and
    Stop says "<tool> did not answer within N s"."""
    try:
        return subprocess.run(command, capture_output=True, text=text, timeout=timeout, **options)
    except subprocess.TimeoutExpired:
        raise Stop(f"{tool(command)} did not answer within {timeout:g} s") from None


def finish(process, timeout):
    """Waits for a Popen (its output, as communicate gives it); on expiry kills it and raises Stop."""
    try:
        return process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        raise Stop(f"{tool(process.args)} did not answer within {timeout:g} s") from None


def allowed_serials(path=None):
    """The serials the allow-list file names (# starts a comment), or None when no allow-list is set; a file that
    cannot be read lists none."""
    path = SERIALS if path is None else path
    if not path:
        return None
    try:
        text = Path(os.path.expanduser(path)).read_text()
    except OSError:
        return set()
    return {word for line in text.splitlines() for word in line.partition("#")[0].split()}


def approved(serial, path=None):
    """Whether a step may use this phone: an emulator always; any device when no allow-list is set (WITNESS_SERIALS),
    else one it names."""
    listed = allowed_serials(path)
    return listed is None or serial.startswith("emulator-") or serial in listed


def gate_command():
    """The gate's command prefix (GATE split as a shell would, ~ expanded in its first word), or None when unset or
    its program is not found (the check is then skipped)."""
    import shlex
    try:
        words = shlex.split(GATE or "")
    except ValueError:
        return None
    if not words:
        return None
    words[0] = os.path.expanduser(words[0])
    program = words[0] if os.sep in words[0] else shutil.which(words[0])
    if not program or not os.access(program, os.X_OK):
        return None
    return [program, *words[1:]]


def android_ledger_size(package):
    out = run(ADB + ["shell", "run-as", package, "stat", "-c", "%s", "files/ledger.jsonl"], timeout=TIMEOUT["small"]).stdout.strip()
    return int(out) if out.isdigit() else -1


def typed_words(action):
    """The arguments of a type or fill command (session.py's own command line: the verb first) that are the text it
    types; fill's first argument is its target. Options are left out (their values stay in: they are only hidden)."""
    if not action or action[0] not in TYPING:
        return []
    words = [word for word in action[1:] if not word.startswith("-")]
    return words[1:] if action[0] == "fill" else words


def hide(text, typed):
    """`text` with each typed word (3 characters or more; and all of them as typed together) replaced by HIDDEN."""
    for word in sorted({" ".join(typed), *typed}, key=len, reverse=True):
        if len(word) >= 3:
            text = text.replace(word, HIDDEN)
    return text


def hidden_action(action, typed):
    """The command's words with every typed word replaced by HIDDEN."""
    secret = set(typed)
    return [HIDDEN if word in secret else word for word in action]


# A password field (Android's input types): the class TEXT with the variation PASSWORD, VISIBLE_PASSWORD or
# WEB_PASSWORD, or the class NUMBER with the variation PASSWORD.
def password_type(value):
    try:
        number = int(value, 16)
    except (TypeError, ValueError):
        return None
    kind, variation = number & 0xF, number & 0xFF0
    return (kind == 1 and variation in (0x80, 0x90, 0xE0)) or (kind == 2 and variation == 0x10)


# The keyboard and the text field it types into, as the input method service says (one dumpsys, on the phone, about
# 65 ms on a mid-range Android phone): whether the keyboard is shown (mInputShown), and the input type of the field being edited (the one
# after "curEditorInfo:", Android 14 on, and after the keyboard's own "mInputEditorInfo:"; the other input types in the
# dump are a history of earlier fields).
IME_SCRIPT = ("echo \"ime=$(dumpsys input_method | grep -o -e 'mInputShown=[a-z]*' -e 'curEditorInfo:' -e 'mInputEditorInfo:' "
              "-e 'inputType=0x[0-9a-fA-F]*' | tr '\\n' ' ')\"")


def ime_state(line):
    """(keyboard shown: True, False or None when not said; the field being edited is a password field: True, False or
    None when no field is said) from IME_SCRIPT's words."""
    words = line.split()
    shown = [word.split("=", 1)[1] for word in words if word.startswith("mInputShown=")]
    editing = [password_type(word.split("=0x", 1)[1]) for before, word in zip(words, words[1:])
               if before in ("curEditorInfo:", "mInputEditorInfo:") and word.startswith("inputType=0x")]
    return (shown[0] == "true" if shown else None), (any(editing) if editing else None)


def android_probe(app, since=None):
    """What a step checks before it starts, in one adb call: {"pid": the app's process ("" when it is not running),
    "size": the ledger's size (-1: none), "off": the screen was off (asleep, dozing or dreaming; the call woke it),
    "focus": the focused window's line ("" when none is reported), "moved": whether anything but the recorder's
    heartbeat was written to the ledger after the size `since` (None when not asked), "tail": those lines (at most
    PROBE_TAIL bytes), "timeout": the screen's timeout in seconds when the phone may sleep by itself (None when it
    stays on: charging with "stay awake", or not known), "keyboard": whether the keyboard is shown (None: not said),
    "password": whether the field being edited is a password field (None: no field, or not said), "error": adb's own
    complaint when the call failed}. A phone that does not answer within TIMEOUT["probe"] raises Stop.

    Keep-awake (no setting is changed): a screen that is off is woken (KEYCODE_WAKEUP, never an unlock), and a
    screen already dimmed for its timeout gets a key the apps ignore (KEYCODE_UNKNOWN), which counts as the user's
    activity and so restarts the timeout; KEYCODE_WAKEUP alone does neither on a screen that is on."""
    # (the parts run side by side on the phone)
    script = (f'{{ {POWER_SCRIPT}; }} & '
              '{ echo "focus=$(dumpsys window | grep mCurrentFocus | grep -v mCurrentFocus=null | head -n 1)"; } & '
              f'{{ {IME_SCRIPT}; }} & '
              f'{{ echo "pid=$(pidof -s {app})"; echo "size=$(run-as {app} stat -c %s files/ledger.jsonl 2>/dev/null)"; }} & wait')
    asked = since is not None and since > 0
    if asked:
        # The ledger's lines after `since` (heartbeat left out, as far as PROBE_TAIL) stream straight to adb's output,
        # never through a shell variable or a command's argument: Android limits one argument to 128 KiB ("printf:
        # Argument list too long", 2026-12-20, after 141 KB of motion between two steps). The other parts' few lines go
        # through a pipe, read once the ledger's part is out (the two still run side by side), after "--said--".
        script = (f"{{ {script}; }} | {{ run-as {app} sh -c 'tail -c +{since + 1} files/ledger.jsonl | grep -v {HEARTBEAT} | head -c {PROBE_TAIL}'; "
                  "echo; echo --said--; cat; }")
    done = run(ADB + ["shell", script], timeout=TIMEOUT["probe"])
    said, tail = done.stdout, ""
    if asked:
        tail, found, said = done.stdout.partition("\n--said--\n")
        if not found:
            said, tail = done.stdout, ""
    values = dict(line.split("=", 1) for line in said.splitlines() if "=" in line and line.split("=", 1)[0] in ("pid", "size", "off", "focus", "power", "ime"))
    size = values.get("size", "").strip()
    error = done.stderr.strip().splitlines()[0] if done.returncode != 0 and done.stderr.strip() else ""
    keyboard, password = ime_state(values.get("ime", ""))
    # (moved: anything but the heartbeat, a newline aside, was written after `since`)
    return {"pid": values.get("pid", "").strip(), "size": int(size) if size.isdigit() else -1, "off": values.get("off") == "1",
            "focus": values.get("focus", "").strip(), "moved": bool(tail.strip("\n")) if asked else None, "tail": tail if asked else None,
            "timeout": power_timeout(values.get("power", "")), "keyboard": keyboard, "password": password, "error": error}


# Keep-awake, in the probe's adb call (sh on the phone): what the power manager says, then a key when the screen needs
# one. Off: KEYCODE_WAKEUP (the step then waits WAKE_SECONDS and checks the focus again: a lock screen stops it).
# Dimmed: KEYCODE_UNKNOWN, in the background (Android 10's `input` takes about 0.9 s on an older Android 10 phone). Older dumps without
# mWakefulness: the display's state alone.
POWER_SCRIPT = ('p=$(dumpsys power | grep -e mWakefulness= -e mUserActivitySummary= -e mStayOn= -e mScreenOffTimeoutSetting= '
                '-e "Display Power: state="); '
                'case "$p" in *mWakefulness=Awake*|*state=ON*) case "$p" in *mWakefulness=Dozing*|*mWakefulness=Asleep*|*mWakefulness=Dreaming*) w=1;; *) w=;; esac;; '
                '*) w=1;; esac; '
                'if [ -n "$w" ]; then input keyevent KEYCODE_WAKEUP; echo off=1; '
                'else case "$p" in *mUserActivitySummary=0x2*) input keyevent 0 </dev/null >/dev/null 2>&1 & ;; esac; fi; '
                'echo "power=$(echo $p)"')
WAKE_SECONDS = 1.0
# a step that is still waiting this many seconds before the screen's timeout runs out sends KEYCODE_UNKNOWN (see above)
AWAKE_MARGIN = 5.0


def power_timeout(power):
    """The screen's timeout in seconds from the probe's power line, or None when the screen stays on by itself (or
    the line does not say)."""
    if "mStayOn=true" in power:
        return None
    found = re.search(r"mScreenOffTimeoutSetting=(\d+)", power)
    return int(found.group(1)) / 1000 if found and int(found.group(1)) > 0 else None


class KeepAwake:
    """While a step waits after its action, sends KEYCODE_UNKNOWN (a key the apps ignore, counted as the user's
    activity) when the screen's timeout would otherwise run out (AWAKE_MARGIN before it), on a phone that sleeps by
    itself. The action's own input restarted the timeout. Nothing is sent on a phone that stays on, or in a short step.
    (LAB_AWAKE_TIMEOUT, tests: the timeout in seconds, in place of the phone's.)"""

    def __init__(self, timeout):
        forced = os.environ.get("LAB_AWAKE_TIMEOUT")
        self.timeout = float(forced) if forced else timeout
        self.since = time.time()
        self.sent = 0
        self.stopped = threading.Event()
        self.thread = None
        self.keys = []  # (the adb calls that sent a key: any still running when the step ends is stopped)

    def start(self):
        """From the moment the action returned."""
        self.since = time.time()
        if self.timeout and self.timeout > AWAKE_MARGIN:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        return self

    def run(self):
        while not self.stopped.wait(max(0.0, self.since + self.timeout - AWAKE_MARGIN - time.time())):
            self.keys.append(subprocess.Popen(ADB + ["shell", "input", "keyevent", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            self.sent += 1
            self.since = time.time()

    def stop(self):
        self.stopped.set()
        for key in self.keys:
            if key.poll() is None:
                key.kill()


def ledger_returns(earlier, added):
    """Whether the ledger lines `added` (the motion since a settled picture, heartbeat left out) leave every element
    exactly as it was at the end of the ledger file `earlier` (the one fetched with that picture): an animation that
    came and went, such as an idle pulse. Anything else (a touch, a marker, a declaration, a line cut short) is no."""

    def replay(lines, state, touched):
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            if "f" not in row:
                if "hdr" in row or "stall" in row or "perf" in row or ("ev" in row and row["ev"].get("kind") == "rate"):
                    continue
                if touched is None or "ev" in row and row["ev"].get("kind") == "action":
                    continue  # (the settled picture's own step: its marker)
                return False
            if touched is not None and row.get("key"):
                return False
            for layer in row.get("new", []):
                state[layer["id"]] = dict(layer)
                touched is None or touched.add(layer["id"])
            for key, delta in row.get("ch", {}).items():
                state.setdefault(int(key), {}).update(delta)
                touched is None or touched.add(int(key))
            for key in row.get("gone", []):
                state.pop(key, None)
                touched is None or touched.add(key)
        return True

    try:
        then = {}
        with open(earlier) as source:
            replay(source, then, None)
        now, touched = {key: dict(value) for key, value in then.items()}, set()
        return replay(added.splitlines(), now, touched) and all(now.get(key) == then.get(key) for key in touched)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def android_moved_since(app, size):
    """Whether anything but the recorder's heartbeat was written to the ledger after the size `size`."""
    return run(ADB + ["shell", f"run-as {app} sh -c 'tail -c +{size + 1} files/ledger.jsonl | grep -q -v {HEARTBEAT}' && echo moved=1"],
               timeout=TIMEOUT["small"]).stdout.strip() == "moved=1"


def android_motion(app, size):
    """(whether anything but the recorder's heartbeat was written after the size `size`, the ledger's size now), in
    one adb call."""
    said = run(ADB + ["shell", f"run-as {app} sh -c 's=$(stat -c %s files/ledger.jsonl); echo size=$s; "
                               f"tail -c +{size + 1} files/ledger.jsonl | head -c $((s - {size})) | grep -q -v {HEARTBEAT} && echo moved=1'"],
               timeout=TIMEOUT["small"]).stdout
    found = re.search(r"size=(\d+)", said)
    return "moved=1" in said, int(found.group(1)) if found else -1


class Screencap:
    """An Android screenshot taken through adb into `path`, pixel for pixel the picture agent-device's screenshot gives
    (both read the phone's screencap), sooner: the phone sends its raw pixels through `gzip -1` instead of encoding a
    PNG itself (a mid-range Android phone: about 0.47 s instead of 0.74 s; an older Android 10 phone: 0.44 s instead of 1.0 s), and the Mac writes the PNG
    (sRGB, as screencap's own). It starts at once; communicate() waits like a Popen's: (b"", stderr), returncode 0
    only when the picture was written (otherwise there is no file, and the caller takes it through agent-device).
    A phone that does not answer within TIMEOUT["screencap"] from the start raises Stop.

    The phone's own time just before the capture comes first (`date`, in the same call): phone_time, from which the
    step stamps the picture on the recorder's clock (before.t); started: the Mac's time at the start."""

    def __init__(self, path):
        self.path = Path(path)
        self.args = ADB + ["exec-out", "date +%s.%N; screencap | gzip -1"]
        self.returncode = None
        self.phone_time = None
        self.started = time.time()
        self.process = subprocess.Popen(self.args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def kill(self):
        """Stops a picture that is no longer wanted (no file is left)."""
        if self.returncode is None:
            self.process.kill()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            self.returncode = -9

    def communicate(self):
        if self.returncode is not None:
            return b"", b""
        try:
            packed, said = self.process.communicate(timeout=max(0.5, self.started + TIMEOUT["screencap"] - time.time()))
        except subprocess.TimeoutExpired:
            self.kill()
            raise Stop(f"adb did not answer within {TIMEOUT['screencap']:g} s (a screenshot)") from None
        stamp, newline, rest = packed[:40].partition(b"\n")
        if newline and re.fullmatch(rb"\d+\.\d+", stamp.strip()):
            self.phone_time = float(stamp)
            packed = packed[len(stamp) + 1:]
        try:
            import gzip
            from PIL import Image, PngImagePlugin
            raw = gzip.decompress(packed)
            width, height, form = int.from_bytes(raw[0:4], "little"), int.from_bytes(raw[4:8], "little"), int.from_bytes(raw[8:12], "little")
            pixels = raw[len(raw) - width * height * 4:]
            # (RGBA_8888 and RGBX_8888; any other layout: agent-device's picture)
            if self.process.returncode != 0 or form not in (1, 2) or width * height == 0 or len(raw) < 12 + width * height * 4:
                raise ValueError(f"screencap gave format {form}, {width}x{height}")
            image = Image.frombuffer("RGBA", (width, height), pixels, "raw", "RGBA", 0, 1)
            if form == 2:
                image.putalpha(255)
            chunks = PngImagePlugin.PngInfo()
            chunks.add(b"sRGB", b"\x00")
            temporary = self.path.with_name(self.path.name + ".part")
            image.save(temporary, format="PNG", compress_level=1, pnginfo=chunks)
            temporary.replace(self.path)
            self.returncode = 0
            return b"", said or b""
        except Exception as failure:  # noqa: BLE001 (any failure: the picture is taken through agent-device)
            self.path.unlink(missing_ok=True)
            self.returncode = self.process.returncode or 1
            return b"", (said or b"") + f"screencap: {failure}\n".encode()


class LedgerWatch:
    """Follows the Android ledger while a step waits, in one adb call for the whole step: a loop on the phone
    reports the ledger's size every few hundredths of a second and whether what was added is motion (anything but
    the recorder's heartbeat). The times kept are the Mac's, when a report arrived."""

    def __init__(self, app, since):
        loop = (f"f=files/ledger.jsonl; last={since}; n=0; "
                f"while [ $n -lt 600 ]; do now=$(stat -c %s $f) || exit 1; a=0; "
                f"if [ $now -gt $last ]; then tail -c +$((last + 1)) $f | grep -q -v {HEARTBEAT} && a=1; last=$now; fi; "
                f"echo $now $a; sleep 0.08; n=$((n + 1)); done")
        self.started = time.time()
        self.heard = None  # when the last report arrived
        self.active = self.started  # when the last report of motion arrived (the marker's own lines are motion)
        self.size = since
        # (size, active and heard change together, under this lock: a reader never sees a size that already holds
        # motion with an `active` from before it)
        self.lock = threading.Lock()
        self.process = subprocess.Popen(ADB + ["exec-out", f"run-as {app} sh -c '{loop}'"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.process.stdout:
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit():
                    now = time.time()
                    with self.lock:
                        if parts[1] == b"1":
                            self.active = now
                        self.size = int(parts[0])
                        self.heard = now
        except (OSError, ValueError):
            pass  # (the watch was stopped)

    def snapshot(self):
        """(size, active, heard), as one report left them."""
        with self.lock:
            return self.size, self.active, self.heard

    def working(self):
        return self.heard is not None and time.time() - self.heard < 1.0

    def wait_quiet(self, returned, deadline, quiet=QUIET_SECONDS):
        """Waits until a report says nothing moved for `quiet` seconds and AFTER_ACTION has passed since `returned`:
        True. False: `deadline` came first (the app still moves). None: the watch stopped working, nothing is known."""
        while time.time() < deadline:
            if cut_now():
                return False
            if not self.working() and time.time() - self.started > 1.5:
                return None
            _, active, heard = self.snapshot()
            if heard is not None and heard - active >= quiet and time.time() - returned >= AFTER_ACTION:
                return True
            pause(0.02)
        return False

    def stop(self):
        # (the loop on the phone ends at its next report, once adb no longer carries it)
        try:
            self.process.kill()
            self.process.wait(timeout=2)
        except Exception:
            pass


class IosLedgerWatch(LedgerWatch):
    """Follows the simulator ledger while a step waits, as LedgerWatch does on the phone: the ledger is a file on this
    Mac, so a thread reads what was added every IOS_POLL seconds (no process, no polling from the step's own line).
    marked: when the first action event (the step's marker) was read."""

    def __init__(self, path, since):
        self.path = Path(path)
        self.started = time.time()
        self.heard = None
        self.active = self.started
        self.size = since
        self.marked = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        offset, rest = self.size, b""
        try:
            with open(self.path, "rb") as ledger:
                while True:
                    ledger.seek(offset)
                    added = ledger.read()
                    now = time.time()
                    moved = marker = False
                    if added:
                        offset += len(added)
                        *lines, rest = (rest + added).split(b"\n")
                        moved = any(ios_motion(line) for line in lines)
                        marker = any(line.startswith(b'{"ev"') and b'"kind":"action"' in line for line in lines)
                    with self.lock:
                        if moved:
                            self.active = now
                        if marker and self.marked is None:
                            self.marked = now
                        self.size = offset - len(rest)  # (complete lines only)
                        self.heard = now
                    if self.stopped.wait(IOS_POLL):
                        return
        except (OSError, ValueError):
            pass  # (no ledger: the watch is not working, and the step polls as before)

    def stop(self):
        self.stopped.set()


IOS_POLL = 0.025


def sim_screenshot(path):
    """A simulator screenshot taken by simctl into `path` (the device's own pixels, as agent-device's with
    --pixel-density 3), a CompletedProcess; returncode 0 only when the picture was written."""
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    done = run(["xcrun", "simctl", "io", UDID, "screenshot", "--type=png", str(temporary)], timeout=TIMEOUT["screenshot"])
    if done.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0:
        temporary.replace(path)
    else:
        temporary.unlink(missing_ok=True)
        done.returncode = done.returncode or 1
    return done


# the recorder's Android files that android_attach copies into the app (built by android/attach/build.sh)
RECORDER_FILES = LAB / "android/.local/attach"


def android_attach(package, say=print):
    staged = RECORDER_FILES
    missing = [name for name in ("libledgeragent.so", "ledger-dex.jar") if not (staged / name).is_file()]
    if missing:
        raise Stop(f"the recorder is not built: {', '.join(missing)} missing in {staged} (android/attach/build.sh)")
    pid = run(ADB + ["shell", "pidof", "-s", package], timeout=TIMEOUT["attach"]).stdout.strip()
    if not pid:
        raise Stop(f"{package} is not running: open it through agent-device first")
    abis = run(ADB + ["shell", "getprop", "ro.product.cpu.abilist"], timeout=TIMEOUT["attach"]).stdout.strip()
    if abis and "arm" not in abis:
        raise Stop(f"no recorder for this CPU ({abis[:60]}): only ARM recorders ship; use an ARM64 emulator image "
                   "(e.g. on Apple Silicon) or an ARM phone")
    run(ADB + ["shell", "run-as", package, "rm", "-f", "files/ledger.jsonl"], timeout=TIMEOUT["attach"])
    if os.environ.get("STAMP") == "1":
        # (the recorder draws each refresh's number at the top edge when this file is there: films line up with the ledger)
        run(ADB + ["shell", "run-as", package, "mkdir", "-p", "files"], timeout=TIMEOUT["attach"])
        run(ADB + ["shell", "run-as", package, "touch", "files/ledger.stamp"], timeout=TIMEOUT["attach"])
    run(ADB + ["shell", "run-as", package, "mkdir", "-p", "code_cache"], timeout=TIMEOUT["attach"])
    # the agent is native code: a phone with a 32-bit userspace (an older Android 10 phone) gets the ARMv7 build
    agent = "libledgeragent.so" if "arm64" in abis else "libledgeragent-armv7.so"
    for artifact in ("libledgeragent.so", "ledger-dex.jar"):
        run(ADB + ["shell", "run-as", package, "rm", "-f", f"code_cache/{artifact}"], timeout=TIMEOUT["attach"])
        with open(staged / (agent if artifact == "libledgeragent.so" else artifact), "rb") as source:
            pushed = run(ADB + ["shell", "-T", f"run-as {package} sh -c 'cat > code_cache/{artifact}'"], stdin=source, timeout=TIMEOUT["push"])
            if pushed.returncode != 0:
                raise Stop(f"could not copy {artifact} into {package}: " + (pushed.stderr or pushed.stdout).strip()[-200:])
        run(ADB + ["shell", "run-as", package, "chmod", "400", f"code_cache/{artifact}"], timeout=TIMEOUT["attach"])
    base = f"/data/user/0/{package}/code_cache"
    say(run(ADB + ["shell", "am", "attach-agent", pid, f"{base}/libledgeragent.so={base}/ledger-dex.jar"], timeout=TIMEOUT["attach"]).stdout.strip())
    for _ in range(40):
        if android_ledger_size(package) > 0:
            say(f"recorder attached to {package} (pid {pid})")
            if os.environ.get("STAMP") == "1":
                # The recorder draws its strip (and watches touches) in activities as they start: one already on the
                # screen when it attached has neither. Home and back to the same activity starts it again, without
                # restarting the app (opened by its component: an app with two launchers would ask which one).
                top = re.search(r"ResumedActivity[:=]\s*ActivityRecord\{\S+ \S+ (\S+?)[ }]", run(ADB + ["shell", "dumpsys", "activity", "activities"], timeout=TIMEOUT["attach"]).stdout)
                if top and top.group(1).startswith(package + "/"):
                    run([DEVICE, "home"], timeout=TIMEOUT["screenshot"])
                    time.sleep(1.0)
                    component = top.group(1).replace("/.", "/" + package + ".")
                    run([DEVICE, "open", package, "--activity", component], timeout=TIMEOUT["screenshot"])
                    time.sleep(1.5)
                    say(f"brought {component} back to the front, so the frame stamp shows")
                else:
                    say("could not tell the app's activity on the screen: send it home and back once, so the frame stamp shows")
            return pid
        time.sleep(0.25)
    log = run(ADB + ["logcat", "-d", f"--pid={pid}", "-s", "lab.motion", "AndroidRuntime"], timeout=TIMEOUT["logcat"]).stdout
    raise Stop("no ledger after attach\n" + scrub_android_log(log)[-1500:])


# (LAB_IOS_LEDGERS, tests: another folder for the simulator ledgers)
IOS_LEDGERS = Path(os.environ.get("LAB_IOS_LEDGERS") or LAB / "real")


def ios_ledger(bundle):
    return IOS_LEDGERS / f"{bundle}.ledger.jsonl"


def ios_replay(bundle):
    """Where ios_part keeps its replay of the simulator ledger between steps."""
    return IOS_LEDGERS / f"{bundle}.replay.json"


def ios_app_pid(bundle):
    """The app's process on the simulator UDID ("" when it is not running), as its launchd lists it."""
    listed = run(["xcrun", "simctl", "spawn", UDID, "launchctl", "list"], timeout=TIMEOUT["simctl"])
    for line in listed.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[2].startswith(f"UIKitApplication:{bundle}[") and parts[0].strip().isdigit():
            return parts[0].strip()
    return ""


def ios_recording_pid(bundle, known=None):
    """The app's process on the simulator UDID that was launched with the recorder writing to its ledger (ios_launch),
    or "": a simulator app is a process of the Mac, and its environment says how it was launched. known: a pid that was
    that process a moment ago (bin/witness keeps it): only that one process is asked about (about 4 ms instead of 30 to
    90 for every process), and all of them only when it no longer is."""
    mark, simulator = f"ML_LEDGER_OUT={ios_ledger(bundle)}", f"SIMULATOR_UDID={UDID}"
    if known and str(known).isdigit():
        for line in run(["ps", "-p", str(known), "-E", "-ww", "-o", "pid=,command="], timeout=TIMEOUT["local"]).stdout.splitlines():
            if line.split()[:1] == [str(known)] and mark in line.split() and simulator in line.split():
                return str(known)
    for line in run(["ps", "-E", "-ww", "-A", "-o", "pid=,command="], timeout=TIMEOUT["local"]).stdout.splitlines():
        if mark in line.split() and simulator in line.split():
            return line.split()[0]
    return ""


def ios_motion(line):
    """Whether a simulator ledger line is motion: anything but the recorder's heartbeat, its stall records and a note
    of the refresh rate."""
    return bool(line.strip()) and not line.startswith((b'{"perf":', b'{"stall":')) and b'"kind":"rate"' not in line


def ios_added(bundle, size):
    """The complete lines written to the simulator ledger after the size `size` (b"" when none or no ledger)."""
    try:
        with open(ios_ledger(bundle), "rb") as ledger:
            ledger.seek(size)
            added = ledger.read()
    except OSError:
        return b""
    return added[:added.rfind(b"\n") + 1]


def ios_moved_since(bundle, size):
    """Whether anything but the recorder's heartbeat (and its stall records) was written to the simulator ledger after
    the size `size`."""
    return any(ios_motion(line) for line in ios_added(bundle, size).splitlines())


# iOS: the simulator ledger a step keeps begins this many seconds before its marker (or at its "before" picture, when
# that is earlier). The rest of what came before is one keyframe at that point (every element as the ledger left it,
# which tape.py takes as state: see ios_part), plus every line that is not a frame (declared animations, events,
# stalls, the heartbeat). tape.py's own reading of an element's history (a loop's period, a frame something sweeps
# across) looks back about this far; the same tapes as from the whole ledger, on the field runs of 2026-12-13, where
# 4 s did not give the same. Without it a step's tape.py read the whole ledger, which only grows while the app runs.
IOS_HISTORY = 30.0


def ios_part(path, since, cut_t, cache=None, limit=None, spans=(), through=0):
    """(the ledger to keep for a step, the part from the size `since` on): the simulator ledger at `path` with every
    frame written before the recorder time `cut_t` replaced by one keyframe ("key": 1, the elements as those frames left
    them, at the time of the last of them), every other line kept in its place. cut_t None: the whole ledger.
    cache: a file where the replay is kept for the next step (the ledger only grows; its header says which one it is),
    so a step replays only what was written since the last one's cut. limit: the ledger up to that size only (a step
    cut by a WITNESS=0 command). spans: the WITNESS=0 commands' spans on the recorder's clock (private_spans): a line
    other than a frame from before `cut_t` in one of them is not kept (a touch on a private screen). through: every
    line before that size is taken as before `cut_t`, whatever its time (a step soon after a WITNESS=0 command)."""
    with open(path, "rb") as ledger:
        head = ledger.readline()
        replay = {"head": head.decode(errors="replace"), "offset": len(head), "t": None, "state": {}, "meta": [], "last": None}
        if cache is not None and cut_t is not None:
            try:
                kept = json.loads(Path(cache).read_text())
                if kept.get("head") == replay["head"] and kept["offset"] <= since and (kept["t"] is None or kept["t"] <= cut_t):
                    kept["state"] = {int(key): value for key, value in kept["state"].items()}
                    replay = kept
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        ledger.seek(replay["offset"])
        data = ledger.read()
    if limit is not None:
        data = data[:max(0, limit - replay["offset"])]
    data = data[:data.rfind(b"\n") + 1]  # (a line still being written belongs to the next step)
    part = data[since - replay["offset"]:] if since >= replay["offset"] else data
    if cut_t is None or not head.startswith(b'{"hdr"'):
        return (head + data if replay["offset"] == len(head) else None), part
    state, meta, last = replay["state"], replay["meta"], replay["last"]
    at = 0
    while at < len(data):
        end = data.find(b"\n", at) + 1
        line = data[at:end]
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if not isinstance(row, dict) or "hdr" in row:
                return None, part  # (a torn line or a second header: no keyframe is made from it)
            before = replay["offset"] + at < through
            if "f" in row:
                if not isinstance(row.get("t"), (int, float)) or row["t"] >= cut_t:
                    if not before:
                        break
                    if not isinstance(row.get("t"), (int, float)):
                        at = end
                        continue
                if row.get("key"):
                    state = {}
                for layer in row.get("new", []):
                    state[layer["id"]] = dict(layer)
                for key, delta in (row.get("ch") or {}).items():
                    if int(key) in state:
                        state[int(key)].update(delta)
                for key in row.get("gone", []):
                    state.pop(key, None)
                last = {key: row[key] for key in ("f", "t", "tt", "now") if key in row}
            else:
                moment = row["ev"].get("t") if isinstance(row.get("ev"), dict) else None
                if isinstance(moment, (int, float)) and moment >= cut_t and not before:
                    break
                if not (isinstance(moment, (int, float)) and in_spans(moment, spans)):
                    meta.append(line.decode(errors="replace").rstrip("\n"))
        at = end
    if cache is not None:
        try:
            replay.update(offset=replay["offset"] + at, t=cut_t, state=state, meta=meta, last=last)
            temporary = Path(str(cache) + ".part")
            temporary.write_text(json.dumps(replay, separators=(",", ":")))
            temporary.replace(cache)
        except (OSError, TypeError, ValueError):
            pass
    lines = [head.rstrip(b"\n")] + [line.encode() for line in meta]
    if last is not None:
        lines.append(json.dumps(dict(last, key=1, new=list(state.values())), separators=(",", ":")).encode())
    return b"\n".join(lines) + b"\n" + data[at:], part


# What the recorder writes for the text of a secure text field (ledger.m): a bullet per character.
BULLET = "•"


def secure_typed(part):
    """Whether the ledger lines `part` (bytes) give some element a text made only of bullets: what the recorder writes
    for a secure text field that holds a text (ledger.m), so what was typed in this step went into a password field."""
    for line in part.split(b"\n"):
        if b'"txt"' not in line or (BULLET.encode() not in line and b"\\u2022" not in line):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        layers = list(row.get("new") or []) + list((row.get("ch") or {}).values()) if isinstance(row, dict) else []
        if any(isinstance(layer, dict) and isinstance(layer.get("txt"), str) and layer["txt"] and set(layer["txt"]) == {BULLET} for layer in layers):
            return True
    return False


def ios_launch(bundle, say=print):
    """(Re)launches the app on the simulator UDID with the recorder injected; returns its pid once the recorder wrote
    the ledger's header. A failure raises Stop."""
    ledger = ios_ledger(bundle)
    ledger.parent.mkdir(exist_ok=True)
    ledger.unlink(missing_ok=True)
    ios_replay(bundle).unlink(missing_ok=True)
    env = dict(os.environ, SIMCTL_CHILD_DYLD_INSERT_LIBRARIES=os.environ.get("LEDGER_DYLIB", str(LAB / "build/libledger.dylib")), SIMCTL_CHILD_ML_LEDGER_OUT=str(ledger))
    if os.environ.get("STAMP") == "1":
        # the recorder draws each refresh's number at the top edge: a film of the session can then be lined up with the ledger
        env["SIMCTL_CHILD_ML_STAMP"] = "1"
    launched = run(["xcrun", "simctl", "launch", "--terminate-running-process", UDID, bundle], env=env, timeout=TIMEOUT["launch"])
    if launched.returncode != 0:
        raise Stop(f"simctl launch failed: {(launched.stderr or launched.stdout).strip()[-300:]}")
    say(launched.stdout.strip())
    for _ in range(80):
        if ledger.exists() and ledger.stat().st_size > 0:
            say(f"recorder injected into {bundle}")
            return launched.stdout.strip().rsplit(" ", 1)[-1]
        time.sleep(0.25)
    raise Stop("no ledger after launch")


def ledger_events(data, kinds):
    """The events ("ev") of the given kinds in the ledger lines `data` (bytes; a line cut short is skipped)."""
    marks = [f'"kind":"{kind}"'.encode() for kind in kinds]
    found = []
    for line in data.split(b"\n"):
        if line.startswith(b'{"ev"') and any(mark in line for mark in marks):
            try:
                event = json.loads(line)["ev"]
            except (ValueError, KeyError, TypeError):
                continue
            if isinstance(event, dict) and event.get("kind") in kinds:
                found.append(event)
    return found


def same_words(one, other):
    return " ".join(str(one or "").split()) == " ".join(str(other or "").split())


def marker_found(data, said):
    """The step's own marker in the ledger lines `data` (those written after the size just before it): an action event
    whose text is `said` (None: any action event, iOS's markers carry no text). None when there is none."""
    for event in ledger_events(data, ("action",)):
        if said is None or same_words(event.get("what"), said):
            return event
    return None


def recorder_errors(data, since_t=None):
    """The recorder's own error events ("recorder_error") in the ledger lines `data`, from the recorder time `since_t`
    on (None: all)."""
    return [event for event in ledger_events(data, ("recorder_error",))
            if since_t is None or not isinstance(event.get("t"), (int, float)) or event["t"] >= since_t - 0.001]


def error_words(event):
    return f"{event.get('where') or 'somewhere'}: {str(event.get('error') or 'no detail')[:160]}"


def fetch_script(since, seconds, keep):
    """The phone's part of an Android fetch (sh, inside run-as; one adb call, four processes: each costs about 25 ms
    on a mid-range Android phone). Prints the ledger's header line, then "from=<offset>" (" nomatch" after it when no line of those
    seconds was found: then the offset is `since`), then the ledger from the byte before that offset (from=0: the
    whole ledger). The offset is where the step's part begins: the first line written in one of the recorder's whole
    `seconds` (its clock), searched for from 64 KB before `since` (else 1 MB, else 16 MB), and never after `since`; or
    the size `keep` when that is earlier (>= 0: the size at the "before" picture)."""
    patterns = " ".join(f'-e "\\"t\\":{second}[.]"' for second in seconds)
    return (f"set -f; f=files/ledger.jsonl; s={since}; k={keep}; a=; "
            "for w in 65536 1048576 16777216; do b=$((s - w)); [ $b -lt 0 ] && b=0; "
            f"n=$(tail -c +$((b + 1)) $f | grep -b -m 1 {patterns}); n=${{n%%:*}}; "
            '[ -z "$n" ] && break; a=$((b + n)); if [ $n -gt 0 ] || [ $b -eq 0 ]; then break; fi; done; '
            'm=; if [ -z "$a" ] || [ $a -gt $s ]; then a=$s; m=" nomatch"; fi; [ $k -ge 0 ] && [ $k -lt $a ] && a=$k; '
            'head -n 1 $f; echo "from=$a$m"; if [ $a -gt 0 ]; then tail -c +$a $f; else cat $f; fi')


# surfaces whose content the recorder does see: a Compose root ("canvas": its nodes are walked as elements)
SEEN_SURFACES = ("canvas",)


def screen_flags(path):
    """What a settled picture cannot vouch for later, from a step's ledger: ("surf": an element the recorder sees only
    as a surface (a web page, a video, a self-drawn view; not SEEN_SURFACES) is on the screen at the end; "keyboard":
    the last keyboard event says it is shown). A step whose ledger says either keeps no picture for the next step."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return {"surf": True, "keyboard": None}
    keyboard = None
    if b'"kind":"keyboard"' in data:
        shown = [event.get("show") for event in ledger_events(data, ("keyboard",))]
        keyboard = bool(shown[-1]) if shown else None
    surf = False
    if b'"surf"' in data:
        state = {}
        for line in data.split(b"\n"):
            if not line.startswith(b'{"f"'):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("key"):
                state = {}  # (a keyframe is every element there is)
            for layer in row.get("new", []):
                state[layer.get("id")] = dict(layer)
            for key, delta in row.get("ch", {}).items():
                state.setdefault(int(key), {}).update(delta)
            for key in row.get("gone", []):
                state.pop(key, None)
        width, height = 1e9, 1e9
        if data.startswith(b'{"hdr"'):
            try:
                width, height = json.loads(data.split(b"\n", 1)[0])["hdr"]["screen"]
            except (ValueError, KeyError, TypeError):
                pass

        def shown(layer):
            x, y, w, h = (layer.get(key, 0) or 0 for key in ("x", "y", "w", "h"))
            return layer.get("v", 1) and (layer.get("a", 1) or 0) > 0.01 and x < width and y < height and x + w > 0 and y + h > 0

        surf = any(layer.get("surf") and layer["surf"] not in SEEN_SURFACES and shown(layer) for layer in state.values())
    return {"surf": surf, "keyboard": keyboard}


def step(platform, app, out, action, say=print, perform=None, ocr=True, tape_env=None, timings=None, probe=None, previous=None, left=None,
         before_shot=None, screencap=False, ended=None, typed=None, notices=None, private=None):
    """One step; returns what tape.py printed (the tape), or the end of its error output.

    say: where the step's remarks go (print by default). perform(action): runs the action and returns
    its CompletedProcess (default: agent-device through AGENT_DEVICE). ocr=False skips the text reading.
    tape_env: extra environment for tape.py. A step that cannot go on raises Stop: before the action (the phone or the
    Mac not ready, adb or simctl not answering within TIMEOUT), or after it (the recorder did not receive the marker,
    adb not answering).
    typed: the words of the command that are typed text (type, fill; default: typed_words(action)). In a password field
    they are hidden (HIDDEN) in the marker, action.txt and outcome.txt; fill's marker always hides them (its field is
    not known before the action).
    notices: a list the step adds a line to for each error the recorder wrote into this step's part of the ledger.
    private: the WITNESS=0 commands' windows (bin/witness; after_private): soon after one, the ledger kept starts at
    this step's marker (none of the seconds before it), and a simulator ledger's other lines from them are not kept.
    Android only (bin/witness): probe: android_probe(app, since=previous["size"]) taken just before (else the step
    takes its own); previous: what the last step's `left` held (its settled picture may serve as this step's
    "before"); left: a dict the step fills for the next step (empty when its settled picture cannot serve);
    before_shot: a screenshot already under way into <out>/before.png (a Popen with .started, or a Screencap), taken
    while the phone was checked. screencap: take the step's pictures with adb's screencap (the same picture, sooner;
    agent-device when it fails). ended (Android): a dict the step fills when the app was not in front at its end
    ({"how": "crashed", "left" or "not responding", "detail": what is in front, and the package's crash or ANR lines
    from logcat}). timings: a dict the step adds milliseconds per phase to.
    iOS simulator (bin/witness): probe: {"pid": the app's recording process}; previous and left as on Android (the
    ledger is a file on this Mac: whether anything moved is read from it); screencap: the step's pictures through
    simctl (the same pixels as agent-device's, sooner; agent-device when it fails). The ledger is watched by a thread
    (IosLedgerWatch) as on Android, so the settled picture is taken early and the tape written beside the check
    picture; the gate (WITNESS_GATE, when set) is asked beside the "before" picture; the ledger kept is IOS_HISTORY seconds (ios_part).
    Typed text is hidden in action.txt and outcome.txt unless the ledger shows no secure field holding a text
    (secure_typed); the iOS marker carries no text."""
    out = Path(out)
    lap_at = [time.time()]

    def lap(name):
        """(timings: milliseconds per phase, added up)"""
        now = time.time()
        if timings is not None:
            timings[name] = timings.get(name, 0) + round((now - lap_at[0]) * 1000)
        lap_at[0] = now

    def timed(name, function, *args, **options):
        """(a phase run beside the main line: its own duration)"""
        began = time.time()
        try:
            return function(*args, **options)
        finally:
            if timings is not None:
                timings[name] = timings.get(name, 0) + round((time.time() - began) * 1000)

    out.mkdir(parents=True, exist_ok=True)
    for name in (() if before_shot else ("before.png",)) + ("before.t", "final.png", "ledger.jsonl", "ledger.history.jsonl", "tape.txt", "action.txt", "outcome.txt", "before.ocr.json", "final.ocr.json"):
        (out / name).unlink(missing_ok=True)
    if left is not None:
        left.clear()
    android = platform == "android"
    size = (lambda: android_ledger_size(app)) if android else (lambda: ios_ledger(app).stat().st_size)
    reader = LAB / "build/ocr"
    reading = ocr and reader.exists()
    typed = typed_words(action) if typed is None else [word for word in typed if word]
    verb = next((word for word in action if word in TYPING), None) if typed else None
    # where this step's part of the ledger begins, and what the fetch needs to find it (set at the marker)
    mark = {"since": None, "said": None, "t": None, "before_t": None, "keep": -1, "look": HISTORY, "skew": 0.0}
    fresh = after_private(private)
    spans = private_spans(private)

    def fetch():
        if android:
            fetch_android()
            return
        path = ios_ledger(app)
        since = mark["since"] if mark["since"] is not None and mark["since"] <= path.stat().st_size else 0
        found = marker_found(ios_added(app, since), None)
        cut_t = None
        if found and isinstance(found.get("t"), (int, float)):
            cut_t = found["t"] - IOS_HISTORY if mark["before_t"] is None else min(found["t"] - IOS_HISTORY, mark["before_t"])
            if fresh:
                cut_t = found["t"]  # (soon after a WITNESS=0 command: the elements as they are at the marker, no history)
        limit = private_limit()
        kept, part = ios_part(path, since, cut_t, ios_replay(app), limit, spans, since if fresh else 0)
        if kept is None:
            if fresh or spans:
                raise Stop("the ledger could not be kept without what a WITNESS=0 command showed (not recorded)")
            kept, part = ios_part(path, since, None, limit=limit)
        (out / "ledger.jsonl").write_bytes(kept)
        mark["kept"] = kept
        check(part)

    def check(part, scope=None):
        """The step's own marker must be in `part` (the ledger after the size just before it); the recorder's errors
        there, or in `scope` (the whole fetched part) from the "before" picture on, are passed on."""
        said = mark["said"] if android else None
        found = marker_found(part, said)
        since_t = None
        if scope is not None and mark["t"] is not None:
            since_t = min(mark["t"], mark["before_t"] if mark["before_t"] is not None else mark["t"]) + mark["skew"]
        errors = recorder_errors(part if scope is None else scope, since_t)
        if not found:
            why = "the recorder did not receive the marker (it may have stopped)"
            if errors:
                why += f"; its last error: {error_words(errors[-1])}"
            raise Stop(why)
        mark["own_t"] = found.get("t")  # (a cut step's ledger ends at the next marker after this one)
        if notices is not None:
            for event in errors[-2:]:
                notices.append(f"the recorder wrote an error during this step ({error_words(event)}): the tape may be incomplete")

    def fetch_part(around):
        """(header, start, the ledger from `start`, whether no line of the seconds was found): the ledger from
        mark["look"] seconds before the recorder's time `around` (or from mark["keep"]), in one adb call."""
        since = mark["since"]
        seconds = list(range(math.floor(around - mark["look"]) - 1, math.floor(around) + 2))[-32:]
        script = fetch_script(since, seconds, mark["keep"])
        fetched = run(ADB + ["exec-out", f"run-as {app} sh -c '{script}'"], timeout=TIMEOUT["fetch"], text=False)
        if fetched.returncode != 0 and not fetched.stdout:
            raise RuntimeError("the ledger could not be fetched: " + (fetched.stderr.decode(errors="replace").strip().splitlines() or ["no reply"])[-1][:200])
        head, _, rest = fetched.stdout.partition(b"\n")
        said_from, _, tail = rest.partition(b"\n")
        found = re.fullmatch(rb"from=(\d+)( nomatch)?", said_from.strip())
        if not head.startswith(b'{"hdr"') or not found:
            return None
        start = int(found.group(1))
        if start > 0:
            # (the tail begins one byte before `start`: a newline there means `start` begins a line; otherwise the
            # line cut short is dropped)
            if tail[:1] == b"\n":
                tail = tail[1:]
            else:
                cut = tail.find(b"\n")
                tail = tail[cut + 1:] if cut >= 0 else b""
                start += max(cut, 0)
        return head, start, tail, bool(found.group(2))

    def fetch_android():
        since = mark["since"]
        got = fetch_part(mark["t"])
        if got is None:
            data = kept_until(fetch_whole(), 0, private_limit())
            if fresh and 0 < since <= len(data):
                data = data[:data.find(b"\n") + 1] + from_own_marker(data[since:])
            (out / "ledger.jsonl").write_bytes(data)
            check(data[since:] if len(data) >= since and not fresh else data)
            return
        head, start, tail, nomatch = got
        part = tail[max(0, since - start):]
        found = marker_found(part, mark["said"])
        if found and isinstance(found.get("t"), (int, float)):
            late = found["t"] - mark["t"]
            if not -0.5 < late < 3.0:
                # The marker's time came from the phone's clock: a phone that slept since the recorder started has its
                # recorder's clock behind (it stops in sleep). The marker's own time puts it right: the part is
                # fetched again around it.
                mark["skew"] = late
                got = fetch_part(found["t"])
                if got is not None:
                    head, start, tail, nomatch = got
                    part = tail[max(0, since - start):]
            if nomatch and b'"t":%d.' % int(found["t"]) not in part:
                # (no line of those seconds, and the recorder's times are not written as expected: the whole ledger)
                tail, start = fetch_whole(), 0
                part = tail[since:] if len(tail) >= since else tail
        if found and b'"key":1' not in part[:4_000_000]:
            # an older recorder writes no keyframe at the marker: the whole ledger, as before
            if start != 0:
                tail, start = fetch_whole(), 0
            part = tail[since:] if len(tail) >= since else tail
        if private_limit() is not None:
            # (cut by a WITNESS=0 command: the ledger as it was at the cut)
            tail = kept_until(tail, start, private_limit())
            part = tail[max(0, since - start):]
        if fresh and start < since:
            # (soon after a WITNESS=0 command: the ledger from this step's marker on)
            part = from_own_marker(part)
            tail, start = part, since
        (out / "ledger.jsonl").write_bytes(tail if start == 0 else head.rstrip(b"\n") + b"\n" + tail)
        if start < since and found and b'"key":1' in part[:4_000_000]:
            # (the ledger from the marker on, for a tape.py that cannot read the seconds before it: see convert)
            mark["plain"] = head.rstrip(b"\n") + b"\n" + part
        if found and mark["before_t"] is not None:
            (out / "before.t").write_text(f"{mark['before_t'] + mark['skew']:.4f}\n")
        check(part, tail)

    def fetch_whole():
        fetched = run(ADB + ["exec-out", "run-as", app, "cat", "files/ledger.jsonl"], timeout=TIMEOUT["full"], text=False)
        if fetched.returncode != 0:
            raise RuntimeError("the ledger could not be fetched: " + (fetched.stderr.decode(errors="replace").strip().splitlines() or ["no reply"])[-1][:200])
        return fetched.stdout

    def recorder_now():
        """The present moment on the recorder's clock (iOS; Android reads it with the marker): the simulator app's
        CACurrentMediaTime is this Mac's CLOCK_UPTIME_RAW."""
        return round(time.clock_gettime(time.CLOCK_UPTIME_RAW), 4)

    def drop(shot):
        """A "before" picture under way that is not wanted after all (a Screencap is stopped; agent-device's picture,
        which its own daemon may still write, is waited for)."""
        if isinstance(shot, Screencap):
            shot.kill()
        else:
            finish(shot, max(0.5, getattr(shot, "started", time.time()) + TIMEOUT["screenshot"] - time.time()))

    def screenshot(path):
        """The picture (a CompletedProcess); .phone_time: the phone's time just before the capture (adb's screencap),
        .started: the Mac's time when it was asked for."""
        started = time.time()
        if screencap and android:
            shot = Screencap(path)
            said_out, said_err = shot.communicate()
            if shot.returncode == 0:
                done = subprocess.CompletedProcess(shot.args, 0, "", said_err.decode(errors="replace"))
                done.phone_time, done.started = shot.phone_time, started
                return done
        elif screencap:
            done = sim_screenshot(path)
            if done.returncode == 0:
                done.phone_time, done.started = None, started
                return done
        done = run([DEVICE, "screenshot", str(path), *DENSITY[platform]], timeout=TIMEOUT["screenshot"])
        done.phone_time, done.started = None, started
        return done

    # The Mac's own state: only critical memory pressure stops a step; a simulator
    # step also waits for the gate (WITNESS_GATE, when set), since the app then runs on the Mac (asked beside the "before" picture, and
    # answered before the action: a busy Mac stops the step there, and its picture is not kept).
    try:
        pressure = run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=TIMEOUT["local"]).stdout.strip()
    except OSError:
        pressure = ""  # (no sysctl: not a Mac)
    if pressure == "4":
        raise Stop("not now: the Mac's memory pressure is critical (kern.memorystatus_vm_pressure_level 4); try again in a few minutes")
    gate = gate_command()
    gating = None
    if not android and gate:
        try:
            gating = subprocess.Popen([*gate, "--check"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            gating.started = time.time()
        except OSError:
            gating = None
    lap("pressure")
    reuse = None  # the last step's settled picture, when it still shows the screen
    if android:
        if probe is None:
            probe = android_probe(app, since=(previous or {}).get("size"))
        if probe["error"] and not probe["pid"]:
            raise Stop(f"adb: {probe['error'][:200]}")
        if probe["off"]:
            # a phone on battery turns its screen off after its timeout (an older Android 10 phone: 30 s; asleep, or dozing with an
            # always-on display); with the display off the app draws nothing and both pictures are black, so the step
            # would record nothing. The probe woke it (never an unlock): the focus is read again once it is on.
            time.sleep(WAKE_SECONDS)
            say("the screen was off: woke it before the step (if a lock screen came up, unlock it as the device rules say)")
            if before_shot:
                drop(before_shot)  # (a picture of the dark screen: taken again below)
                before_shot = None
                (out / "before.png").unlink(missing_ok=True)
            probe = android_probe(app)
            if probe["off"]:
                raise Stop("the screen stays off after a wake-up key: wake the phone as the device rules say, then run the step again")
            if not probe["focus"]:
                # (a phone woken to its lock screen can report no focused window at all for a moment)
                raise Stop("the screen was off, and after waking it no window has the focus: the phone may be locked; "
                           "unlock it as the device rules say, then run the step again")
        # A locked phone, a system dialog or another app in front: the step would record the wrong thing,
        # so it stops and says what is in front instead.
        focus = probe["focus"]
        if focus and app not in focus:
            # (the lock screen and the pulled-down shade are system windows; Android 10 shows both in StatusBar)
            if any(word in focus for word in ("Keyguard", "NotificationShade", "Bouncer", "LockScreen", "StatusBar")):
                raise Stop(f"the phone is locked or the notification shade is down ({focus}): unlock it as the device rules say, then run the step again")
            # (an app's own popup can hold the focus under a name without the package: so a warning, not a stop)
            say(f"warning: the focused window is not {app}'s ({focus}); if the app is not in front, this step records the wrong thing")
        # The last step's settled picture is this step's "before" when the screen is as it was then: the same app
        # process, nothing but the recorder's heartbeat written to the ledger after it (or only an animation that
        # came and went, every element back as it was), the app in front, no keyboard up (it is drawn by another
        # app, which the recorder does not see), not too long ago.
        if (previous and (probe["moved"] is False or probe["moved"] and previous.get("ledger") and probe["tail"] and ledger_returns(previous["ledger"], probe["tail"]))
                and previous.get("pid") == probe["pid"] and probe["size"] >= previous.get("size", 1 << 62)
                and not probe["off"] and focus and app in focus and not probe.get("keyboard")
                and 0 <= time.time() - previous.get("at", 0) <= REUSE_SECONDS
                and Path(previous.get("png", "")).is_file()):
            reuse = previous
    elif (previous and probe and previous.get("pid") == probe.get("pid") and 0 <= time.time() - previous.get("at", 0) <= REUSE_SECONDS
          and Path(previous.get("png", "")).is_file() and ios_ledger(app).exists() and ios_ledger(app).stat().st_size >= previous.get("size", 1 << 62)):
        # iOS, the same rule: the same process, nothing but the heartbeat written to the ledger since the settled
        # picture (or an animation that came and went), not too long ago (an "inactive" event is not a return)
        moved = [line for line in ios_added(app, previous["size"]).splitlines() if ios_motion(line)]
        if not moved or (previous.get("ledger") and ledger_returns(previous["ledger"], b"\n".join(moved).decode(errors="replace"))):
            reuse = previous
    # a password field: what is typed into it is hidden (the marker, action.txt, outcome.txt)
    secret = bool(typed) and bool(android and probe.get("password"))
    lap("checks")
    reading_before = None  # the text reading of the "before" picture, in the background while the action runs
    shot = None
    ios_before_t = None
    if reuse:
        if before_shot:
            drop(before_shot)
        # (a hard link, not a copy: the last step's final picture is never written again, and a day of QA reuses it
        # hundreds of times, a megabyte each)
        link_or_copy(reuse["png"], out / "before.png")
        if reading and reuse.get("ocr") and Path(reuse["ocr"]).is_file():
            link_or_copy(reuse["ocr"], out / "before.ocr.json")
        elif reading:
            reading_before = subprocess.Popen([str(reader), str(out / "before.png")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lap("before_reused")
    else:
        if before_shot:
            if isinstance(before_shot, Screencap):
                said_out, said_err = before_shot.communicate()
            else:
                said_out, said_err = finish(before_shot, max(0.5, getattr(before_shot, "started", time.time()) + TIMEOUT["screenshot"] - time.time()))
            shot = subprocess.CompletedProcess(before_shot.args, before_shot.returncode, (said_out or b"").decode(errors="replace"), (said_err or b"").decode(errors="replace"))
            shot.phone_time, shot.started = getattr(before_shot, "phone_time", None), getattr(before_shot, "started", None)
            if isinstance(before_shot, Screencap) and not (out / "before.png").exists():
                shot = screenshot(out / "before.png")
                shot.phone_time = None  # (agent-device's picture)
        else:
            if not android:
                ios_before_t = recorder_now()
            shot = screenshot(out / "before.png")
        lap("before_shot")
        if (out / "before.png").exists():
            if reading:
                reading_before = subprocess.Popen([str(reader), str(out / "before.png")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if ios_before_t is not None:
                # (the moment the picture was asked for: it shows the screen at that moment or a little later)
                (out / "before.t").write_text(f"{ios_before_t:.4f}\n")
                mark["before_t"] = ios_before_t
        else:
            say("no before picture: " + (shot.stdout + shot.stderr).strip()[-300:])
    if gating is not None:
        # (the gate's answer, asked beside the "before" picture)
        try:
            code = gating.wait(timeout=max(0.5, gating.started + TIMEOUT["local"] - time.time()))
        except subprocess.TimeoutExpired:
            gating.kill()
            code = None
        lap("gate_wait")
        if code in (None, 75) and reading_before and reading_before.poll() is None:
            reading_before.kill()  # (the picture is not kept: nor its reading)
            reading_before.wait()
        if code is None:
            raise Stop(f"the gate (WITNESS_GATE) did not answer within {TIMEOUT['local']:g} s")
        if code == 75:
            raise Stop(f"not now: the gate ({GATE} --check) says the Mac is busy (a simulator step runs the app on the Mac); try again later")
    if reuse and not android:
        (out / "before.t").write_text(f"{reuse['t']:.4f}\n")
        mark["before_t"] = reuse["t"]
    # The marker says "the action is about to be performed"; when the app then receives a touch,
    # the touch itself is the action (exact), otherwise this is the best that is known.
    clock = None  # Android: the recorder's clock minus the Mac's
    marked_wall = None
    said = " ".join(hidden_action(action, typed) if (secret or verb == "fill") else action) or "wait"
    if android:
        # one adb call: the recorder's present moment (for the "before" picture just taken), where this step's part
        # of the ledger begins, and the marker
        said = said.replace("'", "").replace('"', "").replace("\\", "")
        asked = time.time()
        marked = run(ADB + ["shell", f"run-as {app} sh -c 'head -n 1 files/ledger.jsonl; stat -c %s files/ledger.jsonl'; date +%s.%N; "
                                     f"am broadcast -a lab.motion.ACTION -p {app} --es what '{said}'"], timeout=TIMEOUT["marker"])
        answered = time.time()
        lines = marked.stdout.splitlines()
        if marked.returncode != 0 or len(lines) < 3 or not lines[1].strip().isdigit():
            raise RuntimeError("the marker could not be sent: " + ((marked.stderr or marked.stdout).strip().splitlines() or ["no reply"])[-1][:200])
        header = json.loads(lines[0])["hdr"]
        now = header["t0"] + float(lines[2].strip()) - header["wall"]
        clock = now - (asked + answered) / 2
        marked_wall = float(lines[2].strip())  # (the phone's own time at the marker: logcat's lines are said in it)
        mark.update(since=int(lines[1].strip()), said=said, t=now)
        if reuse:
            # (the ledger is kept from the settled picture on: its size then, nothing but the heartbeat after it)
            mark.update(before_t=reuse["t"], keep=int(reuse.get("size", -1)))
        elif (out / "before.png").exists() and shot is not None:
            # the picture's own moment: the phone's time just before its capture (adb's screencap), else the moment
            # it was asked for; the ledger is kept from that moment on (at least HISTORY before the marker)
            if shot.phone_time:
                taken = header["t0"] + shot.phone_time - header["wall"]
            else:
                taken = clock + (shot.started or asked)
            mark.update(before_t=min(taken, now), look=min(30.0, max(HISTORY, now - taken)))
        if mark["before_t"] is not None:
            (out / "before.t").write_text(f"{mark['before_t']:.4f}\n")
    else:
        # the ledger is watched from just before the marker (IosLedgerWatch): the action is performed once the marker
        # is in the ledger, or once simctl has posted it (whichever is first; simctl takes a while to end)
        mark["since"] = ios_ledger(app).stat().st_size if ios_ledger(app).exists() else 0
        watch = IosLedgerWatch(ios_ledger(app), mark["since"])
        clock = recorder_now() - time.time()
        posting = subprocess.Popen(["xcrun", "simctl", "spawn", UDID, "notifyutil", "-p", "lab.motion.action"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while posting.poll() is None and watch.marked is None:
                if time.time() - watch.started > TIMEOUT["simctl"]:
                    raise Stop(f"simctl did not answer within {TIMEOUT['simctl']:g} s (the marker)")
                time.sleep(0.005)
        except BaseException:
            watch.stop()
            posting.kill()
            if reading_before and reading_before.poll() is None:
                reading_before.kill()
            raise
    lap("marker")
    if android:
        watch = LedgerWatch(app, mark["since"])
    # (a WITNESS=0 command that cuts this step: the ledger's size at that moment, on Android as the watch last
    # reported it, never more than the size then)
    global MEASURE
    MEASURE = (lambda: watch.snapshot()[0] if watch.working() else size()) if android else size
    awake = KeepAwake(probe["timeout"]) if android else None
    try:
        return settle_and_convert(platform, app, out, action, say, perform, reading, reader, reading_before, tape_env, timings, lap, timed,
                                  fetch, screenshot, size, watch, clock, probe, left, awake, ended, marked_wall, typed, secret, verb, mark)
    finally:
        if awake:
            awake.stop()
            if awake.sent:
                say(f"kept the screen on: {awake.sent} key{'s' if awake.sent > 1 else ''} the app ignores (KEYCODE_UNKNOWN) sent during the wait, "
                    f"since the screen's timeout ({awake.timeout:g} s) was running out")
        if watch:
            watch.stop()
        if reading_before and reading_before.poll() is None:
            reading_before.kill()


def settle_and_convert(platform, app, out, action, say, perform, reading, reader, reading_before, tape_env, timings, lap, timed,
                       fetch, screenshot, size, watch, clock, probe, left, awake=None, ended=None, marked_wall=None, typed=(), secret=False,
                       verb=None, mark=None):
    """The part of a step from the action on: perform it, wait for the screen to settle, take the settled picture,
    fetch the ledger and write the tape. awake: a KeepAwake, started once the action returned. typed, secret, verb:
    the typed words, whether they go into a password field (known before the action), type or fill."""
    android = platform == "android"
    written = {"secret": None}
    editor = None  # (fill, Android: whether the field it filled is a password field, asked once the action returned)

    def write_action(done, hidden):
        """action.txt and outcome.txt, with the typed words hidden when `hidden`."""
        words = hidden_action(action, typed) if hidden else action
        output = (done.stdout + done.stderr)
        if hidden:
            output = hide(output, typed)
        (out / "action.txt").write_text(" ".join(words) + "\n" + output[-4000:])
        # the driver's own account of what it did, for the tape: its first line of output
        said = output.strip().splitlines()
        (out / "outcome.txt").write_text((said[0].split(" Next:")[0] if said else "no reply") + "\n")
        written["secret"] = hidden

    done = None
    if action:
        done = perform(action) if perform else run([DEVICE, *action])
        # A fill's field is known only now: until the phone says it is not a password field, what was typed is hidden.
        if android and verb == "fill" and typed and not secret:
            editor = subprocess.Popen(ADB + ["shell", IME_SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        # (iOS: what was typed is hidden until the ledger shows that no secure field holds a text: see convert)
        write_action(done, secret or editor is not None or (not android and bool(typed)))
    lap("action")
    began = time.time()
    if awake:
        awake.start()

    def settle_action():
        """(fill: action.txt and outcome.txt as they stand once the phone said whether the field is a password field)"""
        nonlocal editor
        if editor is None:
            return
        try:
            said, _ = editor.communicate(timeout=TIMEOUT["small"])
            password = ime_state(said.partition("ime=")[2])[1]
        except subprocess.TimeoutExpired:
            editor.kill()
            password = None
        editor = None
        if password is False:
            write_action(done, False)

    def ledger_quiet():
        """(the ledger polled from the Mac: iOS, or an Android step whose watch on the phone failed; the recorder's
        heartbeat and stall records are not motion)"""
        last, still_since = size(), time.time()
        while time.time() - began < LONGEST_WAIT and not cut_now():
            pause(0.2)
            if android:
                moved, now = android_motion(app, last)
            else:
                now = size()
                moved = now != last and ios_moved_since(app, last)
            if now != last:
                last = now
            if moved:
                still_since = time.time()
            elif time.time() - still_since >= QUIET_SECONDS:
                return

    def quiet(returned, needed=QUIET_SECONDS):
        """Waits for the ledger to go quiet; True when it did (on Android: as the watch on the phone saw it)."""
        if watch:
            found = watch.wait_quiet(returned, began + LONGEST_WAIT, needed)
            if found is not None:
                return found
        ledger_quiet()
        return False

    def looks(path):
        """A small grey picture of a screenshot, to tell whether the screen still changes."""
        import numpy as np
        from PIL import Image
        return np.asarray(Image.open(path).convert("L").resize((60, 130)), dtype=float)

    def convert():
        settle_action()
        # the second witness: read the text drawn in the settled picture (tools/ocr.swift), for the converter
        # (while the ledger is fetched)
        reading_final = subprocess.Popen([str(reader), str(out / "final.png")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) \
            if reading and (out / "final.png").exists() else None
        try:
            timed("fetch", fetch)
            if cut_now() and mark is not None:
                # (the next action has started: its marker, and what came after it, belong to its own step)
                kept = (out / "ledger.jsonl").read_bytes()
                trimmed = trim_at_next_marker(kept, mark.get("own_t"))
                if trimmed != kept:
                    (out / "ledger.jsonl").write_bytes(trimmed)
                if mark.get("plain"):
                    mark["plain"] = trim_at_next_marker(mark["plain"], mark.get("own_t"))
            if not android and done is not None and written["secret"] and not secure_typed((mark or {}).get("kept", b"")):
                write_action(done, False)  # (no secure field held a text in the ledger kept for this step)
        finally:
            if reading_final:
                timed("ocr_wait", wait_for, reading_final)
        if reading_before:
            timed("ocr_before_wait", wait_for, reading_before)
        tape = timed("tape", run, [sys.executable, "-I", str(LAB / "tape.py"), str(out)], env=dict(os.environ, **(tape_env or {})))
        if tape.returncode != 0 and not (out / "tape.txt").exists() and (mark or {}).get("plain"):
            # tape.py could not read the seconds kept from before the marker: the tape is written from the marker on
            # (the keyframe there holds every element), as before; the fuller ledger stays as ledger.history.jsonl
            (out / "ledger.jsonl").replace(out / "ledger.history.jsonl")
            (out / "ledger.jsonl").write_bytes(mark.pop("plain"))
            say("the tape starts at the marker: tape.py could not read the seconds before it (ledger.history.jsonl: "
                + ((tape.stdout or tape.stderr).strip().splitlines() or ["no output"])[-1][:120] + ")")
            tape = timed("tape", run, [sys.executable, "-I", str(LAB / "tape.py"), str(out)], env=dict(os.environ, **(tape_env or {})))
        return tape.stdout or tape.stderr[-2000:]

    # The ledger can go quiet while the screen has not settled: the app's main thread busy before it
    # shows what the action asked for, or a change drawn where the recorder does not see. So the
    # settled picture is taken only when two pictures in a row also agree (or the longest wait ran out).
    went_quiet = quiet(began, QUIET_EARLY if watch else QUIET_SECONDS)
    lap("quiet")
    check = out / "final.check.png"
    for _ in range(3):
        last_motion = watch.snapshot()[1] if watch else None
        shot_began = first_began = final_began = time.time()
        screenshot(out / "final.png")
        shot_ended = first_ended = time.time()
        lap("final_shot")
        if not (watch and went_quiet) or cut_now():
            break
        # (taken early: it stands if the ledger stays quiet for QUIET_SECONDS from the last motion before it)
        went_quiet = quiet(began)
        lap("quiet")
        if not went_quiet or watch.snapshot()[1] == last_motion:
            break
    # Android, when the ledger went quiet: the tape is written while the second picture is taken. When the two
    # agree, the first is the settled picture and the tape (the ledger up to it) stands; otherwise the tape is
    # written again once the screen has settled, as on iOS.
    converting = None
    if watch and went_quiet and not cut_now():
        beside = ThreadPoolExecutor(1)
        converting = beside.submit(convert)
        beside.shutdown(wait=False)
    # Android: whether the app is still in front and alive at the end of the step, asked beside the check picture
    # (one small adb call, off the step's longest path). A focused window without the package in its title may be the
    # app's own (a PopupWindow is "Pop-Up Window"): then the package of that window is read from its entry in
    # `dumpsys window windows` (AOSP's WindowState dump: "mOwnerUid=... package=<package> appop=..." in the lines
    # after "Window #N Window{<hash> u0 <title>}:"). (Not after a cut: the next action may already have changed it.)
    end_check = subprocess.Popen(ADB + ["shell", f'echo "pid=$(pidof -s {app})"; f=$(dumpsys window | grep mCurrentFocus | '
                                                 f'grep -v mCurrentFocus=null | head -n 1); echo "focus=$f"; case "$f" in ""|*{app}*) ;; '
                                                 f'*) h=$(echo "$f" | sed "s/.*Window{{\\([0-9a-f]*\\) .*/\\1/"); '
                                                 f'echo "owner=$(dumpsys window windows | grep -A3 "^ *Window #[0-9]* Window{{$h " | grep -o "package=[^ ]*" | head -n 1)";; esac'],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) \
        if platform == "android" and ended is not None and probe and not cut_now() else None
    settled_first = settled = False
    try:
        while time.time() - began < LONGEST_WAIT + PIXEL_WAIT and not cut_now():
            # (two pictures PIXEL_GAP apart: a screenshot takes about a second on a phone, so mostly no wait)
            pause(PIXEL_GAP - (time.time() - shot_ended) - (shot_ended - shot_began))
            lap("pixel_sleep")
            if cut_now():
                break
            shot_began = time.time()
            screenshot(check)
            shot_ended = time.time()
            lap("check_shot")
            if cut_now():
                break  # (the check picture may show the next action)
            try:
                moved = float(abs(looks(check) - looks(out / "final.png")).mean())
            except Exception:
                break
            lap("compare")
            if converting and not settled_first:
                settled_first = settled = moved < PIXEL_STILL
                if settled_first:
                    break
                timed("convert_discarded", converting.result)
                converting = None
            check.replace(out / "final.png")
            final_began = shot_began
            if moved < PIXEL_STILL:
                settled = True
                break
            quiet(time.time())
            lap("quiet")
        check.unlink(missing_ok=True)
        if cut_now() and not settled:
            # The next action started before the screen settled: the step ends here. Its final picture is the screen
            # as the next action came (taken again unless it was taken after that moment), its tape is written anew.
            if converting:
                timed("convert_discarded", converting.result)
                converting = None
            if final_began < CUT.at:
                screenshot(out / "final.png")
                lap("cut_shot")
        if CUT is not None:
            CUT.fixed()
        if converting:
            printed = converting.result()
            lap("convert_wait")
        else:
            printed = convert()
            lap("convert")
    except BaseException:
        if end_check and end_check.poll() is None:
            end_check.kill()
        raise
    snapshot = watch.snapshot() if watch else None
    if settled_first and not cut_now() and left is not None and clock is not None and watch.working() and snapshot[1] < first_began:
        # this settled picture can serve as the next step's "before" (bin/witness keeps this), unless the screen holds
        # what the recorder cannot follow: a surface (web page, video, a self-drawn view) or the keyboard
        flags = screen_flags(out / "ledger.jsonl")
        if not flags["surf"] and not flags["keyboard"]:
            left.update({"pid": probe["pid"], "size": snapshot[0], "png": str(out / "final.png"), "at": first_ended,
                         "t": round(clock + (mark or {}).get("skew", 0.0) + first_ended, 4), "ledger": str(out / "ledger.jsonl"),
                         "ocr": str(out / "final.ocr.json") if (out / "final.ocr.json").exists() else None})
    if end_check and private_limit() is not None:
        # (cut by a WITNESS=0 command: what is in front now, and the log since, are not this step's to say)
        end_check.kill()
        end_check.wait()
    elif end_check:
        ended.update(android_end(app, probe["pid"], end_check, marked_wall))
        lap("end_check")
    return printed


def wait_for(process, timeout=60):
    """Waits for a local helper (the text reading); one that hangs is stopped."""
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        return None


def android_end(app, pid, end_check, since_wall):
    """{} when the app is in front and alive at the end of a step, else {"how", "detail"}: crashed (its process is
    gone or another one took its place), not responding (Android's ANR dialog), or left (another window is in front:
    another app, the home screen, a system dialog, a lock screen). A window of the app's own whose title lacks the
    package (a PopupWindow, "Pop-Up Window") is the app in front when its entry in the window dump names the package;
    where the dump does not say, it counts as left, as before.
    Crashed and not responding add the package's FATAL EXCEPTION or ANR lines from logcat since the marker (3 at most)."""
    try:
        said, _ = end_check.communicate(timeout=TIMEOUT["end"])
    except subprocess.TimeoutExpired:
        end_check.kill()
        return {}
    values = dict(line.split("=", 1) for line in said.splitlines() if line.split("=", 1)[0] in ("pid", "focus", "owner") and "=" in line)
    now, focus = values.get("pid", "").strip(), values.get("focus", "").strip()
    window = re.sub(r"^mCurrentFocus=Window\{\S+ \S+ (.*)\}$", r"\1", focus) or "nothing reported"
    if not now or now != pid:
        detail = "its process is gone" if not now else f"its process {pid} is gone and {now} took its place"
        return {"how": "crashed", "detail": f"{detail}; in front: {window}{android_log(app, since_wall, 'crash')}"}
    if "Not Responding" in focus or "Application Error" in focus:
        return {"how": "not responding", "detail": f"in front: {window}{android_log(app, since_wall, 'anr')}"}
    if focus and app not in focus and values.get("owner", "").strip() != f"package={app}":
        return {"how": "left", "detail": f"in front: {window}"}
    return {}


def scrub_android_log(text):
    """A crash or ANR excerpt with credentials dropped and personal values replaced (witness_scrub.py)."""
    if str(LAB) not in sys.path:
        sys.path.append(str(LAB))  # (python3 -I session.py leaves the script's own folder off the path)
    from witness_scrub import scrub_text
    return scrub_text(text)


def android_log(app, since_wall, kind):
    """'; logcat: <line> | <line> | <line>': the package's FATAL EXCEPTION (crash) or ANR (anr) lines since the
    phone's time `since_wall`, or ''."""
    if since_wall is None:
        return ""
    try:
        lines = run(ADB + ["logcat", "-d", "-v", "epoch", "-b", "crash", "-b", "system", "-t", "800"], timeout=TIMEOUT["logcat"]).stdout.splitlines()
    except Stop:
        return ""
    recent = []
    for line in lines:
        parts = line.split(None, 1)
        try:
            if float(parts[0]) >= since_wall - 0.5:
                recent.append(re.sub(r"^\S+\s+\d+\s+\d+\s+\w\s+", "", line).strip())
        except (ValueError, IndexError):
            continue
    found = []
    for index, line in enumerate(recent):
        if kind == "crash" and line.startswith("AndroidRuntime") and f"Process: {app}," in line:
            before = recent[index - 1] if index and "FATAL EXCEPTION" in recent[index - 1] else None
            found = [text for text in (before, line, recent[index + 1] if index + 1 < len(recent) else None) if text]
        elif kind == "anr" and f"ANR in {app}" in line:
            found = recent[index:index + 3]
    return ("; logcat: " + " | ".join(text[:160] for text in scrub_android_log("\n".join(found)).splitlines()[:3])) if found else ""


if __name__ == "__main__":
    platform, verb, app, *rest = sys.argv[1:]
    # (when AGENT_DEVICE is bin/witness, it then only passes the commands through: WITNESS_INNER, they are this
    # step's own, not private commands)
    os.environ.update(WITNESS="0", WITNESS_INNER="1")
    if not DEVICE or not os.access(DEVICE, os.X_OK):
        sys.exit("Set AGENT_DEVICE to the launcher device_open returned for this device.")
    # (the witness's config file, e.g. this lab's allow-list and gate: defaults under the environment)
    sys.path.insert(0, str(LAB / "bin"))
    import witness as _witness
    configure(_witness.Setup(dict(os.environ)).env)
    if platform == "android" and not approved(SERIAL):
        sys.exit(f"ANDROID_SERIAL must be an emulator or a phone listed in {SERIALS} (WITNESS_SERIALS).")
    try:
        if verb == "attach":
            android_attach(app)
        elif verb == "launch":
            ios_launch(app)
        elif verb == "step":
            print(step(platform, app, rest[0], rest[1:]))
    except Stop as stop:
        sys.exit(str(stop))
