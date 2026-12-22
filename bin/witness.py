"""The witness: an agent-device launcher that passes every command through and records a tape of each UI action.

A QA agent exports AGENT_DEVICE=<this repo>/bin/witness and works as usual. Every command goes to the real
launcher (AGENT_DEVICE_REAL) with the same arguments; its output comes first and unchanged, and the witness
exits with its exit code. An action that touches the screen (press, scroll, back, ...) is performed inside
session.py's step (before picture, marker, the action, wait for quiet, settled picture, ledger, tape), and a
few lines starting with "[tape] " follow on stderr. Nothing the witness does may change the command's outcome.

Platforms. Android (debuggable builds): the recorder is attached to the app's running process before the first
action in each new process (no restart). iOS simulator (any app installed on it): the recorder is injected at launch,
so `open <bundle id>` through the witness launches the app with it (session.py's ios launch: the app is started anew
unless it already runs with the recorder) and then passes the open through; an app started some other way is not
recorded (each action says so: a relaunch in the middle of the work would change the screen the action was meant for).
The platform is, in this order: WITNESS_PLATFORM (android | ios); the command's own --platform; --udid (ios) or
--serial (android); UDID set and ANDROID_SERIAL not (ios); else android. iOS steps also wait for the Mac
(WITNESS_GATE, when set), as session.py's do. A physical iPhone is not recorded (off).

Runs and state live in the witness's home (WITNESS_HOME, default ./.witness; with WITNESS_LABEL, its <label> subfolder):
runs/<YYYYmmdd-HHMMSS>-<verb>/ (the step's pictures, ledger and tape.txt), last.txt (the latest step's [tape] lines and
run dir, rewritten by each recorded action), usage.jsonl, .witness-state.json.

The witness's own commands, as `<launcher> witness <command>`, or as the first argument alone when the real launcher
has no verb of that name (its `help commands` catalog, else its --help; agent-device has a doctor, so there it is
`witness doctor` only):
  witness doctor [--package <id>]   checks this machine's setup, one line per check (no device state is changed)
  witness last [--wait]             the latest step's [tape] lines
  witness prune --keep N | --older-than DAYS [--yes] [--list]   bin/witness-prune on this home (a dry run unless --yes)
  witness legend                    prints LEGEND.txt, the tape's notation
  witness help                      the witness's own help (HELP). `witness --help` is the real launcher's when
                                    AGENT_DEVICE_REAL is set (the witness passes it through); `witness witness --help`
                                    and `witness witness help` are always the witness's

Config file (Setup): WITNESS_CONFIG, default witness.conf beside bin/ (none in a release tree; WITNESS_CONFIG=none: not
read). NAME=value lines (# starts a comment line) give defaults to the variables below: the environment wins. Paths in it
are relative to its folder. WITNESS_HOME.<label>=<dir> gives that label its own home (a checkout's old layout).

Environment:
  AGENT_DEVICE_REAL  the real launcher (the one device_open returned)
  ANDROID_SERIAL     the phone (any adb device, unless WITNESS_SERIALS lists the allowed ones)
  UDID               the simulator (iOS; or --udid in the command)
  WITNESS_PLATFORM   android | ios, when the command and the variables above do not say
  WITNESS_HOME       where runs and state live (default ./.witness, in the current folder)
  WITNESS_LABEL      a label (a plain name): runs and state go to <home>/<label>, and usage.jsonl keeps it (as "label",
                     and as "lead", its old name); WITNESS_LEAD: the same (its old name; WITNESS_LABEL wins)
  WITNESS_SERIALS    a file of the phones (adb serials) the witness may record on, emulators aside; unset: any device
  WITNESS_GATE       a command prefix asked `<prefix> --check` before a simulator step (exit 75: busy, not recorded);
                     unset: no check
  ADB, ANDROID_HOME, ANDROID_SDK_ROOT  adb: $ADB, else platform-tools/adb under either, else PATH (session.find_adb)
  WITNESS_APP        the package or bundle id; unset: the last one opened through the witness
  WITNESS=0          record nothing, only pass commands through
  WITNESS_FAST=1     skip the text reading (OCR) of the two pictures
  WITNESS_TIMING=1   one more line: the milliseconds each phase of a recorded action took (usage.jsonl has them always)
  WITNESS_TAG        a word kept in each usage.jsonl line (e.g. dev, profiling): the line is not QA use (a tally of the
                     usage lines should leave it out), and its run goes to <home>/runs/.dev/
  WITNESS_SCREENCAP=0  the step's own pictures through agent-device (default: adb's screencap, or simctl on the simulator:
                     the same pixels, sooner)
  WITNESS_WAIT       async (the default): the call returns as soon as the driver's command did: the step settles, takes
                     its pictures and writes its tape in a background process; its [tape] lines come at the start of the
                     next witness command's lines, or with `$AGENT_DEVICE witness last [--wait]`. The next action ends a
                     step still settling at once (its final picture is the screen then, its tape ends at that action's
                     marker). sync: the call waits for the step (on a phone, a median 4.1 s added per action, against
                     0.8 s async).
  WITNESS_OUT        stderr (default) | stdout | both: where the [tape] lines go (stdout only where it is safe: tape_streams)
  WITNESS_CONFIG     the config file (default: witness.conf beside bin/, when there); none: no config file
  WITNESS_KEEP=N     bin/witness-prune keeps the newest N runs (run in the background at most once an hour)
  WITNESS_FIELD      (tests, old name) as WITNESS_HOME
  LAB_ADB, LAB_IOS_LEDGERS  (tests) another adb, ledger folder, read by session.py
"""
import time

STARTED = time.time()  # (WITNESS_TIMING: Python's own start-up is measured from here)

import base64
import contextlib
import copy
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
PREFIX = "[tape] "
MAX_LINES = 8
SUMMARY_LINES = 6

# verbs that touch the screen: they are recorded
ACTIONS = {"press", "click", "longpress", "long-press", "fill", "type", "scroll", "swipe", "back", "gesture", "home",
           "focus", "hover", "app-switcher", "hardware-button", "action-button", "orientation", "fold", "tv-remote",
           "trigger-app-event", "push", "batch"}
# verbs that touch the screen only with some arguments (the first argument; find: any argument)
SOMETIMES = {"keyboard": {"dismiss", "enter", "return"}, "alert": {"accept", "dismiss"},
             "react-native": {"dismiss-overlay"}, "metro": {"reload"}}
FIND_CHECKS = {"exists", "get", "wait", "is"}
# global options that take a value (so the verb is not mistaken for it)
VALUED = {"--platform", "--device", "--udid", "--serial", "--session", "--config", "--level", "--state-dir",
          "--daemon-base-url", "--daemon-auth-token", "--daemon-transport", "--session-lock", "--session-isolation",
          "--lease-id", "--lease-backend", "--tenant", "--run-id", "--target", "--surface", "--remote-config",
          "--provider", "--provider-session", "-d", "-s", "-e", "-b"}
PACKAGE = re.compile(r"^[A-Za-z][\w]*(\.[A-Za-z_][\w]*)+$")
# WITNESS_LABEL (WITNESS_LEAD): a plain name (it names a folder)
LABEL_NAME = LEAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CONFIG = "witness.conf"
HOME = ".witness"
# config values that are paths: relative to the config file's folder (~ expanded)
CONFIG_PATHS = ("WITNESS_HOME", "WITNESS_SERIALS")
# WITNESS_WAIT=async: the most the next action waits for a cut step's final picture (from the cut on), the most
# `witness last --wait` waits for a step still settling, and the age after which a step whose process is gone without
# a report is said lost
CUT_WAIT = 0.3
LAST_WAIT = 90.0
STEP_AGE = 600.0
KEEP_REPORTS = 20
# WITNESS=0 (a private screen): the most it waits for the steps it cut to fix their final pictures (a step still
# without one then is stopped), and how many of these commands' windows the state keeps (session.step's private)
PRIVATE_WAIT = 20.0
PRIVATE_KEEP = 200
# A recorder that stopped (2026-12-17: it wrote its header, then nothing, and 92 actions in a row each ran a whole step
# to end in "did not receive the marker", 234 s in all). A missed marker makes the recorder suspect; after MISSES
# misses in a row while the ledger stood still through the step (no heartbeat: the recorder writes one a second while
# the app is in front), or MISSES + 1 in any case, it is attached once more (Android; on the simulator that would mean
# a relaunch), and a marker missed after that means it is not running: one line says so, and later actions pass
# straight through (no step) until the app's process changes (a relaunch: recorded again as usual).
MISSED = "the recorder did not receive the marker"
MISSES = 2
SUSPECT = ("misses", "still", "why", "reattached", "dead")
# `witness witness help`: the witness's own help
HELP = """witness: an agent-device launcher that passes every command through unchanged and records a text tape of each UI
action (what appeared, vanished, changed text, moved or stalled, and when), with a short QA summary.

Usage:
  witness <agent-device command>        the command goes to AGENT_DEVICE_REAL (same output, same exit code); an
                                        action that touches the screen is also recorded: [tape] lines on stderr
  witness witness doctor [--package <id>]   checks this machine's setup, one line per check (changes no device state)
  witness witness last [--wait]         the latest step's [tape] lines (--wait: for a step still settling)
  witness witness prune --keep N | --older-than DAYS [--yes] [--list]   deletes old runs (a dry run unless --yes)
  witness witness legend                the tape's notation (LEGEND.txt)
  witness witness help                  this help
  (doctor, last, prune and legend also work as the first word alone when the real launcher has no verb of that
  name; agent-device has a doctor of its own. `witness --help` is the real launcher's help when AGENT_DEVICE_REAL is
  set.)

Key environment variables:
  AGENT_DEVICE_REAL   the real agent-device launcher (required)
  ANDROID_SERIAL      the Android device; UDID: the iOS simulator
  WITNESS_APP         the package or bundle id to record (default: the app opened last through the witness)
  WITNESS=0           record nothing for this command, only pass it through (screens with personal data)
  WITNESS_WAIT        async (default): the step settles in the background; sync: each call waits for its step
  WITNESS_HOME        where runs and state live (default ./.witness); WITNESS_LABEL: a subfolder of it
  WITNESS_KEEP=N      keep the newest N runs (pruned in the background)
  WITNESS_FAST=1      skip the text reading of the pictures

Every variable, the support matrix and the limits: README.md in the witness's tree."""
# the witness's own commands (`witness <command>`, or the word alone when the real launcher has no such verb)
OWN = ("doctor", "last", "prune", "legend", "help")
# WITNESS_KEEP=N: bin/witness-prune keeps the newest N runs of the home, run in the background at most once an hour
PRUNE_EVERY = 3600


class Off(Exception):
    """Recording is off for this action; the message (if any) is the one line to print. quiet: the line was said
    already, and is only kept in usage.jsonl."""

    def __init__(self, message=None, quiet=False):
        super().__init__(message)
        self.quiet = quiet


class CommandFailed(Exception):
    """The driver's command failed: nothing to record."""


class State(dict):
    """The witness's state as a call read it; base: the state as read (save_state writes back only what changed since)."""
    base = None


def merged(current, base, mine):
    """`current` with the changes from `base` to `mine` applied: keys added, changed or removed (nested dicts key by key),
    so that two calls that read the state at once and each changed their part both keep it."""
    out = dict(current)
    for key in set(base) | set(mine):
        if key not in mine:
            out.pop(key, None)
        elif key in base and mine[key] == base[key]:
            continue
        elif isinstance(mine[key], dict) and isinstance(out.get(key), dict):
            out[key] = merged(out[key], base[key] if isinstance(base.get(key), dict) else {}, mine[key])
        else:
            out[key] = copy.deepcopy(mine[key])
    return out


@contextlib.contextmanager
def locked(path, seconds=5.0):
    """An exclusive flock on `path` for a read-modify-write (the state, the step reports, last.txt). Given up after
    `seconds`, and on any error: the command must run all the same."""
    handle = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a")
        deadline = time.time() + seconds
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    break
                time.sleep(0.005)
    except OSError:
        pass
    try:
        yield
    finally:
        if handle:
            handle.close()  # (the lock goes with it)


def write_atomic(path, text):
    """Writes `text` to `path` through a temporary file of its own (a unique name: calls at once never share one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as target:
            target.write(text)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False


def asked_json(argv):
    """Whether the command asked the driver for machine-readable output (--json, --json=..., --format/--output json)."""
    for index, arg in enumerate(argv):
        if arg == "--":
            return False
        name, equals, value = arg.partition("=")
        if name == "--json":
            return True
        if name in ("--format", "--output") and (value if equals else (argv[index + 1] if index + 1 < len(argv) else "")).lower() == "json":
            return True
    return False


def labelled(report):
    """A background step's [tape] lines, each labelled with the step's verb and run dir (they come with a later call)."""
    run = Path(report["run"]).name if report.get("run") else "not recorded"
    tag = f"[earlier {report.get('verb') or 'action'} {run}]"
    return [f"{tag} {line}" for line in report.get("lines") or ["(no lines)"]]


def parse(argv):
    """The verb and the positional arguments after it."""
    verb, rest, index = "", [], 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--":
            verb, rest = (argv[index + 1] if index + 1 < len(argv) else ""), argv[index + 2:]
            break
        if not arg.startswith("-"):
            verb, rest = arg, argv[index + 1:]
            break
        index += 2 if ("=" not in arg and arg in VALUED) else 1
    positional, skip = [], False
    for arg in rest:
        if skip:
            skip = False
        elif arg.startswith("-"):
            skip = "=" not in arg and arg in VALUED
        else:
            positional.append(arg)
    return verb, positional


def option(argv, name):
    """The value of an option (--name value or --name=value) anywhere in the command (agent-device takes its options
    before or after the verb), or None."""
    for index, arg in enumerate(argv):
        if arg == "--":
            return None
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
        if arg == name:
            return argv[index + 1] if index + 1 < len(argv) else None
    return None


def platform_of(argv, env):
    """android or ios: WITNESS_PLATFORM, else the command's own --platform, else --udid (ios) or --serial (android),
    else UDID set without ANDROID_SERIAL (ios), else android."""
    named = (env.get("WITNESS_PLATFORM") or option(argv, "--platform") or "").lower()
    if named in ("ios", "android"):
        return named
    if option(argv, "--udid"):
        return "ios"
    if option(argv, "--serial"):
        return "android"
    return "ios" if env.get("UDID") and not env.get("ANDROID_SERIAL") else "android"


def informational(argv):
    return not argv or argv[0] in ("help", "--help", "-h", "--version", "-V", "version") or "--help" in argv or "-h" in argv


def is_action(verb, positional):
    if verb in ACTIONS:
        return True
    if verb == "find":
        return not any(arg in FIND_CHECKS for arg in positional[1:])
    return verb in SOMETIMES and bool(positional) and positional[0] in SOMETIMES[verb]


def ledger_state(path, tail=None):
    """The app's last "active" or "inactive" event in an iOS ledger (None when it has none); tail: in its last bytes."""
    try:
        if tail:
            with open(path, "rb") as ledger:
                ledger.seek(max(0, ledger.seek(0, 2) - tail))
                data = ledger.read()
        else:
            data = Path(path).read_bytes()
    except OSError:
        return None
    active, inactive = data.rfind(b'"kind":"active"'), data.rfind(b'"kind":"inactive"')
    return None if active < 0 and inactive < 0 else ("inactive" if inactive > active else "active")


def ios_crash_report(bundle, since):
    """'; crash report: <path>' for the newest crash report of the app written since `since` (the Mac keeps the
    simulator's in ~/Library/Logs/DiagnosticReports), or ''."""
    folder = Path(os.path.expanduser("~/Library/Logs/DiagnosticReports"))
    try:
        recent = sorted((path for path in folder.glob("*.ips") if path.stat().st_mtime >= since - 1), key=lambda path: path.stat().st_mtime)
    except OSError:
        return ""
    for path in reversed(recent[-20:]):
        try:
            with open(path) as report:
                if f'"bundleID":"{bundle}"' in report.readline().replace(" ", ""):
                    return f"; crash report: {path}"
        except OSError:
            continue
    return ""


class Setup:
    """The witness's settings: the environment over the config file's defaults, and where runs and state live.

    The config file: WITNESS_CONFIG (none: no file), else witness.conf beside bin/ when it is there. Lines NAME=value,
    blank lines and lines starting with # aside. A NAME is a default for that environment variable (an environment
    variable that is set, even empty, wins); WITNESS_HOME.<label> is the home of one label. Paths (WITNESS_HOME,
    WITNESS_HOME.<label>, WITNESS_SERIALS) are relative to the file's folder; ~ is expanded in them and in WITNESS_GATE's
    first word. A file that cannot be read or parsed counts as none (problem says why: witness doctor shows it)."""

    def __init__(self, env, cwd=None):
        self.given = env
        self.cwd = Path(cwd or os.getcwd())
        self.values, self.labels, self.problem = {}, {}, None
        named = env.get("WITNESS_CONFIG")
        if named and named.strip().lower() == "none":
            self.config = None
        elif named:
            self.config = Path(os.path.abspath(self.cwd / os.path.expanduser(named)))
        else:
            self.config = LAB / CONFIG if (LAB / CONFIG).is_file() else None
        if self.config:
            try:
                self.read(self.config.read_text())
            except (OSError, UnicodeDecodeError, ValueError) as failure:
                self.values, self.labels = {}, {}
                self.problem = f"{self.config}: {failure.strerror if isinstance(failure, OSError) else failure}"
        self.env = dict(self.values)
        self.env.update(env)

    def read(self, text):
        folder = self.config.parent
        for number, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            name, equals, value = line.partition("=")
            name, value = name.strip(), value.strip()
            base, dot, label = name.partition(".")
            if not equals or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", base) or (dot and (base != "WITNESS_HOME" or not LABEL_NAME.match(label))):
                raise ValueError(f"line {number}: expected NAME=value (or WITNESS_HOME.<label>=<dir>), got {line[:80]!r}")
            if base in CONFIG_PATHS and value:
                value = os.path.abspath(folder / os.path.expanduser(value))
            elif base == "WITNESS_GATE" and value:
                first, space, rest = value.partition(" ")
                value = os.path.expanduser(first) + space + rest
            if dot:
                self.labels[label] = Path(value)
            else:
                self.values[name] = value

    @property
    def leads(self):
        """(the old name of labels)"""
        return self.labels

    def home(self, label, variable="WITNESS_LABEL"):
        """(the folder of the label's runs and state, where that came from); (None, why) for a label that is not a
        plain name (variable: the name the message gives it). In this order: WITNESS_HOME (WITNESS_FIELD, its old
        name), then the config file's WITNESS_HOME.<label>, then its WITNESS_HOME, else ./.witness in the current
        folder; with a label, its subfolder (not for WITNESS_HOME.<label>, which is that label's home itself)."""
        if label and not LABEL_NAME.match(label):
            return None, f"{variable} must be a plain name (letters, digits, . _ -), not {label[:40]!r}"

        def under(base):
            base = Path(os.path.abspath(self.cwd / os.path.expanduser(str(base))))
            return base / label if label else base

        for name in ("WITNESS_HOME", "WITNESS_FIELD"):
            if self.given.get(name):
                return under(self.given[name]), name
        if label in self.labels:
            return self.labels[label], f"{self.config} (WITNESS_HOME.{label})"
        if self.values.get("WITNESS_HOME"):
            return under(self.values["WITNESS_HOME"]), f"{self.config} (WITNESS_HOME)"
        return under(HOME), "default (./.witness)"


def label_of(env):
    """(the label, the variable it came from): WITNESS_LABEL, else WITNESS_LEAD (its old name), else ("", "WITNESS_LABEL")."""
    for name in ("WITNESS_LABEL", "WITNESS_LEAD"):
        if env.get(name):
            return env[name], name
    return "", "WITNESS_LABEL"


def label_home(label, env=None, variable="WITNESS_LABEL"):
    """(home, where that came from) of a label, as the witness resolves it (bin/witness-prune)."""
    return Setup(dict(os.environ) if env is None else env).home(label, variable)


def lead_home(lead, env=None):
    """label_home under its old name (scripts of a checkout that still say lead)."""
    return label_home(lead, env, "WITNESS_LEAD")


def config_labels(env=None):
    """The labels the config file gives a home of their own (WITNESS_HOME.<label>), sorted."""
    return sorted(Setup(dict(os.environ) if env is None else env).labels)


config_leads = config_labels  # (its old name)


class Witness:
    def __init__(self, argv, env):
        self.setup = Setup(env)
        env = self.setup.env  # (the environment over the config file's defaults)
        self.argv, self.env = argv, env
        self.real = env.get("AGENT_DEVICE_REAL", "")
        self.verb, self.positional = parse(argv)
        self.label, self.label_variable = label_of(env)
        self.home, self.home_source = self.setup.home(self.label, self.label_variable)  # (None: not a plain name)
        self.platform = platform_of(argv, env)
        self.serial = env.get("ANDROID_SERIAL", "")
        self.udid = option(argv, "--udid") or env.get("UDID", "")
        self.device = self.udid if self.platform == "ios" else self.serial
        self.result = None  # the driver's command, once it ran
        self.command_seconds = 0.0
        self.lines = []  # the [tape] lines, printed after the driver's output
        self.error = None
        self.usage = {}  # the usage line of a recorded action
        self.timings = {}  # milliseconds per phase of a recorded action (usage.jsonl; WITNESS_TIMING=1: stderr)
        self.lap_at = STARTED
        self.began = time.time()
        # WITNESS_WAIT=async: the pending steps this call cut (their .ack files, and when), how long it then waited
        # for their final pictures; in the background process: the pipes to the caller's process, this step's report
        self.cuts, self.cut_at, self.cut_wait = [], 0.0, 0.0
        self.inbox = self.outbox = None
        self.report = None
        self.cut = None
        self.front = None  # the ledger's size as the step began, the app in front (None: not in front, or not known)

    def lap(self, name):
        now = time.time()
        self.timings[name] = self.timings.get(name, 0) + round((now - self.lap_at) * 1000)
        self.lap_at = now

    # -- the driver's command, run exactly once ------------------------------------------------------------

    def child_env(self):
        # a witness further down (a launcher that is itself a witness) only passes through; the driver gets the
        # caller's environment as it was (not the config file's defaults)
        return dict(self.setup.given, WITNESS="0", WITNESS_INNER="1")

    def run_real(self, capture):
        """Runs the real command once. capture: return its output instead of letting it through (the caller
        shows it at once). In the background process (WITNESS_WAIT=async) the caller's process runs it."""
        assert self.result is None
        if self.outbox is not None:
            return self.run_by_caller(capture)
        self.await_cut()
        began = time.time()
        try:
            if capture:
                self.result = subprocess.run([self.real, *self.argv], capture_output=True, env=self.child_env())
            else:
                self.result = subprocess.run([self.real, *self.argv], env=self.child_env())
        except OSError as failure:
            # as a shell would: the launcher could not be started
            message = f"{self.real}: {failure.strerror or failure}\n".encode()
            self.result = subprocess.CompletedProcess(self.argv, 126 if isinstance(failure, PermissionError) else 127,
                                                      b"", message if capture else b"")
            if not capture:
                sys.stderr.buffer.write(message)
                sys.stderr.flush()
        except KeyboardInterrupt:
            self.result = subprocess.CompletedProcess(self.argv, 130, b"", b"")
        self.command_seconds = time.time() - began
        return self.result

    def show(self, result):
        for stream, data in ((sys.stdout, result.stdout), (sys.stderr, result.stderr)):
            if data:
                stream.buffer.write(data)
                stream.flush()

    def exit_code(self):
        code = self.result.returncode if self.result else 1
        return 128 - code if code < 0 else code

    # -- state -----------------------------------------------------------------------------------------------

    def state_path(self):
        return self.home / ".witness-state.json"

    def lock_path(self):
        return self.home / ".witness-state.lock"

    def read_state(self):
        try:
            state = json.loads(self.state_path().read_text())
            return state if isinstance(state, dict) else {}
        except (OSError, ValueError):
            return {}

    def load_state(self):
        state = State(self.read_state())
        state.base = copy.deepcopy(dict(state))
        return state

    def save_state(self, state):
        """Writes back what this call changed in `state` since it was read (or last saved), onto the state as it is
        now: under an flock, through a temporary file of its own, so calls at once (two agents, or a step settling in
        the background beside the next action) neither fail nor undo each other's changes."""
        base = state.base if isinstance(state, State) and state.base is not None else {}
        with locked(self.lock_path()):
            now = merged(self.read_state(), base, dict(state))
            write_atomic(self.state_path(), json.dumps(now, indent=1, sort_keys=True) + "\n")
        if isinstance(state, State):
            state.base = copy.deepcopy(dict(state))

    def app(self, state):
        return self.env.get("WITNESS_APP") or state.get("app", "")

    def configured(self):
        """Why recording cannot work in this environment, or None."""
        if self.home is None:
            return f"off: {self.home_source} (actions are not recorded)"
        if self.platform == "ios":
            return self.configured_ios()
        if not self.serial:
            return "off: set ANDROID_SERIAL (the witness records Android apps; actions are not recorded)"
        import session
        if not session.approved(self.serial):
            return (f"off: {self.serial} is not an emulator or a phone listed in {session.SERIALS} (WITNESS_SERIALS; "
                    "actions are not recorded)")
        return None

    def configured_ios(self):
        if not self.udid:
            return "off: set UDID to the simulator's udid (the witness records iOS simulator apps; actions are not recorded)"
        import session
        session.UDID = self.udid
        if not self.env.get("LAB_IOS_LEDGERS"):
            # (the witness's own ledgers, beside its runs: session.py's real/ holds kept recordings)
            session.IOS_LEDGERS = self.home / "runs" / ".ledgers"
        state = self.load_state()
        if self.udid not in state.get("simulators", []):
            # (a physical iPhone has no injection route here; asked once per simulator)
            listed = session.run(["xcrun", "simctl", "list", "devices", "-j"], timeout=session.TIMEOUT["simctl"])
            try:
                known = {device["udid"] for devices in json.loads(listed.stdout)["devices"].values() for device in devices}
            except (ValueError, KeyError, TypeError):
                known = set()
            if self.udid not in known:
                return f"off: {self.udid} is not a simulator on this Mac (the witness records iOS simulator apps; actions are not recorded)"
            state.setdefault("simulators", []).append(self.udid)
            self.save_state(state)
        return None

    # -- the recorder ----------------------------------------------------------------------------------------

    def adb(self, *args):
        import session
        return session.run(session.ADB + list(args), timeout=session.TIMEOUT["small"])

    def ready(self, app, state):
        """Makes sure the recorder is attached to the app's running process (attaches it quietly if not). Returns
        session.android_probe's answer (one adb call: the process, the ledger, the screen, the focused window, and
        whether anything moved since the last step's settled picture), for the step."""
        import session
        key = f"{self.serial} {app}"
        attached = state.setdefault("attached", {})
        known = attached.get(key, {})
        probe = session.android_probe(app, since=(known.get("last") or {}).get("size"))
        pid = probe["pid"]
        if not pid and probe["error"]:
            raise Off(f"not recorded: adb: {probe['error'][:200]}")
        if not pid:
            self.not_running(state, key, f"not recorded: {app} is not running (open it first)")
        self.running(state, key)
        if known.get("pid") == pid:
            if known.get("debuggable") is False or known.get("attachable") is False:
                raise Off(None)  # said once for this process already
            if probe["size"] > 0:
                verdict = self.suspect(known)
                if not verdict:
                    return probe
                if verdict[0] == "dead":
                    self.dead(state, known, app, verdict[1])
                # attached once more (a stopped recorder is replaced; its ledger starts again): one more missed
                # marker after this, and it is not running
                known.update(reattached=True, misses=MISSES, still=False)
                self.save_state(state)
                try:
                    session.android_attach(app, say=lambda _line: None)
                except session.Stop as stop:
                    self.dead(state, known, app, f"{verdict[1]}; attaching it again failed: {str(stop).splitlines()[0][:150]}")
                self.lines.append(f"attached the recorder to {app} again (pid {pid}): {verdict[1]}")
                return session.android_probe(app)
        runs_as = self.adb("shell", "run-as", app, "id", "-u")
        if runs_as.returncode != 0 or "run-as:" in runs_as.stdout + runs_as.stderr:
            attached[key] = {"pid": pid, "debuggable": False}
            self.save_state(state)
            raise Off(f"off: {app} is not a debuggable build (actions are not recorded)")
        # attached already (by session.py, or before the state was kept)? Then the agent is mapped in the
        # process: attaching twice would start a second recorder
        mapped = self.adb("shell", "run-as", app, "grep", "-c", "libledgeragent", f"/proc/{pid}/maps").stdout.strip()
        if mapped.isdigit() and int(mapped) > 0:
            if session.android_ledger_size(app) <= 0:
                raise Off(f"not recorded: the recorder is loaded in {app} but writes no ledger (restart the app)")
        else:
            try:
                session.android_attach(app, say=lambda _line: None)
            except session.Stop as stop:
                why = str(stop).strip().splitlines()[0][:200] if str(stop).strip() else "no reason given"
                if "did not answer within" in why:
                    raise  # (a phone that did not answer: the next action tries again)
                # (a recorder that cannot be attached to this process: said once, later actions pass straight through)
                attached[key] = {"pid": pid, "debuggable": True, "attachable": False, "why": why}
                self.save_state(state)
                raise Off(f"off: the recorder could not be attached to {app} (pid {pid}): {why}; actions are not recorded "
                          "until the app restarts") from None
            self.lines.append(f"attached the recorder to {app} (pid {pid})")
        attached[key] = {"pid": pid, "debuggable": True}
        self.save_state(state)
        return probe

    def suspect(self, entry):
        """After missed markers in this process (entry: its state): None (the step goes on), ("reattach", why) or
        ("dead", why)."""
        misses = entry.get("misses", 0)
        if misses < MISSES or not (entry.get("still") or misses > MISSES):
            return None
        why = f"the markers of the last {misses} actions did not reach the ledger"
        if entry.get("still"):
            why += ", and it did not grow while the step ran (no heartbeat)"
        said = (entry.get("why") or "").partition("; its last error: ")[2]
        if said:
            why += f"; its last error: {said[:160]}"
        return ("dead", why + "; attaching it again did not help") if entry.get("reattached") else ("reattach", why)

    def dead(self, state, entry, app, why):
        """The recorder is not running in this process: said once (this line), and later actions pass straight through
        (passing) until the app's process changes."""
        entry["dead"] = why[:400]
        self.save_state(state)
        self.usage["recorder"] = "not running"
        again = (f"`open {app} --relaunch` through this launcher records again (the app restarts)" if self.platform == "ios"
                 else f"close and open {app} again to record (the next action attaches to the new process)")
        raise Off(f"witness: recorder not running, actions are not recorded; reason: {why}; {again}")

    def not_running(self, state, key, line):
        """The app is not running: the line is said once, and later actions pass straight through quietly (usage.jsonl
        keeps the line each time) until the app runs again (or is opened through the witness)."""
        said = state.setdefault("not_running", {})
        if said.get(key):
            raise Off(line, quiet=True)
        said[key] = time.time()
        self.save_state(state)
        raise Off(line)

    def running(self, state, key):
        """The app runs (again): a later stop is said again."""
        if state.get("not_running", {}).pop(key, None) is not None:
            self.save_state(state)

    def passing(self, state, key, pid):
        """A recorder found not running (dead) in the process `pid` still is: the action passes straight through, and
        nothing is printed again (usage.jsonl says why). A new process: recorded again as usual."""
        entry = state.get("attached", {}).get(key, {})
        if not entry.get("dead"):
            return
        if pid == entry.get("pid"):
            self.usage.update(recorder="not running", passthrough=entry["dead"][:300])
            raise Off(None)
        for name in SUSPECT:
            entry.pop(name, None)
        self.save_state(state)

    def missed(self, state, key, stop, size_now):
        """A step whose marker did not reach the ledger: one more miss in a row, and whether the ledger stood still
        while the step ran (size_now: its size now). Not counted when the app was not in front as the step began."""
        if MISSED not in str(stop) or self.front is None or key not in state.get("attached", {}):
            return
        entry = state["attached"][key]
        try:
            now = size_now()
        except Exception:
            now = None
        def count(current):
            current["misses"] = current.get("misses", 0) + 1
            current["still"] = now is not None and now <= self.front
            current["why"] = str(stop)[:300]

        self.change_entry(state, key, count)

    def change_entry(self, state, key, change):
        """change(entry) applied to the state's entry `key` as it is in the file now, under the lock (a miss counted in a
        step settling in the background, beside the next call's own, adds to it: a merge of two stale copies would keep
        one), and the recorder's suspect marks of the result copied into `state` (and its base, so a later save_state
        does not write them back)."""
        with locked(self.lock_path()):
            now = self.read_state()
            current = now.setdefault("attached", {}).setdefault(key, {})
            change(current)
            write_atomic(self.state_path(), json.dumps(now, indent=1, sort_keys=True) + "\n")
        for target in (state, state.base if isinstance(state, State) else None):
            if target is None:
                continue
            entry = target.setdefault("attached", {}).setdefault(key, {})
            for name in SUSPECT:
                if name in current:
                    entry[name] = copy.deepcopy(current[name])
                else:
                    entry.pop(name, None)

    def marked(self, state, entry):
        """A step whose marker reached the ledger: the recorder is not suspect."""
        if any(name in entry for name in SUSPECT):
            for name in SUSPECT:
                entry.pop(name, None)
            self.save_state(state)

    def auto_prune(self):
        """WITNESS_KEEP=N: bin/witness-prune --keep N for this home, in the background (the action does not wait), at
        most once every PRUNE_EVERY seconds (one stat per action otherwise)."""
        keep = self.env.get("WITNESS_KEEP", "")
        if not keep.isdigit() or int(keep) < 1:
            return
        stamp = self.home / "runs/.pruned"  # (the prune leaves dot names alone)
        try:
            if time.time() - stamp.stat().st_mtime < PRUNE_EVERY:
                return
        except OSError:
            pass
        try:
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.touch()
            with open(stamp.parent / ".prune.log", "a") as log:
                subprocess.Popen([sys.executable, "-I", str(LAB / "bin/witness-prune"), "--home", str(self.home), "--keep", keep, "--yes"],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, env=self.env)
        except OSError:
            pass

    def screencap(self):
        """The step's own pictures through adb's screencap or simctl (the same picture as agent-device's, sooner);
        WITNESS_SCREENCAP=0: through agent-device."""
        return self.env.get("WITNESS_SCREENCAP") != "0"

    def ready_ios(self, app, state):
        """The app's process on the simulator, launched with the recorder (ios_launch, as `open <bundle>` through the
        witness does). A process started some other way (a build and run, agent-device's own open, a crash and
        relaunch) has no recorder, and injecting it means a relaunch, which would change the screen this action was
        meant for: so the action passes through unrecorded, and the line says how to get the recorder."""
        import session
        key = f"{self.udid} {app}"
        attached = state.setdefault("attached", {})
        # (the process of the last step is asked about first: one ps line instead of every process)
        pid = session.ios_recording_pid(app, known=attached.get(key, {}).get("pid"))
        if not pid:
            if not session.ios_app_pid(app):
                self.not_running(state, key, f"not recorded: {app} is not running on the simulator (open it first)")
            self.running(state, key)
            raise Off(f"not recorded: {app} runs without the recorder (it was started some other way): `open {app}` through this "
                      "launcher relaunches it with the recorder (the app restarts)")
        self.running(state, key)
        entry = attached.get(key, {})
        if entry.get("pid") == pid:
            self.passing(state, key, pid)
            verdict = self.suspect(entry)
            if verdict:
                # (attaching again means a relaunch here, which would change the screen this action was meant for)
                self.dead(state, entry, app, verdict[1])
        if session.ios_ledger(app).stat().st_size <= 0:
            raise Off(f"not recorded: the recorder runs in {app} but wrote no ledger (open it again through this launcher)")
        if attached.get(key, {}).get("pid") != pid:
            attached[key] = {"pid": pid, "recorded": True}
            self.save_state(state)
        return pid

    def typed(self):
        """The words of a type or fill command that are the text it types (fill: after its target)."""
        if self.verb == "fill":
            return self.positional[1:]
        return list(self.positional) if self.verb == "type" else []

    def noticed(self, notices):
        """The recorder's own errors in this step's part of the ledger (session.py's notices): said near the top."""
        if notices:
            self.usage["recorder_error"] = notices[0][:300]
            at = 1 if self.lines and self.lines[0].startswith("the app was no longer in front") else 0
            self.lines[at:at] = notices[:1]

    def record_ios(self, state, app, out):
        """A screen action on an iOS simulator: session.py's ios step around it (before picture, marker, the action,
        wait for quiet, settled picture, tape)."""
        import session
        pid = self.ready_ios(app, state)
        began = time.time()
        key = f"{self.udid} {app}"
        size_now = lambda: session.ios_ledger(app).stat().st_size  # noqa: E731
        if ledger_state(session.ios_ledger(app), tail=65536) != "inactive":
            self.front = size_now()
        # the last step's settled picture may serve as this step's "before" (session.py's step decides); it is
        # forgotten now, since this action changes the screen, and kept again only from a step that settles
        entry = state["attached"][key]
        previous = entry.pop("last", None)
        if previous:
            self.save_state(state)
        self.lap("ready")
        session.DEVICE = self.real
        self.usage["run"] = str(out)
        notes, notices, left = [], [], {}

        def perform(_action):
            done = self.run_real(capture=True)
            self.show(done)
            if done.returncode != 0:
                raise CommandFailed(f"the command exited with {done.returncode}")
            self.acted()
            return subprocess.CompletedProcess(done.args, 0, done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace"))

        try:
            printed = session.step("ios", app, out, self.argv, say=notes.append, perform=perform, ocr=self.env.get("WITNESS_FAST") != "1",
                                   tape_env={"TAPE_QA": "1"}, timings=self.timings, typed=self.typed(), notices=notices,
                                   probe={"pid": pid}, previous=previous, left=left, screencap=self.screencap(),
                                   private=state.get("private"))
            self.lap_at = time.time()
            if left:
                entry["last"] = left
                self.save_state(state)
            self.marked(state, entry)
        except BaseException as failure:
            if isinstance(failure, session.Stop):
                self.missed(state, key, failure, size_now)
            if self.discard(out, None):
                self.usage.pop("run", None)
            raise
        # the end of the step: the process (one ps call) and whether the app's last word was "inactive" (the ledger);
        # not after a WITNESS=0 command cut it (what happened since is not this step's to say)
        if self.cut is not None and self.cut.private:
            pass
        elif session.ios_recording_pid(app, known=pid) != pid:
            self.ended("crashed", "its process is gone" + ios_crash_report(app, began))
        elif ledger_state(out / "ledger.jsonl") == "inactive":
            self.ended("left", "the app went inactive: another app, the home screen or a system sheet is in front")
        self.noticed(notices)
        self.lap("end_check")
        return printed, notes

    def ended(self, how, detail):
        """The app was not in front at the end of the step: said first, and kept in usage.jsonl."""
        self.usage["end"], self.usage["end_detail"] = how, detail[:600]
        self.lines.insert(0, f"the app was no longer in front at the end of the step ({how}: {detail[:600]})")

    def run_dir(self):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        verb = re.sub(r"[^\w-]", "_", self.verb) or "action"
        # (a tagged run, development or profiling, goes to runs/.dev: field tools that read runs/* see only QA use)
        base = self.home / "runs" / (".dev" if self.env.get("WITNESS_TAG") else "") / f"{stamp}-{verb}"
        out, number = base, 1
        while True:
            # (made here, so that two calls at once never share a run dir; a step that stops before its action
            # removes it again: discard)
            try:
                out.mkdir(parents=True)
                return out
            except FileExistsError:
                number += 1
                out = base.with_name(f"{base.name}-{number}")

    def discard(self, out, early):
        """A step that stopped before the action (a locked phone, the Mac's memory) leaves no run dir: its "before"
        picture goes, and the dir if nothing else is in it. True: the dir is gone."""
        try:
            if early is not None:
                import session
                if isinstance(early, session.Screencap):
                    early.kill()  # (a picture no longer wanted: stopped, since the phone may not be answering)
                else:
                    try:
                        # (agent-device's own daemon writes its picture: waited for, so none comes after the cleanup)
                        early.communicate(timeout=max(0.5, early.started + session.TIMEOUT["screenshot"] - time.time()))
                    except subprocess.TimeoutExpired:
                        early.kill()
            if (out / "action.txt").exists():
                return False
            for name in ("before.png", "before.png.part", "before.t", "before.ocr.json"):
                (out / name).unlink(missing_ok=True)
            if out.is_dir() and not any(out.iterdir()):
                out.rmdir()
            if out.parent.is_dir() and not any(out.parent.iterdir()):
                out.parent.rmdir()  # (the runs folder, made for this picture)
            return not out.exists()
        except (OSError, ValueError):
            return False

    def summarize(self, printed, out):
        """The lines to print for a written tape: tape.py's QA summary (TAPE_QA=1), when it gave one."""
        tape = (out / "tape.txt").read_text()
        recorded = f"recorded: {out}/tape.txt ({len(tape.splitlines())} lines)"
        summary = [line for line in printed.splitlines() if line.strip()]
        full = (tape.strip() and tape.strip() in printed) or len(summary) > SUMMARY_LINES
        if not summary or full:
            return [recorded]
        return [line[len(PREFIX):] if line.startswith(PREFIX) else line for line in summary] + [recorded]

    # -- the commands ----------------------------------------------------------------------------------------

    def record(self):
        """A screen action: the step around it (the command runs inside it, as its action)."""
        self.lap("startup")
        import session
        problem = self.configured()
        if problem:
            raise Off(problem)
        self.lap("import_config")
        state = self.load_state()
        app = self.app(state)
        if not app:
            raise Off("off: no app yet: set WITNESS_APP, or open the app through this launcher (actions are not recorded)")
        self.usage["app"] = app
        self.auto_prune()
        out = self.run_dir()
        if self.platform == "ios":
            try:
                printed, notes = self.record_ios(state, app, out)
            except BaseException:
                self.discard(out, None)  # (the run dir made for it, when the step stopped before the action)
                raise
            return self.recorded(printed, notes, out)
        key = f"{self.serial} {app}"
        if state.get("attached", {}).get(key, {}).get("dead"):
            # (a recorder found not running: one pidof says whether the app is still that process; adb not answering
            # counts as yes)
            try:
                done = self.adb("shell", "pidof", "-s", app)
                pid = done.stdout.strip() if done.returncode == 0 or not done.stderr.strip() else state["attached"][key].get("pid")
            except session.Stop:
                pid = state["attached"][key].get("pid")
            try:
                self.passing(state, key, pid)
            except Off:
                self.discard(out, None)  # (the run dir made for it)
                raise
        elif state.get("not_running", {}).get(key):
            # (said not running: one pidof says whether it runs now, before any picture; adb not answering or a
            # process found: the check below as usual)
            try:
                done = self.adb("shell", "pidof", "-s", app)
            except session.Stop:
                done = None
            if done is not None and not done.stdout.strip() and not done.stderr.strip():
                self.discard(out, None)
                self.not_running(state, key, f"not recorded: {app} is not running (open it first)")
        # The "before" picture is taken while the phone is checked, unless the last step's settled picture may
        # serve (that takes the check's answer). A step that stops before the action deletes it again.
        known = state.get("attached", {}).get(key, {})
        last = known.get("last") or {}
        early = None
        if known.get("debuggable") is not False and not 0 <= time.time() - last.get("at", 0) <= session.REUSE_SECONDS:
            out.mkdir(parents=True, exist_ok=True)
            if self.screencap():
                early = session.Screencap(out / "before.png")
            else:
                early = subprocess.Popen([self.real, "screenshot", str(out / "before.png")], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         env=self.child_env())
                early.started = time.time()
        try:
            probe = self.ready(app, state)
        except BaseException:
            self.discard(out, early)
            raise
        if not probe["off"] and app in (probe["focus"] or ""):
            self.front = probe["size"]
        # the last step's settled picture may serve as this step's "before"; it is forgotten now, since this action
        # changes the screen, and kept again only from a step that settles
        entry = state["attached"][key]
        previous = entry.pop("last", None)
        if previous:
            self.save_state(state)
        self.lap("ready")
        session.DEVICE = self.real
        self.usage["run"] = str(out)
        notes, left, notices = [], {}, []

        def perform(_action):
            done = self.run_real(capture=True)
            self.show(done)
            if done.returncode != 0:
                raise CommandFailed(f"the command exited with {done.returncode}")
            self.acted()
            return subprocess.CompletedProcess(done.args, 0, done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace"))

        try:
            end = {}
            printed = session.step("android", app, out, self.argv, say=notes.append, perform=perform,
                                   ocr=self.env.get("WITNESS_FAST") != "1", tape_env={"TAPE_QA": "1"},
                                   timings=self.timings, probe=probe, previous=previous, left=left, before_shot=early,
                                   screencap=self.screencap(), ended=end, typed=self.typed(), notices=notices,
                                   private=state.get("private"))
            if end:
                self.ended(end["how"], end["detail"])
            self.noticed(notices)
            self.lap_at = time.time()
            if left:
                entry["last"] = left
                self.save_state(state)
            self.marked(state, entry)
        except BaseException as failure:
            if isinstance(failure, session.Stop):
                self.missed(state, key, failure, lambda: session.android_ledger_size(app))
            if self.discard(out, early):
                self.usage.pop("run", None)
            raise
        return self.recorded(printed, notes, out)

    def recorded(self, printed, notes, out):
        """The lines for a step that ran: the tape's summary and path, and one remark of the step's."""
        if not (out / "tape.txt").exists():
            last = [line for line in printed.splitlines() if line.strip()][-1:] or ["no output"]
            raise RuntimeError(f"tape.py wrote no tape: {last[0][:200]}")
        self.usage["tape_chars"] = len((out / "tape.txt").read_text())
        *summary, recorded = self.summarize(printed, out)
        self.usage["qa"] = [line[:200] for line in summary]  # (tape.py's QA summary, for a tally of the usage lines)
        # the summary as far as there is room, the tape's path always, and one remark of the step's (a woken
        # screen, another window in front) if it made one
        room = MAX_LINES - len(self.lines) - 1 - (1 if notes else 0)
        self.lines += summary[:room] + [recorded] + notes[:1]
        self.lap("summarize")

    def screenshot(self):
        """A screenshot passes through; if the app was still drawing around it, say so."""
        import session
        before = -1
        ios = self.platform == "ios"
        try:
            if self.configured() is None:
                state = self.load_state()
                app = self.app(state)
                known = state.get("attached", {}).get(f"{self.device} {app}", {})
                if app and ios and known.get("recorded") and known.get("pid") == session.ios_recording_pid(app):
                    before = session.ios_ledger(app).stat().st_size
                elif app and not ios and known.get("debuggable"):
                    before = session.android_ledger_size(app)
        except (session.Stop, OSError) as failure:
            # (the drawing check is skipped; the screenshot itself still runs)
            self.lines.append(f"could not check whether the app was drawing: {str(failure)[:200]}")
            before = -1
        began = time.time()
        self.run_real(capture=False)
        if before > 0:
            time.sleep(max(0.0, 0.5 - (time.time() - began)))
            try:
                if session.ios_moved_since(app, before) if ios else session.android_moved_since(app, before):
                    self.lines.append("warning: the app was still drawing when this screenshot was taken (it may show a moment mid-change)")
            except session.Stop as failure:
                self.lines.append(f"could not check whether the app was drawing: {str(failure)[:200]}")

    def opened(self):
        """open <package>: remember the package (WITNESS_APP unset: the app the actions are recorded in). iOS simulator:
        the app is launched with the recorder first (unless it already runs with it), so open finds it running."""
        bundle = self.positional[0] if self.positional and PACKAGE.match(self.positional[0]) else ""
        if self.platform == "ios" and bundle and self.configured() is None:
            return self.opened_ios(bundle)
        self.run_real(capture=False)
        if self.result.returncode == 0 and self.home is not None and self.positional and PACKAGE.match(self.positional[0]):
            state = self.load_state()
            forgot = self.forget_not_running(state, self.positional[0])
            if forgot or state.get("app") != self.positional[0]:
                state["app"] = self.positional[0]
                self.save_state(state)

    def forget_not_running(self, state, app):
        """open <app> went through: a later "not running" is said again. Whether anything was forgotten."""
        said = state.get("not_running", {})
        keys = [key for key in said if key.endswith(f" {app}")]
        for key in keys:
            del said[key]
        return bool(keys)

    def opened_ios(self, bundle):
        import session
        failed = False
        if not session.ios_recording_pid(bundle):
            try:
                pid = session.ios_launch(bundle, say=lambda _line: None)
                self.lines.append(f"launched {bundle} with the recorder (pid {pid})")
            except session.Stop as stop:
                failed = True
                self.lines.append(f"not recorded: {bundle} could not be launched with the recorder: {str(stop)[:200]}")
        self.run_real(capture=False)
        if self.result.returncode != 0:
            return
        state = self.load_state()
        forgot = self.forget_not_running(state, bundle)
        if forgot or state.get("app") != bundle:
            state["app"] = bundle
            self.save_state(state)
        if not failed and not session.ios_recording_pid(bundle):
            # (open --relaunch, for one, starts the app again without the recorder)
            try:
                pid = session.ios_launch(bundle, say=lambda _line: None)
                self.lines = [f"relaunched {bundle} with the recorder (pid {pid}) after open started it without: the app restarted, "
                              "take a new snapshot"]
            except session.Stop as stop:
                self.lines = [f"not recorded: {bundle} could not be relaunched with the recorder: {str(stop)[:200]}"]

    # -- the [tape] lines, last.txt, usage.jsonl ------------------------------------------------------------------

    def tape_streams(self):
        """Where the [tape] lines go: WITNESS_OUT=stderr (the default), stdout, or both.

        The rule for stdout: the lines go there only after a screen action (whose stdout is the driver's short account
        of what it did), when the witness saw that stdout (it captured it) and it is not machine-readable (it does not
        start with "{" or "["), and the command did not ask for JSON (--json, --json=..., --format/--output json).
        Never after a read-only command (snapshot, get, find ... exists, screenshot, open, ...: their stdout is data a
        tool may parse, and the witness lets it through unseen). Otherwise they go to stderr, so that a parser of the
        command's stdout never meets them. (`witness last` prints its own answer on stdout.)"""
        wanted = (self.env.get("WITNESS_OUT") or "stderr").strip().lower()
        if wanted not in ("stdout", "both") or not self.stdout_safe():
            return [sys.stderr]
        return [sys.stdout] if wanted == "stdout" else [sys.stderr, sys.stdout]

    def wants_stdout(self):
        return (self.env.get("WITNESS_OUT") or "").strip().lower() in ("stdout", "both")

    def stdout_safe(self):
        if not is_action(self.verb, self.positional) or asked_json(self.argv):
            return False
        seen = self.result.stdout if self.result is not None else None
        return isinstance(seen, bytes) and seen.lstrip()[:1] not in (b"{", b"[")

    def emit(self, lines):
        for stream in self.tape_streams():
            for line in lines:
                print(PREFIX + line, file=stream)
            stream.flush()

    def final_lines(self, recording):
        self.lines = self.lines[:MAX_LINES]
        if self.cut is not None and self.cut.early:
            self.lines.insert(0, "the next action came before the screen settled: this step ended there (its final picture "
                                 "is the screen then, its tape ends at that action's marker)")
        if recording and self.env.get("WITNESS_TIMING") == "1":
            self.lines.append("timing (ms): " + " ".join(f"{name}={ms}" for name, ms in self.timings.items()))
        return self.lines

    def write_last(self, lines):
        """<home>/last.txt: the latest step's [tape] lines and run dir (a step that began earlier and ends later, in the
        background, does not replace a later one's)."""
        if self.home is None:
            return
        try:
            path = self.home / "last.txt"
            header = (f"step: {self.verb}  run: {self.usage.get('run') or '-'}  mode: {self.mode()}  "
                      f"at: {time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(self.began))}  started: {self.began:.6f}")
            with locked(self.lock_path()):
                try:
                    found = re.search(r"started: ([\d.]+)", path.read_text().partition("\n")[0])
                    if found and float(found.group(1)) > self.began:
                        return
                except OSError:
                    pass
                write_atomic(path, header + "\n" + "".join(PREFIX + line + "\n" for line in lines))
        except Exception:  # noqa: BLE001 (nothing the witness does may change the command's outcome)
            pass

    def log_usage(self, waited=None):
        """usage.jsonl: seconds_added is the time the caller waited beyond the command (async: until its call returned;
        seconds_background: the step's whole time beyond the command)."""
        try:
            whole = time.time() - self.began - self.command_seconds
            self.usage.update({"seconds_added": round(whole if waited is None else waited, 2),
                               "seconds_command": round(self.command_seconds, 2),
                               "lines_printed": len(self.lines), "error": self.error,
                               "phases_ms": self.timings, "mode": self.mode()})
            if self.mode() == "async":
                self.usage["seconds_background"] = round(whole, 2)
                self.usage["cut"] = bool(self.cut is not None and self.cut.early)
            if self.cut_wait:
                self.usage["seconds_cut_wait"] = round(self.cut_wait, 3)
            self.usage.setdefault("tape_chars", 0)
            if self.home is not None:
                log = self.home / "usage.jsonl"
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "a") as target:
                    target.write(json.dumps(self.usage) + "\n")
        except Exception:
            pass

    # -- WITNESS_WAIT=async: the step in a background process ---------------------------------------------------
    #
    # The call forks before any work (no thread runs yet). The child, the background process, leaves the caller's
    # session and stdio and does what a sync call does (the checks, the "before" picture, the marker, the step), except
    # that the driver's command is run by the caller's process, on the child's word, over a pipe: its output goes to
    # the caller unchanged, and the child gets it (for action.txt). Once the command ran and the step goes on (acted),
    # the child writes its report (<home>/.witness-steps/<id>.json, "pending") and tells the caller, which prints
    # the finished steps' lines not yet printed and a "pending" line, and exits with the command's exit code. A call
    # that stops before the action (off, not recorded) or whose command failed gives its lines to the caller at once.
    #
    # The next action (or open) cuts a pending step: it writes <id>.cut; the background process sees it within 0.02 s
    # (session.Cut): its waits end, its final picture is taken again unless taken after the cut, and once that picture
    # is fixed it writes <id>.ack. The next call waits for the .ack only just before its own driver runs, at most
    # CUT_WAIT from the cut (its own "before" picture and checks run meanwhile). The cut step's ledger ends at the next
    # marker (session.trim_at_next_marker). Its report becomes "done" with its lines; each finished report is printed
    # once (taken under the lock, marked printed), at the start of a later call's [tape] lines or by `witness last`.

    def mode(self):
        """async (the default) or sync (WITNESS_WAIT=sync)."""
        return "sync" if (self.env.get("WITNESS_WAIT") or "").strip().lower() == "sync" else "async"

    def steps_dir(self):
        return self.home / ".witness-steps"

    def reports(self):
        found = []
        folder = self.steps_dir()
        if not folder.is_dir():
            return found
        for path in sorted(folder.glob("*.json")):
            try:
                found.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        return found

    def save_report(self, report):
        write_atomic(self.steps_dir() / f"{report['id']}.json", json.dumps(report) + "\n")

    def settling(self, report):
        return (report.get("status") == "pending" and alive(report.get("pid"))
                and time.time() - report.get("started", 0) < STEP_AGE)

    def cut_pending(self, private=False):
        """This call changes the screen: every step still settling in the background ends now. private: a WITNESS=0
        command (the step keeps its ledger up to this moment: session.Cut)."""
        if self.home is None or not self.steps_dir().is_dir():
            return
        try:
            for report in self.reports():
                if self.settling(report):
                    cut = self.steps_dir() / f"{report['id']}.cut"
                    if not cut.exists():
                        write_atomic(cut, json.dumps({"at": time.time(), "pid": os.getpid(), "verb": self.verb, "private": private}) + "\n")
                    self.cuts.append((self.steps_dir() / f"{report['id']}.ack", report))
            if self.cuts:
                self.cut_at = time.time()
        except OSError:
            pass

    def await_cut(self, longest=CUT_WAIT):
        """(just before the driver runs) The cut steps' final pictures, waited for at most `longest` from the cut. The
        reports of the steps whose picture was not fixed by then."""
        if not self.cuts:
            return []
        began = time.time()
        while time.time() < self.cut_at + longest and not all(ack.exists() for ack, _ in self.cuts):
            time.sleep(0.01)
        self.cut_wait += time.time() - began
        missing = [report for ack, report in self.cuts if not ack.exists()]
        self.cuts = []
        return missing

    # -- WITNESS=0: a command that opens, acts on or leaves a private screen ----------------------------------------
    #
    # Nothing is recorded for it, and nothing recorded may show what it shows. The recorder in the app records on
    # between commands (Android: into the ledger on the phone; the simulator: into the ledger under runs/.ledgers), so:
    # every step still settling in the background is cut first and its final picture waited for (PRIVATE_WAIT; a step
    # that has none by then is stopped, its unfinished pictures removed) before the command runs; a step cut so keeps
    # its ledger up to the cut (session.Cut private); and the steps soon after keep their ledgers only from their own
    # markers on (session.step's private: the windows kept in the state here).

    def private(self):
        self.began = time.time()
        self.cut_pending(private=True)
        missing = self.await_cut(PRIVATE_WAIT)
        if missing:
            self.stop_uncut(missing)
        window = self.private_window()
        try:
            self.run_real(capture=False)
        finally:
            if window:
                self.private_window(window)
        return self.exit_code()

    def stop_uncut(self, reports):
        """Steps cut by a WITNESS=0 command whose final pictures are still not fixed: stopped now, before the command
        runs (their process groups: the background process left its caller's session, so its own adb and launcher
        calls go too), their unfinished pictures removed, their reports done (not recorded)."""
        for report in reports:
            pid = report.get("pid")
            try:
                if isinstance(pid, int) and pid > 1 and pid != os.getpid():
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
                    else:
                        os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            deadline = time.time() + 1.0
            while alive(pid) and time.time() < deadline:
                time.sleep(0.01)
            if report.get("run"):
                for name in ("final.png", "final.check.png", "final.ocr.json"):
                    try:
                        (Path(report["run"]) / name).unlink(missing_ok=True)
                    except OSError:
                        pass
            report.update(status="done", printed=False,
                          lines=["not recorded: a WITNESS=0 command came before this step's final picture was taken: "
                                 "the step was stopped there"])
            try:
                self.save_report(report)
            except OSError:
                pass

    def private_window(self, began=None):
        """Kept in the state for the steps after it: when this WITNESS=0 command began (began None: now; returned) or
        ended (now), on the Mac's clock and on the simulator recorder's (CLOCK_UPTIME_RAW). Nothing in a home not made
        yet (nothing was recorded there; None)."""
        if not self.home.is_dir():
            return None
        clock = getattr(time, "CLOCK_UPTIME_RAW", time.CLOCK_MONOTONIC)
        now = (time.time(), time.clock_gettime(clock))
        try:
            state = self.load_state()
            windows = [window for window in state.get("private", []) if isinstance(window, list) and len(window) == 4]
            if began is None:
                began = [now[0], None, now[1], None]
                windows.append(began)
            else:
                for window in windows:
                    if window[0] == began[0] and window[2] == began[2]:
                        window[1], window[3] = now
            state["private"] = windows[-PRIVATE_KEEP:]
            self.save_state(state)
        except Exception:  # noqa: BLE001 (nothing the witness does may change the command's outcome)
            pass
        return began

    def take_finished(self):
        """The background steps that finished and were not printed yet, oldest first, now marked printed (under the
        lock: each is printed once). A step whose process is gone without its report is said lost."""
        if self.home is None or not self.steps_dir().is_dir():
            return []
        taken = []
        try:
            with locked(self.lock_path()):
                reports = self.reports()
                for report in reports:
                    if report.get("printed") or self.settling(report):
                        continue
                    if report.get("status") != "done":
                        report["status"] = "lost"
                        report["lines"] = ["error: the step's background process ended without its lines (not recorded)"]
                    report["printed"] = True
                    self.save_report(report)
                    taken.append(report)
                printed = [report for report in reports if report.get("printed")]
                for report in printed[:-KEEP_REPORTS]:
                    for suffix in (".json", ".cut", ".ack"):
                        (self.steps_dir() / f"{report['id']}{suffix}").unlink(missing_ok=True)
        except OSError:
            pass
        return taken

    def earlier_lines(self):
        return [line for report in self.take_finished() for line in labelled(report)]

    def tell(self, message):
        try:
            self.outbox.write(json.dumps(message).encode() + b"\n")
            self.outbox.flush()
        except (OSError, ValueError):
            pass

    def listen(self):
        try:
            raw = self.inbox.readline()
            return json.loads(raw) if raw else None
        except (OSError, ValueError):
            return None

    def run_by_caller(self, capture):
        """(the background process) The driver's command, run by the caller's process."""
        self.tell({"run": bool(capture)})
        reply = self.listen()
        if not reply or "code" not in reply:
            self.result = subprocess.CompletedProcess(self.argv, 1, b"" if capture else None, b"" if capture else None)
            raise CommandFailed("the caller's process ended before the command ran")
        decode = lambda text: base64.b64decode(text) if text is not None else None  # noqa: E731
        self.result = subprocess.CompletedProcess(self.argv, reply["code"], decode(reply.get("out")), decode(reply.get("err")))
        self.command_seconds = reply.get("seconds", 0.0)
        return self.result

    def acted(self):
        """The command ran and the step goes on. Async: from here the step settles in the background, and the caller's
        process is let go (sync: nothing)."""
        if self.outbox is None or self.report is not None:
            return
        import session
        step = f"{time.time_ns():020d}-{os.getpid()}"
        folder = self.steps_dir()
        folder.mkdir(parents=True, exist_ok=True)
        cut, ack = folder / f"{step}.cut", folder / f"{step}.ack"
        self.cut = session.CUT = session.Cut(on_fixed=lambda _early: ack.touch())

        def follow():
            while not self.cut.is_set():
                if cut.exists():
                    try:
                        private = json.loads(cut.read_text()).get("private", False) is not False
                    except (OSError, ValueError, AttributeError):
                        private = True  # (a cut that cannot be read: as a WITNESS=0 one, which keeps less)
                    self.cut.set(private=private)
                    return
                time.sleep(0.02)

        threading.Thread(target=follow, daemon=True).start()
        self.report = {"id": step, "verb": self.verb, "run": self.usage.get("run"), "pid": os.getpid(), "started": self.began,
                       "status": "pending", "lines": [], "printed": False}
        try:
            self.save_report(self.report)
        except OSError as failure:
            # (no report: the caller waits for the step, as in sync mode)
            self.report = None
            self.lines.append(f"error: async: the step's report could not be written ({failure}): waited for it")
            return
        self.write_last([f"pending: the step still settles (async): {self.usage.get('run')}"])
        self.tell({"pending": {"run": self.usage.get("run"), "id": step}})

    def main_async(self):
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            from_child, to_caller = os.pipe()
            from_caller, to_child = os.pipe()
            pid = os.fork()
        except OSError:
            return self.main_sync(True)  # (no background process: as a sync call)
        if pid == 0:
            try:
                os.close(from_child)
                os.close(to_child)
                self.background(to_caller, from_caller)
            finally:
                os._exit(0)
        os.close(to_caller)
        os.close(from_caller)
        return self.caller(pid, os.fdopen(from_child, "rb"), os.fdopen(to_child, "wb"))

    def caller(self, pid, inbox, outbox):
        """(the caller's process) Runs the driver's command when the background process asks, prints the lines, exits."""
        own, pending = None, None
        while True:
            try:
                raw = inbox.readline()
                message = json.loads(raw) if raw else None
            except (OSError, ValueError):
                message = None
            if not message:
                break
            if "run" in message:
                capture = bool(message["run"])
                self.run_real(capture=capture)
                if capture:
                    self.show(self.result)
                encode = lambda data: base64.b64encode(data).decode() if data is not None else None  # noqa: E731
                reply = {"code": self.result.returncode, "out": encode(self.result.stdout), "err": encode(self.result.stderr),
                         "seconds": self.command_seconds}
                try:
                    outbox.write(json.dumps(reply).encode() + b"\n")
                    outbox.flush()
                except OSError:
                    pass
            elif "pending" in message:
                pending = message["pending"]
                break
            elif "final" in message:
                own = message["final"]
                break
        if self.result is None:
            self.run_real(capture=False)
        if own is None and pending is None:
            own = ["error: the witness's background process ended without a word (not recorded)"]
        lines = self.earlier_lines() + (own if own is not None else
                                        [f"pending: {pending.get('run')} settles in the background (async): its lines come with "
                                         "the next witness command, or `witness last --wait`"])
        self.emit(lines)
        try:
            outbox.write(json.dumps({"waited": round(time.time() - self.began - self.command_seconds, 2),
                                     "cut_wait": self.cut_wait}).encode() + b"\n")
            outbox.close()
        except OSError:
            pass
        if pending is None:
            # (its usage line follows at once: waited for, briefly, so the call ends after it)
            deadline = time.time() + 2.0
            while time.time() < deadline:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                time.sleep(0.005)
        return self.exit_code()

    def background(self, to_caller, from_caller):
        """(the background process)"""
        try:
            os.setsid()
            null = os.open(os.devnull, os.O_RDWR)
            for fd in (0, 1, 2):
                os.dup2(null, fd)
            if null > 2:
                os.close(null)
        except OSError:
            pass
        self.outbox, self.inbox = os.fdopen(to_caller, "wb"), os.fdopen(from_caller, "rb")
        self.act(True)
        if self.result is None:
            capture = self.wants_stdout()
            try:
                self.run_real(capture=capture)
            except CommandFailed:
                pass
        lines = self.final_lines(True)
        if self.report is None:
            self.tell({"final": lines})
        self.write_last(lines)
        said = self.listen() or {}
        waited = said.get("waited")
        self.cut_wait = said.get("cut_wait") or 0.0  # (the caller's process waited for the steps it cut)
        self.log_usage(waited=waited if isinstance(waited, (int, float)) else None)
        if self.report is not None:
            self.report.update(status="done", lines=lines, cut=bool(self.cut is not None and self.cut.early))
            try:
                self.save_report(self.report)
            except OSError:
                pass

    # -- witness last ----------------------------------------------------------------------------------------

    def last(self):
        """`witness last [--wait]`: the finished steps' lines not printed yet (each once, labelled), else the latest
        step's (last.txt); --wait: first waits for a step still settling (at most LAST_WAIT). On stdout."""
        if self.home is None:
            print(PREFIX + f"error: {self.home_source}", file=sys.stderr)
            return 2
        if "--wait" in self.argv:
            deadline = time.time() + LAST_WAIT
            while time.time() < deadline and any(self.settling(report) for report in self.reports()):
                time.sleep(0.05)
        out = [PREFIX + line for line in self.earlier_lines()]
        if not out:
            try:
                out = (self.home / "last.txt").read_text().splitlines()
            except OSError:
                pass
        out += [f"{PREFIX}pending: {report.get('run')} still settles in the background" for report in self.reports() if self.settling(report)]
        if not out:
            print(PREFIX + "no step yet", file=sys.stderr)
            return 1
        print("\n".join(out))
        return 0

    # -- the call --------------------------------------------------------------------------------------------

    def act(self, recording):
        """The witness's part of the call (the driver's command runs in it, or after it: main_sync)."""
        try:
            sys.path.insert(0, str(LAB))
            import session
            session.configure(self.env)
            if recording:
                self.usage = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": self.label, "lead": self.label, "serial": self.device, "platform": self.platform,
                              "app": self.env.get("WITNESS_APP", ""), "verb": self.verb}
                if self.env.get("WITNESS_TAG"):
                    self.usage["tag"] = self.env["WITNESS_TAG"]
                self.record()
            elif self.verb == "screenshot":
                self.screenshot()
            elif self.verb == "open":
                self.opened()
        except Off as off:
            if off.args and off.args[0] and not off.quiet:
                self.lines.append(off.args[0])
            self.error = off.args[0] if off.args and off.args[0] else "off"
        except CommandFailed as failed:
            self.error = str(failed)
        except BaseException as failure:  # noqa: B902 (nothing may change the command's outcome)
            text = str(failure) if type(failure).__name__ == "Stop" else f"{type(failure).__name__}: {failure}"
            if isinstance(failure, subprocess.CalledProcessError):
                text = f"{' '.join(map(str, failure.cmd[-4:]))} exited with {failure.returncode}"
            self.error = text.strip().splitlines()[0][:300] if text.strip() else type(failure).__name__
            prefix = "not recorded: " if type(failure).__name__ == "Stop" else "error: "
            self.lines = [line for line in self.lines if not line.startswith("recorded")] + [prefix + self.error]

    def main_sync(self, recording):
        self.act(recording)
        if self.result is None:
            # (captured only when the lines may go to stdout: the witness must see the output first)
            capture = recording and self.wants_stdout()
            self.run_real(capture=capture)
            if capture:
                self.show(self.result)
        lines = self.final_lines(recording)
        self.emit(self.earlier_lines() + lines)
        if recording:
            self.write_last(lines)
            self.log_usage()
        return self.exit_code()

    # -- the witness's own commands ---------------------------------------------------------------------------

    def own_command(self):
        """doctor, last, prune, legend or help: `witness <command> ...`, or the word alone as the first argument when the
        real launcher has no verb of that name (driver_has); else None. `witness` alone, `witness --help`, or a word
        that is none of them after `witness`: help (an unknown word: "unknown"). No real launcher set: `--help`, `-h`
        or no argument at all are the witness's help too."""
        asks_help = "--help" in self.argv or "-h" in self.argv
        if self.verb == "witness":
            if not self.positional:
                return "help"
            word = self.positional[0]
            if word not in OWN:
                return "unknown"
            return "help" if asks_help and word != "prune" else word
        if self.argv[:1] and self.argv[0] in OWN and self.argv[0] != "help" and self.env.get("WITNESS") != "0" \
                and not self.driver_has(self.argv[0]):
            return self.argv[0]
        if not self.real and (not self.argv or self.argv[0] in ("--help", "-h")):
            return "help"
        return None

    def driver_has(self, verb):
        """Whether the real launcher has a verb of this name: in its `help commands` catalog (agent-device's: the
        indented names under "Commands:"), else anywhere as a word in its --help; when neither can be read, yes (the
        word goes to the launcher, as it always did). No launcher set: no."""
        if not self.real:
            return False
        for args in (["help", "commands"], ["--help"]):
            try:
                done = subprocess.run([self.real, *args], capture_output=True, text=True, timeout=15, env=self.child_env(),
                                      stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired):
                continue
            text = (done.stdout or "") + (done.stderr or "")
            if done.returncode != 0:
                continue
            if args[0] == "help":
                if "Commands:" not in text:
                    continue
                return verb in re.findall(r"(?m)^ {2}([A-Za-z][\w-]*)", text.split("Commands:", 1)[1])
            return re.search(rf"(?<![\w-]){re.escape(verb)}(?![\w-])", text) is not None
        return True

    def own(self, command):
        if command == "doctor":
            return doctor(self)
        if command == "last":
            return self.last()
        if command == "legend":
            return self.legend()
        if command in ("help", "unknown"):
            if command == "unknown":
                print(PREFIX + f"error: no witness command {self.positional[0]!r} (doctor, last, prune, legend, help)", file=sys.stderr)
            print(HELP, file=sys.stdout if command == "help" else sys.stderr)
            return 0 if command == "help" else 2
        return self.prune(command)

    def legend(self):
        """`witness legend`: LEGEND.txt, the tape's notation, on stdout."""
        try:
            text = (LAB / "LEGEND.txt").read_text()
        except OSError as failure:
            print(PREFIX + f"error: {LAB / 'LEGEND.txt'}: {failure.strerror or failure}", file=sys.stderr)
            return 2
        print(text, end="" if text.endswith("\n") else "\n")
        return 0

    def prune(self, word):
        """`witness prune ...`: bin/witness-prune on this home (unless --home, --label or --lead is given), a dry run unless
        --yes."""
        rest = self.argv[self.argv.index(word) + 1:]
        script = LAB / "bin/witness-prune"
        if self.home is None or not script.is_file():
            print(PREFIX + "error: " + (self.home_source if self.home is None else f"{script} is not in this tree"), file=sys.stderr)
            return 2
        named = any(arg.split("=", 1)[0] in ("--home", "--label", "--lead") for arg in rest)
        return subprocess.run([sys.executable, "-I", str(script), *([] if named else ["--home", str(self.home)]), *rest],
                              env=self.env).returncode

    # -- the call --------------------------------------------------------------------------------------------

    def main(self):
        if not self.real:
            command = self.own_command()
            if command:
                return self.own(command)
            print(PREFIX + "error: set AGENT_DEVICE_REAL to the real agent-device launcher", file=sys.stderr)
            return 127
        try:
            if Path(self.real).resolve() in (Path(__file__).resolve(), (LAB / "bin/witness").resolve()):
                print(PREFIX + "error: AGENT_DEVICE_REAL points at the witness itself", file=sys.stderr)
                return 127
        except OSError:
            pass
        command = self.own_command()
        if command:
            return self.own(command)
        if self.env.get("WITNESS") == "0" and not self.env.get("WITNESS_INNER") and self.home is not None:
            return self.private()
        if self.env.get("WITNESS") == "0" or informational(self.argv):
            self.run_real(capture=False)
            return self.exit_code()
        self.began = time.time()
        recording = is_action(self.verb, self.positional)
        if recording or self.verb == "open":
            self.cut_pending()
        if recording and self.mode() == "async" and self.home is not None:
            return self.main_async()
        return self.main_sync(recording)


# -- witness doctor ------------------------------------------------------------------------------------------------

def writable(folder):
    """Whether `folder` could be made and written: the nearest folder that exists on its way can be written (nothing is
    made here)."""
    path = Path(folder)
    while not path.exists():
        if path.parent == path:
            return False
        path = path.parent
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


PREBUILT = LAB / "android/prebuilt.sha256"


def prebuilt_list(path=None):
    """{tree path: sha256} of android/prebuilt.sha256 (lines `<sha256>  <path>`, # comments); {} when it is not there."""
    listed = {}
    try:
        text = (path or PREBUILT).read_text()
    except OSError:
        return listed
    for line in text.splitlines():
        found = re.fullmatch(r"([0-9a-f]{64})\s+\*?(\S+)", line.strip())
        if found:
            listed[found.group(2)] = found.group(1)
    return listed


def prebuilt(say):
    """witness doctor: the recorder's prebuilt files against the SHA-256 list the release ships (android/prebuilt.sha256).
    A file that differs is a warning, not a failure: a rebuild of your own (android/attach/build.sh) differs too."""
    import hashlib
    listed = prebuilt_list()
    if not listed:
        say("warn", "prebuilt", f"no SHA-256 list ({PREBUILT.relative_to(LAB)}): the prebuilt recorder files are not checked")
        return
    differ, missing = [], []
    for name, digest in sorted(listed.items()):
        try:
            if hashlib.sha256((LAB / name).read_bytes()).hexdigest() != digest:
                differ.append(Path(name).name)
        except OSError:
            missing.append(Path(name).name)
    if differ or missing:
        say("warn", "prebuilt", "; ".join(([f"differ from {PREBUILT.name}: {', '.join(differ)}"] if differ else [])
                                         + ([f"missing: {', '.join(missing)}"] if missing else [])),
            "fine after a rebuild of your own (android/attach/build.sh); otherwise get the release's files again")
    else:
        say("ok", "prebuilt", f"{len(listed)} files match {PREBUILT.relative_to(LAB)}")


def doctor(witness):
    """`witness doctor [--package <id>] [--platform android|ios]`: one line per check of this machine's setup (ok, FAIL:
    required, warn: optional), each failure with a fix; exit 1 when a required check failed. Changes no device state:
    adb is only asked (version, devices, getprop, pm path, pidof, run-as <id> id -u), the launcher only --version, and
    no folder is made."""
    env, failed = witness.env, []
    sys.path.insert(0, str(LAB))
    import session
    session.configure(env)

    def say(status, name, text, fix=None):
        if status == "FAIL":
            failed.append(name)
        print(f"{status:<4}  {name}: {text}" + (f"  (fix: {fix})" if fix and status != "ok" else ""), flush=True)

    def ask(command, timeout=10):
        """(exit code, stdout, stderr) of a command; (None, "", why) when it could not run or did not answer."""
        try:
            done = session.run(command, timeout=timeout)
            return done.returncode, done.stdout or "", done.stderr or ""
        except session.Stop as stop:
            return None, "", str(stop)
        except OSError as failure:
            return None, "", failure.strerror or str(failure)

    version = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info >= (3, 9):
        say("ok", "python", f"{version} ({sys.executable})")
    else:
        say("FAIL", "python", f"{version} ({sys.executable})", "Python 3.9 or later")
    try:
        import numpy
        say("ok", "numpy", numpy.__version__)
    except ImportError:
        say("FAIL", "numpy", f"not importable by {sys.executable} -I (tape.py needs it)",
            f"{sys.executable} -m pip install numpy (the witness runs Python with -I: user site-packages are not seen)")
    try:
        import PIL
        say("ok", "pillow", getattr(PIL, "__version__", "importable"))
    except ImportError:
        say("FAIL", "pillow", f"not importable by {sys.executable} -I (the step's pictures need it)",
            f"{sys.executable} -m pip install Pillow (the witness runs Python with -I: user site-packages are not seen)")
    setup = witness.setup
    if setup.problem:
        say("FAIL", "config", f"not read: {setup.problem}", "fix the file, or WITNESS_CONFIG=none")
    else:
        say("ok", "config", str(setup.config) if setup.config else "none (defaults; WITNESS_CONFIG names one)")
    if witness.home is None:
        say("FAIL", "home", witness.home_source, f"{witness.label_variable}=<a plain name>, or unset it")
    elif writable(witness.home):
        say("ok", "home", f"{witness.home} ({witness.home_source}){'' if witness.home.exists() else ', made at the first action'}")
    else:
        say("FAIL", "home", f"{witness.home} ({witness.home_source}) cannot be written", "WITNESS_HOME=<a folder you can write>")

    real = witness.real
    if not real:
        say("FAIL", "launcher", "AGENT_DEVICE_REAL is not set", "export AGENT_DEVICE_REAL=<the agent-device launcher>")
    else:
        path = Path(os.path.expanduser(real))
        if os.sep not in real:
            path = Path(shutil.which(real) or real)
        if path.resolve() in (Path(__file__).resolve(), (LAB / "bin/witness").resolve()):
            say("FAIL", "launcher", f"AGENT_DEVICE_REAL ({real}) is the witness itself", "point it at the real agent-device launcher")
        elif not (path.is_file() and os.access(path, os.X_OK)):
            say("FAIL", "launcher", f"AGENT_DEVICE_REAL ({real}) is not an executable file", "export AGENT_DEVICE_REAL=<the agent-device launcher>")
        else:
            code, out, err = ask([str(path), "--version"], timeout=20)
            first = ((out or err).strip().splitlines() or [""])[0][:120]
            if code == 0:
                say("ok", "launcher", f"{real}{': ' + first if first else ''}")
            else:
                say("FAIL", "launcher", f"{real} --version {'exited with %s' % code if code is not None else 'did not run'}: {first or err.strip()[:120]}",
                    "check the launcher by hand: $AGENT_DEVICE_REAL --version")

    platform = witness.platform
    if platform == "ios":
        say("ok", "platform", "ios (simulator)")
        code, out, err = ask(["xcrun", "simctl", "list", "devices", "-j"], timeout=session.TIMEOUT["simctl"])
        if code == 0:
            say("ok", "simctl", "xcrun simctl answers")
        else:
            say("FAIL", "simctl", f"xcrun simctl: {err.strip()[:120] or code}", "install Xcode and its command line tools")
        if witness.udid:
            say("ok", "simulator", witness.udid)
        else:
            say("FAIL", "simulator", "UDID is not set", "export UDID=<the simulator's udid> (xcrun simctl list devices)")
        gate = env.get("WITNESS_GATE")
        if not gate:
            say("ok", "gate", "WITNESS_GATE not set: no check before a step")
        elif session.gate_command():
            say("ok", "gate", f"{gate} (asked with --check before each simulator step)")
        else:
            say("warn", "gate", f"WITNESS_GATE ({gate}): its program is not found, so no check is made", "fix the path, or unset it")
    else:
        say("ok", "platform", "android")
        adb, source = session.find_adb(env)
        code, out, err = ask([adb, "version"])
        if code == 0:
            say("ok", "adb", f"{adb} (from {source}): {(out.strip().splitlines() or [''])[0][:80]}")
        else:
            say("FAIL", "adb", f"{adb} (from {source}) {'exited with %s' % code if code is not None else 'not runnable: ' + err.strip()[:100]}",
                "install Android platform-tools; put adb on PATH, or set ADB or ANDROID_HOME")
            adb = None
        serial = witness.serial
        if adb:
            code, out, err = ask([adb, "devices"])
            states = dict(line.split("	", 1) for line in out.splitlines()[1:] if "	" in line)
            ready = [name for name, state in states.items() if state.strip() == "device"]
            others = [f"{name} ({state.strip()})" for name, state in states.items() if state.strip() != "device"]
            if code != 0:
                say("FAIL", "devices", f"adb devices: {err.strip()[:120] or code}", "adb kill-server; adb start-server")
            elif not ready:
                say("FAIL", "devices", "none ready" + (f"; also: {', '.join(others)}" if others else ""),
                    "connect a phone with USB debugging on (and accept its prompt), or start an emulator")
            else:
                say("ok", "devices", ", ".join(ready) + (f"; also: {', '.join(others)}" if others else ""))
            if not serial:
                say("FAIL", "serial", "ANDROID_SERIAL is not set",
                    f"export ANDROID_SERIAL={ready[0] if len(ready) == 1 else '<one of the devices above>'}")
            elif serial not in ready:
                say("FAIL", "serial", f"ANDROID_SERIAL ({serial}) is not among the devices ready", "connect it, or set ANDROID_SERIAL to one of them")
            else:
                say("ok", "serial", serial)
        if serial:
            listed = session.allowed_serials()
            if listed is None:
                say("ok", "allow-list", "WITNESS_SERIALS not set: any device")
            elif session.approved(serial):
                say("ok", "allow-list", f"{serial} may be recorded ({session.SERIALS})")
            else:
                say("FAIL", "allow-list", f"{serial} is not an emulator and not listed in {session.SERIALS}",
                    "add it to that file, or unset WITNESS_SERIALS")
        files = session.RECORDER_FILES
        missing = [name for name in ("libledgeragent.so", "ledger-dex.jar") if not (files / name).is_file()]
        if missing:
            say("FAIL", "recorder", f"{', '.join(missing)} missing in {files}", "build them: android/attach/build.sh")
        else:
            say("ok", "recorder", str(files))
            prebuilt(say)
        armv7 = (files / "libledgeragent-armv7.so").is_file()
        package = option(witness.argv, "--package") or ""
        if not package:
            say("skip", "app", "no --package given (installed, debuggable and attach checks)")
        elif not (adb and serial):
            say("skip", "app", f"{package}: no device to ask")
        else:
            on = [adb, "-s", serial, "shell"]
            code, out, err = ask(on + ["pm", "path", package])
            if code == 0 and out.strip().startswith("package:"):
                say("ok", "installed", package)
            else:
                say("FAIL", "installed", f"{package} is not installed on {serial}", "install the app's debug build")
            code, out, err = ask(on + ["run-as", package, "id", "-u"])
            if code == 0 and "run-as:" not in out + err:
                say("ok", "debuggable", f"{package} (run-as works)")
            else:
                say("FAIL", "debuggable", f"{package}: run-as refused ({(err or out).strip()[:100] or code}): a release build is passed through unrecorded",
                    "install a debuggable build (android:debuggable, a debug variant)")
            code, sdk, _ = ask(on + ["getprop", "ro.build.version.sdk"])
            code, abis, _ = ask(on + ["getprop", "ro.product.cpu.abilist"])
            sdk = sdk.strip()
            problems = []
            if not sdk.isdigit():
                problems.append(f"the Android version was not read ({sdk[:40] or 'no answer'})")
            elif int(sdk) < 28:
                problems.append(f"Android API {sdk}: am attach-agent needs Android 9 (API 28) or later")
            if abis.strip() and "arm" not in abis:
                problems.append(f"an {abis.strip().split(',')[0][:20]} device (an x86 emulator image?): only ARM recorders ship "
                                f"({abis.strip()[:60]}); use an ARM64 emulator image (e.g. on Apple Silicon) or an ARM phone")
            elif "arm64-v8a" not in abis and not ("armeabi-v7a" in abis and armv7):
                problems.append(f"no recorder build for this CPU ({abis.strip()[:60] or 'not read'}; built: arm64-v8a"
                                + (", armeabi-v7a)" if armv7 else ")"))
            code, pid, _ = ask(on + ["pidof", "-s", package])
            running = f"running (pid {pid.strip()})" if pid.strip() else "not running: attached at the first action once it runs"
            if problems:
                say("FAIL", "attach", "; ".join(problems),
                    "an ARM phone, or an ARM64 emulator (e.g. on Apple Silicon), with Android 9+ (API 28; arm64-v8a, or armeabi-v7a with its build)")
            else:
                say("ok", "attach", f"possible (API {sdk}, {'arm64' if 'arm64-v8a' in abis else 'armv7'}); {package} {running}")
    reader = LAB / "build/ocr"
    if reader.is_file() and os.access(reader, os.X_OK):
        say("ok", "ocr", str(reader))
    else:
        say("warn", "ocr", f"optional: {reader} not built, so pictures are not read for text",
            "macOS: swiftc -O tools/ocr.swift -o build/ocr (or WITNESS_FAST=1)")
    print(f"doctor: {len(failed)} required check(s) failed: {', '.join(failed)}" if failed else "doctor: ready", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        witness = Witness(sys.argv[1:], dict(os.environ))
    except Exception:
        # (cannot happen in practice; the command must still run)
        real = os.environ.get("AGENT_DEVICE_REAL", "")
        sys.exit(subprocess.run([real, *sys.argv[1:]]).returncode if real else 127)
    sys.exit(witness.main())
