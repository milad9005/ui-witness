# witness

A second witness for AI agents doing mobile QA. It sits between your agent and the
`agent-device` CLI: every command goes through unchanged (same output,
same exit code), and every action that touches the screen is also recorded from inside the app, frame by frame. What
the agent gets back is a few hundred tokens of text, the **tape**, plus a short **QA summary** of what a screenshot
would miss: something that appeared and went away again, a label that flipped and flipped back, a flicker, a jump,
content that arrived late, a main thread that stalled.

Version 0.1. Android debuggable builds; the iOS simulator is experimental.

## When it helps, and when it does not

A screenshot shows the settled screen. Most QA questions are about the settled screen, and for those the witness adds
little: in our own field trial the agents' verdict was "the same without it" in 24 of 28 sessions.

It earns its place on **transient UI**, where the screenshot comes too late:

- a viewer or sheet that closes by itself;
- an optimistic label ("Saved", "Following") that rolls back a moment later;
- controls that fade out before the screenshot is taken;
- a toast or a banner that comes and goes;
- a screen that comes in twice, a flicker, content that arrives late, a stall.

It does not help with static layout, final copy or colours that stay, and it is no performance tool (see Limits).

## Install

Needs Python 3.9 or later, `agent-device` (tested with 0.22.0, and 0.21.41 before it), and for Android `adb` (the
Android SDK's platform-tools). The release tree ships the Android recorder prebuilt (`android/.local/attach/`:
`ledger-dex.jar`, `libledgeragent.so`, `libledgeragent-armv7.so`); `android/prebuilt.sha256` lists their SHA-256 and
the source commit they were built from, and `witness doctor` checks them.

```sh
git clone https://github.com/miladshabanii/ui-witness.git && cd ui-witness
pipx install -e .                 # or: python3 -m pip install -e .
```

v0.1 runs from its own tree (an editable install): its scripts find the recorder files next to themselves. Use the
installed `witness` command everywhere below: it runs in the Python it was installed into, with numpy and Pillow.
(`<tree>/bin/witness` runs the system's `python3 -I`, which usually has neither.)

Optional, macOS:

```sh
swiftc -O tools/ocr.swift -o build/ocr     # text reading of the screenshots (finds system toasts); else WITNESS_FAST=1
./build_ios.sh                             # iOS simulator recorder: build/libledger.dylib (Xcode)
```

To rebuild the Android recorder yourself: `android/attach/build.sh` (JDK 21, Android SDK build-tools 36.0.0, clang).

Then check the setup. `doctor` changes no device state:

```sh
export AGENT_DEVICE_REAL="$(command -v agent-device)"
export AGENT_DEVICE="$(command -v witness)"
export ANDROID_SERIAL=emulator-5554              # an ARM64 emulator here (see the support matrix), or a phone's serial
$AGENT_DEVICE witness doctor --package com.example.app.debug
```

Each check prints `ok`, `warn` or `FAIL`, with a fix for each failure.

## Quick start (agent-device)

Point the agent's launcher at the witness and keep the real one in `AGENT_DEVICE_REAL`:

```sh
export AGENT_DEVICE_REAL="$(command -v agent-device)"   # the real launcher
export AGENT_DEVICE="$(command -v witness)"             # the witness, installed above
export ANDROID_SERIAL=emulator-5554                     # an ARM64 emulator or a phone; iOS simulator: export UDID=<udid>; unset ANDROID_SERIAL

$AGENT_DEVICE open com.example.app.debug   # the app opened last is the one recorded (or WITNESS_APP)
$AGENT_DEVICE snapshot                     # read-only commands only pass through
$AGENT_DEVICE press @e3                    # recorded: a run dir, a tape, [tape] lines on stderr
$AGENT_DEVICE witness last --wait          # async: wait for the step still settling and print its lines
```

On Android the recorder attaches itself to the running app process before the first action (no restart). On the iOS
simulator it is injected at launch, so `open <bundle id>` through the witness starts the app with it.

Each recorded action gets a run dir under the witness home (default `./.witness`):
`runs/<YYYYmmdd-HHMMSS>-<verb>/` with `before.png`, `final.png`, `tape.txt`, `action.txt`, `outcome.txt` and `crops/`.
The latest step's `[tape]` lines and run dir are also kept in `<home>/last.txt`, so a harness that drops stderr loses
nothing: read the file, or run `$AGENT_DEVICE witness last`.

**Async or sync.** By default (async) the call returns as soon as the driver's command does; the step finishes in the
background and its lines come at the start of the next witness command's output, or with
`$AGENT_DEVICE witness last [--wait]`. The next action ends a step still settling: its final picture is the screen at
that moment. With `WITNESS_WAIT=sync` each call waits for the screen to settle and for the tape: on a phone that added a
median of 4.1 s per action (async: 0.8 s).

## Reading a tape

The `[tape]` lines after an action (a synthetic example: a tap on Save, in an app whose save fails):

```text
[tape] save_button went "Save" -> "Saved" -> "Save" between 150 ms and 1183 ms
[tape] error_banner appeared at 433 ms and was gone 650 ms later
[tape] recorded: .witness/runs/20260105-101502-press/tape.txt (14 lines)
```

The settled screenshot shows "Save", exactly as before the tap. The summary says the label said "Saved" for a second,
then rolled back, and an error banner came and went in between. That is the kind of thing a screenshot cannot show.

The tape itself (abridged):

```text
Before: the screen showed text "Edit note" | "Title" | "Groceries" | "Save" | "Cancel"
Action: touch at 320,712, lifted 64 ms later
The driver reported: Tapped (320, 712)
The frames: f0 below is 3 ms before the action
390x844 f0-74 @60
Finger lifted @4
57 other layers unchanged
Declared animations: none
save_button text "Save" -> "Saved" @9
error_banner is visible only f26-64 (39 frames) showing text "Could not save. Try again."
save_button text "Saved" -> "Save" @71
```

Frames are at the rate in the size line (`@60`: f9 = 150 ms). `LEGEND.txt` explains the notation (`$AGENT_DEVICE
witness legend` prints it; the plugin carries a copy); give it to the agent once, before its first tape. `LEDGER.md` documents the recorder's file format, for anyone writing a recorder for
another platform.

**The QA summary** has 0 to 6 lines, most important first, times in ms after the action: a partial recording, a step
that showed nothing (no visible effect, another app in front), things shown and gone, a text that changed and came
back, a flicker or blank moment, a jump, late content or a late first change, a screen still changing at the end, a
main-thread gap. `nothing a screenshot would miss` when none applies. It reports only what the recording shows clearly,
so it misses things: check what matters in `tape.txt`.

**The tape can be wrong.** In our benchmark 8 to 11 of every 100 tape sentences were false. Look at the screen first,
then read the tape; never decide on the tape alone.

## Claude Code plugin

`plugin/` is a Claude Code plugin with:

- a skill, `mobile-qa-witness`: the rules an agent should follow (screen first, when to read the tape, how to report,
  `WITNESS=0` for private screens, async usage);
- a `PostToolUse` hook on Bash: after a command that ran the witness, it adds the newest lines of `last.txt` (at most
  30) to the agent's context, once per step and only those not already in the command's output. It helps when a pipe
  or a harness drops stderr. `WITNESS_HOOK=0` turns it off. Python 3 only, no other dependencies;
- a subagent, `qa-witness-reader`: reads one run dir (pictures first, then the tape) and answers one question in at
  most 12 lines, so the main agent does not load a whole tape and the legend into its own context.

```sh
claude --plugin-dir ./plugin                                   # one session, to try it
# or, from Claude Code, with this repository as a marketplace:
/plugin marketplace add miladshabanii/ui-witness
/plugin install mobile-qa-witness@ui-witness
```

## Support matrix

| Target | v0.1 |
| --- | --- |
| Android, debuggable build, Android 9+ (API 28), arm64 or 32-bit ARM: a phone, or an ARM64 emulator (e.g. on Apple Silicon) | supported |
| Android x86 or x86_64 emulator images | not supported: only ARM recorders ship (`witness doctor` and the first action say so) |
| Android release build (not debuggable) | not recorded: `off: ... is not a debuggable build` |
| Android Views, Jetpack Compose (its semantics tree), dialogs and bottom sheets | recorded |
| iOS simulator, any app installed on it (UIKit; SwiftUI through its accessibility tree) | experimental |
| Physical iPhone | not in v0.1 |
| Web pages | the ledger format supports them; no recorder ships in v0.1 |
| Canvas, video, maps, games, web-view interiors, other self-drawn UI | marked as a surface it cannot describe; a crop is attached |
| Host: macOS | tested |
| Host: Linux (Android only) | untested |
| `agent-device` version | tested with 0.22.0 (and 0.21.41) |

## Limits

- **Debuggable builds only** on Android: the recorder attaches through the debug interface of the app's process.
- **It is a sampler, not the compositor.** It reads the UI's state after each frame; on very busy screens what is on
  top can be wrong, and it cannot see inside surfaces it does not understand (above).
- **Cost.** Async mode (the default) added a median of 0.8 s per call on a phone. Sync mode adds about 4 s per action
  (a screen that never stops moving, such as a carousel, up to about 18 s); the first action in a new process 3 to 6 s
  more for the attach.
- **No performance numbers.** The recorder costs about 5 ms of main-thread time per drawn frame. Do not measure
  jank or frame times while it is attached; restart the app without it (it goes with the process).
- **One action at a time** per device.
- **System UI** (a toast drawn by the system, a permission prompt) is outside the app's process; the witness sees it
  only in the screenshots (text reading on macOS, `build/ocr`).
- A password field's text is never written (bullets instead), but only where the recorder can see the field: not
  inside a web view. Type only test passwords.

## Privacy

- **Runs stay local.** Everything is written under the witness home on your machine; nothing is uploaded. Do not paste
  run dirs, tapes or pictures into tickets, PRs or external tools; quote the line that matters.
- **`WITNESS=0`** keeps nothing of one command in any run, tape or report: put it in front of every command that opens, acts on or leaves a
  screen with personal data (an account screen showing an e-mail, a payment form):
  `WITNESS=0 $AGENT_DEVICE press @e7`. It first ends a step still settling in the background, so it can take a second
  or two.
  - **Limit:** the recorder inside the app does not pause. Its own working ledger still holds what the private screen
    showed: on Android in the app's private storage on the phone (`files/ledger.jsonl`), on the simulator on your Mac
    under the witness home (`runs/.ledgers/`). To remove it, stop the app and delete that file (Android:
    `adb shell run-as <package> rm files/ledger.jsonl`).
- **Pruning.** `$AGENT_DEVICE witness prune --keep N` (or `--older-than DAYS`) deletes old runs of the witness home: a
  dry run that says what it would delete, unless you add `--yes`; `--list` names each run. Runs younger than an hour
  are never deleted. With `WITNESS_KEEP=N` the witness keeps the newest N runs by itself (it prunes in the background
  at most once an hour).
- Crash and ANR excerpts it quotes are scrubbed of common personal data first (`witness_scrub.py`).

## Results from the field trial

Two QA agents used the witness next to their usual tools from 2026-12-14 to 12-21, on two real apps. Every recorded
row was on one mid-range Android phone; the iOS rows of those sessions were not recorded. The numbers, as
they are:

- **47 QA sessions, 1307 rows** worked, **827 of them recorded**.
- The tape **decided 4 rows**, **added information on 14** (something real that the screenshot missed) and **confirmed
  10**. On the rest it had nothing to add.
- **2 wrong sentences** and **2 missed items** were reported. Three are fixed; the last (a QA summary that did not
  name the screen a tap ended on) is open.
- The agents' own answer per session to "would it have gone differently without the witness?": **the same in 39**,
  **slower without it in 4**, **faster without it in 3** (sessions on the older, blocking mode that added ~4 s a
  press), **different in 1**.
- Where it helped, it was always UI a screenshot cannot hold: a viewer that closed by itself, an optimistic label then
  a rollback, fading video controls, a toast, a gesture where the screen ended where it started (a sheet that moved
  ~7 dp and sprang back), and the saved before-state of earlier runs, which settled a disputed FAIL after the fact.
- In the benchmark audits (scripted scenes, real web pages and real-app steps), **8 to 11 of every 100** tape
  sentences were false.

So: a narrow tool. Keep it on for flows with transient UI, read the QA summary, and keep trusting the screen.

## The witness's own commands

As `$AGENT_DEVICE witness <command>` (`last`, `prune` and `legend` also work as the first word alone, as long as
`agent-device` has no verb of that name; it has a `doctor` of its own):

| Command | What it does |
| --- | --- |
| `witness doctor [--package <id>]` | checks this machine's setup, one line per check (changes no device state) |
| `witness last [--wait]` | the latest step's `[tape]` lines (`--wait`: waits for a step still settling) |
| `witness prune --keep N` or `--older-than DAYS` (`--yes`, `--list`) | deletes old runs of the home (a dry run unless `--yes`) |
| `witness legend` | prints `LEGEND.txt`, the tape's notation |
| `witness help` | the witness's own help |

`$AGENT_DEVICE --help` is `agent-device`'s help (the witness passes it through, like every other command);
`$AGENT_DEVICE witness help` or `$AGENT_DEVICE witness --help` always shows the witness's. `witness-tape <run dir>`
writes a run dir's tape again by hand.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `AGENT_DEVICE_REAL` | the real `agent-device` launcher (required) |
| `AGENT_DEVICE` | set it to the witness, so the agent's commands go through it |
| `ANDROID_SERIAL` | the Android device |
| `UDID` | the iOS simulator (or `--udid` in the command) |
| `WITNESS_PLATFORM` | `android` or `ios`, when the command and the variables above do not say |
| `WITNESS_APP` | the package or bundle id to record; default: the app opened last through the witness |
| `WITNESS=0` | keep nothing of this command in any run, only pass it through (see Privacy for the limit) |
| `WITNESS_WAIT` | `async` (default): return when the driver returns, the step finishes in the background; `sync`: wait for the step |
| `WITNESS_OUT` | `stderr` (default), `stdout` or `both`: where the `[tape]` lines go (stdout only when it is safe) |
| `WITNESS_FAST=1` | skip the text reading of the pictures |
| `WITNESS_TIMING=1` | one more line: the milliseconds of each phase |
| `WITNESS_SCREENCAP=0` | take the step's pictures through agent-device instead of adb / simctl (the same pixels, slower) |
| `WITNESS_TAG` | a word kept in each usage line (`dev`, `profiling`): marks runs that are not QA use |
| `WITNESS_KEEP=N` | keep the newest N runs (pruned in the background, at most once an hour) |
| `WITNESS_HOME` | where runs and state live (default `./.witness`) |
| `WITNESS_LABEL` | a label (a plain name); runs and state go to `<home>/<label>`, and each usage line keeps it (`WITNESS_LEAD`: its old name, still read) |
| `WITNESS_SERIALS` | a file listing the Android devices the witness may record on (emulators aside); unset: any |
| `WITNESS_GATE` | a command asked `<cmd> --check` before a simulator step (exit 75: busy, not recorded) |
| `WITNESS_CONFIG` | a `NAME=value` defaults file (default `witness.conf` beside `bin/`; `none`: no file) |
| `ADB`, `ANDROID_HOME`, `ANDROID_SDK_ROOT` | where adb is found: `$ADB`, else platform-tools under either, else `PATH` |
| `WITNESS_HOOK` | plugin hook: `0` off; `all` also repeats lines already in the command's output |
| `WITNESS_HOOK_LAST` | plugin hook: a `last.txt` or a witness home to read, when it cannot be found from the command |

## Files

- `bin/witness.py`: the launcher (the installed `witness` command); `bin/witness-prune`: `witness prune`; `session.py`:
  one recorded step; `tape.py`: ledger to tape and QA summary (`witness-tape <run dir>` runs it by hand).
- `LEGEND.txt`: the tape notation; `LEDGER.md`: the recorder's file format.
- `android/`: the recorder and the JVMTI agent that loads it (`android/prebuilt.sha256`: the prebuilt files' SHA-256);
  `ledger/ledger.m`: the iOS recorder.
- `plugin/`: the Claude Code plugin.
- `tests/`: `python3 -m unittest discover -s tests -t .` (synthetic fixtures only).

## License

MIT (see `LICENSE`).
