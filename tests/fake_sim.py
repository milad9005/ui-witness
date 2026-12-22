"""A fake iOS simulator for tests/test_witness.py: stands in for `xcrun` and `ps` (first argument: which).

The simulator is the folder FAKE_PHONE, shared with fake_device.py: <bundle>/pid is the app's running process, and
<bundle>/recorder holds the ledger path when the app was launched with the recorder (SIMCTL_CHILD_ML_LEDGER_OUT).
  xcrun simctl list devices -j                  the simulator FAKE_UDID, booted
  xcrun simctl spawn <udid> launchctl list      the running apps, as launchd lists them
  xcrun simctl spawn <udid> notifyutil -p ...   (the marker) the recorder writes its action event (FAKE_NO_MARKER=1: not)
  xcrun simctl launch --terminate-running-process <udid> <bundle>
                                                a new process; with SIMCTL_CHILD_ML_LEDGER_OUT the recorder "writes"
                                                tests/fixtures/ledger.jsonl there
  xcrun simctl io <udid> screenshot --type=png <path>
                                                writes tests/fixtures/screen.png there (FAKE_SIMSHOT=fail: fails)
  ps -E -ww -A -o pid=,command=                 the apps' processes with the environment they were launched with
  ps -p <pid> -E -ww -o pid=,command=           the same, of that one process (nothing when it is not running)
Every call is logged to FAKE_PHONE/sim.log.
"""
import json
import os
import shutil
import sys
from pathlib import Path

phone = Path(os.environ["FAKE_PHONE"])
udid = os.environ.get("FAKE_UDID", "FAKE-UDID")
which, args = sys.argv[1], sys.argv[2:]
with open(phone / "sim.log", "a") as log:
    log.write(json.dumps([which, *args]) + "\n")


def apps():
    return sorted(path.parent for path in phone.glob("*/pid"))


if which == "ps":
    only = args[args.index("-p") + 1] if "-p" in args else None
    for app in apps():
        if only is not None and (app / "pid").read_text() != only:
            continue
        recorder = app / "recorder"
        env = (f" ML_LEDGER_OUT={recorder.read_text()}" if recorder.exists() else "") + f" SIMULATOR_UDID={udid}"
        print(f"{(app / 'pid').read_text()} /fake/Applications/{app.name}.app/{app.name}{env}")
elif args[:3] == ["simctl", "list", "devices"]:
    print(json.dumps({"devices": {"com.apple.CoreSimulator.SimRuntime.iOS-27-2": [{"udid": udid, "state": "Booted", "name": "Fake"}]}}))
elif args[:2] == ["simctl", "spawn"] and args[3:5] == ["launchctl", "list"]:
    print("PID\tStatus\tLabel")
    for app in apps():
        print(f"{(app / 'pid').read_text()}\t0\tUIKitApplication:{app.name}[1a2b][rb-legacy]")
elif args[:2] == ["simctl", "spawn"] and "lab.motion.action" in args:
    # the marker: each app running with the recorder writes its action event (FAKE_NO_MARKER=1: none)
    for app in apps():
        recorder = app / "recorder"
        if recorder.exists() and os.environ.get("FAKE_NO_MARKER") != "1":
            with open(recorder.read_text()) as ledger:
                last = max((json.loads(line).get("perf", {}).get("t", 0) for line in ledger if line.startswith('{"perf"')), default=411110.0)
            with open(recorder.read_text(), "a") as ledger:
                ledger.write(json.dumps({"ev": {"kind": "action", "t": round(last + 0.05, 4)}}, separators=(",", ":")) + "\n")
elif args[:2] == ["simctl", "spawn"]:
    pass
elif args[:2] == ["simctl", "io"] and "screenshot" in args:
    if os.environ.get("FAKE_SIMSHOT") == "fail":
        sys.exit("fake simctl io: no screenshot")
    shutil.copy(Path(__file__).parent / "fixtures/screen.png", args[-1])
    if (phone / "screen-text").exists():
        with open(args[-1], "ab") as picture:
            picture.write((phone / "screen-text").read_bytes())  # (fake_device.py's FAKE_SHOW: the screen shows it)
elif args[:2] == ["simctl", "launch"]:
    bundle = args[-1]
    app = phone / bundle
    app.mkdir(exist_ok=True)
    counter = phone / "next-pid"
    pid = int(counter.read_text()) if counter.exists() else 4000
    counter.write_text(str(pid + 1))
    (app / "pid").write_text(str(pid))
    (app / "recorder").unlink(missing_ok=True)
    ledger = os.environ.get("SIMCTL_CHILD_ML_LEDGER_OUT")
    if ledger and os.environ.get("SIMCTL_CHILD_DYLD_INSERT_LIBRARIES"):
        shutil.copy(Path(__file__).parent / "fixtures/ledger.jsonl", ledger)
        (app / "recorder").write_text(ledger)
    print(f"{bundle}: {pid}")
else:
    sys.exit(f"fake {which}: {' '.join(args)} not known")
