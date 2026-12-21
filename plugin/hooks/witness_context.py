#!/usr/bin/env python3
"""PostToolUse hook (matcher: Bash): after a command that ran the witness, adds the latest step's [tape] lines (the QA
summary and the run dir, from the witness's last.txt) to Claude's context, for a harness or a pipe (`2>/dev/null`,
`| tail`) that kept them from the tool result.

Contract
  stdin   the hook's JSON (tool_name, tool_input.command, tool_response.stdout/stderr, session_id, cwd).
  stdout  nothing, or one JSON object {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "..."}}
          of at most MAX_LINES lines.
  exit    always 0: the hook never blocks or fails the tool call.

It speaks only when all of these hold: the command invoked the witness ($AGENT_DEVICE, ${AGENT_DEVICE}, a path ending
in bin/witness or bin/witness.py, or a `witness` command); a last.txt was found; its step is at most MAX_AGE seconds old
and was not reported to this session before; and at least one of its lines is not already in the tool's output.

Where last.txt is looked for (the newest one wins), in each home: <home>/last.txt and <home>/*/last.txt (a label's
subfolder: WITNESS_LABEL). Homes: WITNESS_HOOK_LAST (a last.txt or a home), WITNESS_HOME (from the hook's environment or an assignment
in the command), WITNESS_HOME in the witness's config file (WITNESS_CONFIG, else witness.conf beside the bin/ of the
witness the command named), else ./.witness under the session's folder. A relative WITNESS_HOME counts from that folder.

WITNESS_HOOK=0 silences it; WITNESS_HOOK=all also repeats lines already in the tool's output. Python 3.9+, stdlib only.
"""
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

PREFIX = "[tape] "
MAX_LINES = 30
MAX_LINE = 400
MAX_AGE = 600.0
SEEN = ".hook-seen.json"
KEEP_SESSIONS = 50

WITNESS_CALL = re.compile(
    r"\$\{?AGENT_DEVICE\}?(?![A-Za-z0-9_])"                                  # $AGENT_DEVICE, not $AGENT_DEVICE_REAL
    r"|bin/witness(?:\.py)?(?![\w.-])"                                        # .../bin/witness, bin/witness.py
    r"|(?:^|[;&|(`]|\bthen|\bdo)\s*(?:[A-Za-z_]\w*=\S*\s+)*witness(?=\s|$)",  # a `witness` command (pip install)
    re.MULTILINE)
ASSIGN = re.compile(r"(?:^|[\s;&|(])(?:export\s+)?(WITNESS_HOME|WITNESS_LABEL|WITNESS_LEAD|WITNESS_CONFIG|WITNESS_HOOK_LAST)="
                    r"(\"[^\"]*\"|'[^']*'|[^\s;&|)]*)")
WITNESS_PATH = re.compile(r"""(?:^|[\s;&|(=`"'])((?:~|/|\.{1,2}/)[^\s;&|)"'`]*?/bin/witness)(?:\.py)?(?![\w.-])""")


def runs_witness(command, env):
    if WITNESS_CALL.search(command):
        return True
    launcher = env.get("AGENT_DEVICE", "")
    return bool(launcher) and "/" in launcher and launcher in command


def assignments(command):
    found = {}
    for name, value in ASSIGN.findall(command):
        found[name] = value[1:-1] if value[:1] in "\"'" else value
    return found


def config_home(config):
    """WITNESS_HOME from a witness.conf (relative to the file's folder), or None."""
    try:
        for raw in config.read_text().splitlines():
            name, equals, value = raw.strip().partition("=")
            if equals and name.strip() == "WITNESS_HOME" and value.strip():
                return config.parent / os.path.expanduser(value.strip())
    except (OSError, UnicodeDecodeError):
        pass
    return None


def homes(command, env, cwd):
    given = dict(env)
    given.update(assignments(command))  # (an assignment in the command is what the witness saw)

    def at(value):
        return cwd / os.path.expanduser(value)

    out = []
    if given.get("WITNESS_HOOK_LAST"):
        out.append(at(given["WITNESS_HOOK_LAST"]))
    if given.get("WITNESS_HOME"):
        out.append(at(given["WITNESS_HOME"]))
    configs = []
    if given.get("WITNESS_CONFIG") and given["WITNESS_CONFIG"].strip().lower() != "none":
        configs.append(at(given["WITNESS_CONFIG"]))
    for launcher in WITNESS_PATH.findall(command) + [given.get("AGENT_DEVICE", "")]:
        if launcher.endswith("/bin/witness"):
            configs.append(at(launcher).parent.parent / "witness.conf")
    for config in configs:
        home = config_home(config)
        if home:
            out.append(home)
    out.append(cwd / ".witness")
    return out


def newest_last(command, env, cwd):
    found = []
    for home in homes(command, env, cwd):
        candidates = [home] if home.name == "last.txt" else [home / "last.txt"] + sorted(home.glob("*/last.txt"))
        for path in candidates:
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue
    return max(found)[1] if found else None


def read_seen(path):
    try:
        seen = json.loads(path.read_text())
        return seen if isinstance(seen, dict) else {}
    except (OSError, ValueError):
        return {}


def write_seen(path, seen):
    try:
        if len(seen) > KEEP_SESSIONS:
            seen = dict(sorted(seen.items(), key=lambda item: item[1].get("at", 0))[-KEEP_SESSIONS:])
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(handle, "w") as target:
            json.dump(seen, target)
        os.replace(temporary, path)
    except OSError:
        pass


def context(event, env, now=None):
    """The additionalContext text for this hook event, or None (quiet)."""
    now = time.time() if now is None else now
    if event.get("tool_name") != "Bash" or (env.get("WITNESS_HOOK") or "").strip() == "0":
        return None
    command = (event.get("tool_input") or {}).get("command") or ""
    if not isinstance(command, str) or not runs_witness(command, env):
        return None
    cwd = Path(event.get("cwd") or os.getcwd())
    last = newest_last(command, env, cwd)
    if last is None:
        return None
    try:
        text = last.read_text(errors="replace")
        age = now - last.stat().st_mtime
    except OSError:
        return None
    if age > MAX_AGE:
        return None
    header, _, body = text.partition("\n")
    lines = [line for line in body.splitlines() if line.startswith(PREFIX)]
    started = re.search(r"started: ([\d.]+)", header)
    key = started.group(1) if started else f"{last.stat().st_mtime:.6f}"
    session = str(event.get("session_id") or "-")
    seen_path = last.parent / SEEN
    seen = read_seen(seen_path)
    if not lines or seen.get(session, {}).get("started") == key:
        return None
    seen[session] = {"started": key, "at": now}
    write_seen(seen_path, seen)
    if (env.get("WITNESS_HOOK") or "").strip().lower() != "all":
        response = event.get("tool_response")
        shown = (response if isinstance(response, str) else
                 "\n".join(str(response.get(name) or "") for name in ("stdout", "stderr")) if isinstance(response, dict) else "")
        lines = [line for line in lines if line not in shown]
        if not lines:
            return None
    step = re.search(r"step: (\S+)", header)
    mode = re.search(r"mode: (\S+)", header)
    title = (f"witness, latest step ({step.group(1) if step else '?'}, {int(age)} s ago, from {last}); "
             "a second witness: check the screen first")
    out = [title] + [line[:MAX_LINE] for line in lines]
    if mode and mode.group(1) == "async":
        out.append("(WITNESS_WAIT=async: a step still settling reports with the next witness command, "
                   "or with `$AGENT_DEVICE witness last --wait`)")
    if len(out) > MAX_LINES:
        out = out[:MAX_LINES - 1] + [f"... {len(out) - MAX_LINES + 1} more line(s) in {last}"]
    return "\n".join(out)


def main():
    try:
        event = json.loads(sys.stdin.read() or "{}")
        text = context(event if isinstance(event, dict) else {}, os.environ)
        if text:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text}}))
    except Exception:  # noqa: BLE001 (a hook that fails must not disturb the session)
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
