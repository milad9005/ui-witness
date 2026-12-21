"""The Claude Code plugin's PostToolUse hook (plugin/hooks/witness_context.py): what it adds to the context, and when it
stays quiet. Each test runs the script as Claude Code does (the hook's JSON on stdin) against a temporary last.txt."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# in this repository: tools/release/plugin/...; in the release tree: plugin/...
HOOK = next((path for path in (ROOT / "plugin/hooks/witness_context.py", ROOT / "tools/release/plugin/hooks/witness_context.py")
             if path.is_file()), None)

QA = ["toast \"Saved\" appeared at 420 ms and was gone 2010 ms later",
      "content arrived late: \"3 new items\" at 1240 ms"]


def last_text(lines=QA, started=None, mode="sync", run="/work/app/.witness/runs/20260101-120000-press"):
    started = time.time() if started is None else started
    header = f"step: press  run: {run}  mode: {mode}  at: 2026-01-01T12:00:00+0000  started: {started:.6f}"
    return header + "\n" + "".join(f"[tape] {line}\n" for line in list(lines) + [f"recorded: {run}/tape.txt (41 lines)"])


@unittest.skipIf(HOOK is None, "the plugin's hook script is not in this tree")
class ReleaseHookTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cwd = Path(self.temp.name)
        self.home = self.cwd / ".witness"
        self.home.mkdir()
        self.env = {name: value for name, value in os.environ.items()
                    if not name.startswith("WITNESS") and not name.startswith("AGENT_DEVICE")}

    def write_last(self, folder=None, **kwargs):
        path = (folder or self.home) / "last.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(last_text(**kwargs))
        return path

    def run_hook(self, command="$AGENT_DEVICE press @e3", session="s1", response=None, tool="Bash", env=None, raw=None):
        event = {"session_id": session, "cwd": str(self.cwd), "hook_event_name": "PostToolUse", "tool_name": tool,
                 "tool_input": {"command": command},
                 "tool_response": response if response is not None else {"stdout": "Tapped (10, 20)\n", "stderr": ""}}
        done = subprocess.run([sys.executable, "-I", str(HOOK)], input=raw if raw is not None else json.dumps(event),
                              capture_output=True, text=True, env=dict(self.env, **(env or {})), cwd=self.cwd, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        if not done.stdout.strip():
            return None
        out = json.loads(done.stdout)
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "PostToolUse")
        return out["hookSpecificOutput"]["additionalContext"]

    def test_adds_the_latest_lines_after_a_witness_command(self):
        self.write_last()
        text = self.run_hook()
        self.assertIsNotNone(text)
        for line in QA:
            self.assertIn("[tape] " + line, text)
        self.assertIn("recorded: ", text)
        self.assertIn("latest step (press,", text.splitlines()[0])
        self.assertIn("check the screen first", text.splitlines()[0])

    def test_quiet_for_commands_that_do_not_run_the_witness(self):
        self.write_last()
        for command in ("ls -la", "echo $AGENT_DEVICE_REAL", "$AGENT_DEVICE_REAL press @e3", "witness-tape runs/x",
                        "cat bin/witness-prune"):
            self.assertIsNone(self.run_hook(command=command), command)

    def test_recognises_the_ways_the_witness_is_called(self):
        commands = ("${AGENT_DEVICE} scroll down", "cd /x && WITNESS_FAST=1 $AGENT_DEVICE back",
                    "/opt/tools/witness/bin/witness press @e1", "python3 bin/witness.py press @e1",
                    "witness press @e1", "FOO=1 witness fill @e2 hello", "$AGENT_DEVICE witness last --wait")
        for number, command in enumerate(commands):
            self.write_last()
            self.assertIsNotNone(self.run_hook(command=command, session=f"s{number}"), command)

    def test_an_absolute_agent_device_from_the_environment(self):
        self.write_last()
        env = {"AGENT_DEVICE": "/opt/qa/witness-launcher"}
        self.assertIsNotNone(self.run_hook(command="/opt/qa/witness-launcher press @e1", env=env))

    def test_each_step_once_per_session(self):
        self.write_last()
        self.assertIsNotNone(self.run_hook(session="a"))
        self.assertIsNone(self.run_hook(session="a"))
        self.assertIsNotNone(self.run_hook(session="b"))
        self.write_last(started=time.time() + 5)  # a newer step
        self.assertIsNotNone(self.run_hook(session="a"))

    def test_quiet_when_the_lines_are_already_in_the_output(self):
        self.write_last()
        stderr = last_text().partition("\n")[2]
        self.assertIsNone(self.run_hook(response={"stdout": "Tapped\n", "stderr": stderr}))

    def test_only_the_lines_missing_from_the_output(self):
        self.write_last()
        text = self.run_hook(response={"stdout": "", "stderr": f"[tape] {QA[0]}\n"})
        self.assertNotIn(QA[0], text)
        self.assertIn(QA[1], text)

    def test_all_repeats_lines_already_shown(self):
        self.write_last()
        stderr = last_text().partition("\n")[2]
        text = self.run_hook(response={"stdout": "", "stderr": stderr}, env={"WITNESS_HOOK": "all"})
        self.assertIn(QA[0], text)

    def test_witness_hook_0_silences_it(self):
        self.write_last()
        self.assertIsNone(self.run_hook(env={"WITNESS_HOOK": "0"}))

    def test_quiet_for_an_old_step_and_without_last_txt(self):
        self.assertIsNone(self.run_hook())
        path = self.write_last()
        old = time.time() - 3600
        os.utime(path, (old, old))
        self.assertIsNone(self.run_hook())

    def test_at_most_30_lines(self):
        self.write_last(lines=[f"line {number}" for number in range(60)])
        text = self.run_hook()
        lines = text.splitlines()
        self.assertEqual(len(lines), 30)
        self.assertTrue(lines[-1].startswith("... "), lines[-1])
        self.assertLess(len(text), 10000)

    def test_long_lines_are_cut(self):
        self.write_last(lines=["x" * 2000])
        self.assertTrue(all(len(line) <= 400 for line in self.run_hook().splitlines()[1:]))

    def test_async_steps_get_a_hint(self):
        self.write_last(mode="async")
        self.assertIn("witness last --wait", self.run_hook())

    def test_a_leads_subfolder_and_the_newest_last_txt(self):
        self.write_last(folder=self.home / "lead-a", lines=["old line"], started=time.time() - 30)
        newer = self.write_last(folder=self.home / "lead-b", lines=["new line"])
        os.utime(self.home / "lead-a" / "last.txt", (time.time() - 30, time.time() - 30))
        text = self.run_hook()
        self.assertIn("new line", text)
        self.assertIn(str(newer), text.splitlines()[0])

    def test_witness_home_from_the_command_and_the_environment(self):
        elsewhere = self.cwd / "elsewhere"
        self.write_last(folder=elsewhere / "qa", lines=["from elsewhere"])
        self.assertIn("from elsewhere", self.run_hook(command="WITNESS_HOME=elsewhere WITNESS_LEAD=qa $AGENT_DEVICE back"))
        self.assertIn("from elsewhere", self.run_hook(session="s2", env={"WITNESS_HOME": str(elsewhere)}))

    def test_witness_home_from_the_config_beside_bin(self):
        tree = self.cwd / "tree"
        (tree / "bin").mkdir(parents=True)
        (tree / "witness.conf").write_text("# defaults\nWITNESS_HOME=state\n")
        self.write_last(folder=tree / "state", lines=["from the config"])
        self.assertIn("from the config", self.run_hook(command=f"{tree}/bin/witness press @e1"))

    def test_quiet_for_other_tools_and_bad_input(self):
        self.write_last()
        self.assertIsNone(self.run_hook(tool="Read"))
        self.assertIsNone(self.run_hook(raw="not json"))
        self.assertIsNone(self.run_hook(raw=""))
        self.assertIsNone(self.run_hook(response="Error: command failed", session="s9", command="ls"))

    def test_a_failed_call_whose_response_is_a_string(self):
        self.write_last()
        self.assertIn(QA[0], self.run_hook(response="Exit code 1"))


@unittest.skipIf(HOOK is None, "the plugin is not in this tree")
class PluginLegendTest(unittest.TestCase):
    """A plugin installed from the marketplace gets plugin/ alone: the skill and the subagent read the legend from the
    plugin's own copy (${CLAUDE_PLUGIN_ROOT}/LEGEND.txt), which the export puts there."""

    def test_the_legend_travels_with_the_plugin(self):
        plugin = HOOK.parent.parent
        for doc in ("skills/mobile-qa-witness/SKILL.md", "agents/qa-witness-reader.md"):
            self.assertIn("${CLAUDE_PLUGIN_ROOT}/LEGEND.txt", (plugin / doc).read_text(), doc)
        if (ROOT / "tools/release_manifest.txt").is_file():  # (this repository: the export copies it)
            self.assertIn("plugin/LEGEND.txt <= LEGEND.txt", (ROOT / "tools/release_manifest.txt").read_text().splitlines())
        else:  # (a release tree: the copy is there, and the same)
            self.assertEqual((plugin / "LEGEND.txt").read_text(), (ROOT / "LEGEND.txt").read_text())


if __name__ == "__main__":
    unittest.main()
