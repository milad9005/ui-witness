---
name: mobile-qa-witness
description: Rules for mobile QA through the witness (an agent-device launcher that records a text tape of each UI action). Use when AGENT_DEVICE points at the witness, when "[tape]" lines or a tape.txt appear, or when a QA row is about something transient (a toast, a self-closing viewer, a label that flips back, fading controls, a flicker, content arriving late).
---

# Mobile QA with the witness

The witness wraps the `agent-device` CLI. Every command goes to the real launcher unchanged (same output, same exit
code). Each action that touches the screen (press, fill, scroll, swipe, back, ...) also gets a run dir with
`before.png`, `final.png`, `tape.txt` (what moved, appeared, vanished, changed text, stalled, and when) and a short QA
summary: 0 to 6 plain lines of what a screenshot would miss. The lines are printed on stderr, each starting with
`[tape] `, and kept in `<witness home>/last.txt`: by default (async) at the start of the next witness command's
output, since the step settles in the background (see Async mode); with `WITNESS_WAIT=sync`, after the action's own
output.

**It is a second witness, not the judge.** In its benchmark about 8 to 11 of every 100 tape sentences were false.
Never decide a QA row on the tape alone.

## Trust order

1. **The screen.** Look at `final.png` (and `before.png`) or your own screenshot and write down what you see *before*
   you read the `[tape]` lines or `tape.txt`.
2. **Code, logs, a screen recording**: check any timing or ordering claim you rely on against one of them.
3. **The tape.** Use it for what happened *between* the action and the settled screen: things that came and went (a
   toast, a viewer that closed by itself, an optimistic label then a rollback, controls that faded), a flicker, a jump,
   content that arrived late, a stalled main thread, a screen that came in twice.

When the tape and the screen disagree, the screen wins; say so in your output.

## When to read the tape

- Read the QA summary after every action you rely on. `nothing a screenshot would miss` means the summary found
  nothing; it reports only what the recording shows clearly, so it can miss things.
- Open `tape.txt` when a row is about motion, timing or something transient, or when the summary names something you
  need to pin down. Its notation is in `${CLAUDE_PLUGIN_ROOT}/LEGEND.txt` (this plugin's copy; also printed by
  `$AGENT_DEVICE witness legend`): read it once, before your first tape.
- Skip the tape for rows a screenshot settles (static layout, final text, a colour that stays).

## Lines to act on

- `the app was no longer in front at the end of the step (crashed | not responding | left: ...)`: report it with the
  crash or ANR lines it gives (expected only after `home`).
- `the recorder wrote an error ...` or `the recording is partial ...`: the tape may be incomplete; say so.
- `recorded: <run dir>/tape.txt`: the run dir with the pictures and the tape.
- `off: ...` / `not recorded: ...`: only the recording is affected; the command ran. Follow what the line says (for
  example a locked phone: unlock, then repeat the action if it matters). `<app> is not running` is said once: later
  actions pass through without `[tape]` lines until the app runs again.
- `error: ...`: the witness itself failed; the command ran normally. Pass the line on.

## Async mode (the default)

The call returns as soon as the driver returns; the step settles and writes its tape in the background. Its `[tape]`
lines come at the start of the **next** witness command's lines, or ask for them:

```sh
$AGENT_DEVICE witness last --wait     # waits for a step still settling, prints its lines
```

The next action ends a step still settling (its final picture is the screen at that moment). So when a row depends
on what an action led to, run `witness last --wait` before the next action, or use sync mode for that action
(`WITNESS_WAIT=sync`: the call waits for the step and its lines come with it).

## Privacy

- Prefix with `WITNESS=0` every command that opens, acts on or leaves a screen with personal data (an account or
  settings screen showing an e-mail, a payment form): `WITNESS=0 $AGENT_DEVICE press @e7`. No run, tape or
  report keeps it (the recorder's own working ledger still does: README, Privacy).
- Type only test passwords. A password field's text is hidden where the recorder can see it, not inside a web view.
- Run dirs, tapes and pictures stay on the machine: do not paste them into PRs, tickets or external tools; quote the
  one or two lines that matter instead.

## Other rules

- One action at a time on a device, never two in parallel.
- Several agents on one machine: each sets its own `WITNESS_LABEL=<a plain name>`, so their runs and `last.txt` stay
  apart (`<witness home>/<label>/`).
- No performance or jank numbers while the recorder is attached (about 5 ms of main-thread time per frame). Restart
  the app without it for those.
- Android: debuggable builds only; a release build prints `off: ... is not a debuggable build` and is not recorded.
- Canvas, video, maps and web-view interiors are not described (the tape says so and attaches a crop); on very busy
  screens what is on top can be wrong.

## How to report

Only when the tape changed something: it disagreed with the screen, showed something the screenshot missed, or
decided a row. Then, per finding:

- what you saw on the screen yourself (written first);
- the `[tape]` line(s) or 1 to 5 tape lines that mattered, quoted, with the run dir;
- how you checked (screenshot, code, logs, recording) and the verdict: right, partly right, wrong, not useful;
- any false sentence, quoted, with what is true instead.

Otherwise, no report: the summary of your QA work is enough.
