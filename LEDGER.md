# Ledger format (version 2)

A ledger is what a recorder inside a UI runtime writes; `tape.py` turns it into the text an agent
reads. The format is the contract between the two, and it is the same for every platform: an iOS
app (the `ledger/ledger.m` dylib), an Android app, a web page. A recorder for a new platform only
has to produce this file.

One JSON object per line (`ledger.jsonl`). Times are seconds on one monotonic clock.

## Records

```
{"hdr": {"v": 2, "platform": "ios-sim", "screen": [402, 874], "scale": 3, "fps": 60, "t0": 1097002.61}}
```
First line. `screen` is the root size in layout units (points, dp, CSS px); `fps` the display rate;
`clock` may name the time base.

```
{"f": 81, "t": 1097004.55, "new": [...], "ch": {...}, "gone": [...]}
```
A frame in which something changed. Frames with no change are not written. `f` counts display
refreshes and only has to grow; `t` is the time of the refresh (use the frame's display timestamp,
not "now"). Converters place samples by `t`.
- `new`: elements seen for the first time, each a full state plus `id` (integer, stable for the
  element's life), `name`, `parent` (id, absent for a root) and `depth`.
- `ch`: `{"<id>": {key: value, ...}}` with only the keys that changed. A key whose value went
  back to "absent" is sent as `null`.
- `gone`: ids no longer in the tree.
- `now` (optional): the moment the sample was read, on the same clock; a recorder writes it when a read can
  lag its refresh (a busy main thread), so that a converter can place a late sample where it was taken.
- `off: 1` (optional): a sample taken off the main thread while that thread was blocked. It holds only what
  the system itself keeps animating then (place, size and opacity of the layers under an animation handed to
  the system, and of what they hold); everything else is as the last main-thread sample left it.

```
{"decl": {"layer": 15, "name": "sheet", "at": 1097004.53, "cls": "CASpringAnimation", "key": "position",
          "from": [0, 520], "to": [0, 0], "additive": true, "dur": 0.6, "begin": 0,
          "bezier": [0, 0, 1, 1], "spring": {"mass": 1, "stiffness": 338.16, "damping": 22.07, "v0": 0, "settle": 0.677},
          "repeat": -1, "transition": "fade"}}
```
An animation the app handed to the system instead of driving it frame by frame, as declared.
Only `layer`, `at` and `cls` are required. `dur` may be absent when the platform does not say
(the tape then says so, it never prints 0). `repeat: -1` means forever. `transition` marks a
cross-dissolve of an element's content. Optional: `easing` (a string, when the curve is not a
cubic bezier: `steps(4)`, `linear(...)`), `keyframes` (count), and `timeline: "scroll" | "view"` for
an animation driven by scroll position instead of time; such a declaration belongs to every burst in
which its target changes. `begin` is the delay in seconds after `at`; only a Core Animation recorder
(`hdr.clock` = `CACurrentMediaTime`) may pass through an absolute start time on that clock instead.
`hid: 1` marks a declaration made on something that could not be seen at that moment (inside a hidden or
fully transparent ancestor). Platforms without declared animations write none.

```
{"stall": {"from": 1097005.10, "to": 1097005.22, "ms": 119}}
```
The recorder's thread missed refreshes between these times: values an app sets per frame could not
change on screen, and anything the system animates on its own was not observed, unless the recorder also
samples from a second thread (`off` frames inside the interval). A gap in which the app was away from the
screen (in the background, the display off) is no stall and is not written as one.

```
{"ev": {"kind": "keyboard", "t": 1097006.0, "to": [0, 538, 402, 336], "dur": 0.25}}
{"ev": {"kind": "safe", "t": 1097004.1, "to": [62, 0, 34, 0]}}
{"ev": {"kind": "inactive", "t": 1097007.2}}
{"ev": {"kind": "active", "t": 1097009.0}}
{"ev": {"kind": "action", "t": 1097004.50, "what": "tap 201 640"}}
{"ev": {"kind": "rate", "t": 1097005.3, "fps": 60}}
{"ev": {"kind": "touch", "t": 1097004.48, "phase": "down", "at": [201, 640]}}
{"ev": {"kind": "key", "t": 1097004.48, "phase": "down", "key": "back"}}
{"ev": {"kind": "recorder_error", "t": 1097004.9, "where": "compose", "error": "NoSuchMethodError: ..."}}
```
Things that are not element changes: the system keyboard's announced frame, the app losing or
regaining focus (a system prompt on top of it), the action the agent performed, and `safe`: the
bands at the screen edges that the system keeps for its own bars, as top, left, bottom, right
(written when first known and when they change; content lying wholly inside a band is reported as
being under a system bar, not as shown). `touch`: a finger going `down`, coming `up`
or being taken away (`cancel`) as the app's own event loop received it, in screen coordinates; the
first finger down of the last gesture is the action when no later `action` event exists, so a
recorder that sees input needs no help from whoever performs it. A recorder writes the touches of every window
of the app that it can reach, not only its main one (Android: an activity's, a Dialog's, a bottom sheet's, a
Compose Dialog's; not a PopupWindow's or a Compose Popup's, which have no way in). `key`: a key as the app's window received it (`back`, `enter`, `del`, `tab`, `escape`, `dpad_down`,
...), its press (`down`, without its repeats) and its release (`up`, or `cancel`); a key that types a character is
written as `text`, never as the character, so that what is typed (a password) stays out of the ledger. A key that
never reaches a window is not seen: an action of the on-screen keyboard (done, search) and, on Android 13 and later,
a back the app takes through its OnBackInvokedCallback. `recorder_error`: something failed inside the recorder
(`where`, `error`), written the first time it fails in that place; what it records afterwards may be partial (`where:
"compose"`: the Compose content is no longer recorded). With `stopped: 1` it is the last line: the recorder gave up
after too many failures and recorded nothing more, so a quiet ledger after it says nothing about the app. `rate`: a variable-refresh display
changed its refresh rate (`hdr.fps` is the rate at the start); a recorder judges a missed refresh
against the rate in force and writes no `stall` for the longer interval of a slower rate, and the
converter counts the frames of each burst at the fastest rate in force during it. `inactive` may carry
`why` (`alert`, `confirm`, `prompt`, `visibility`) and `txt` (the dialog's text). Other kinds
(`resize`, ...) are printed by the tape as they are.

```
{"perf": {"t": 1097010.0, "walk_ms_p50": 0.4, "walk_ms_max": 2.1, "elements": 143}}
```
Optional, at most once a second: what the recorder itself cost.

## Element state

| Key | Meaning | Default when absent |
| --- | --- | --- |
| `x` `y` `w` `h` | The element's box on screen, top-left origin. For a rotated element this is its own box (true width and height, centred where the element is), not the bounding box. | required |
| `a` | Effective opacity 0..1, ancestors included; 0 when hidden. | required |
| `s` | Scale applied to the element, 1 = natural size. | 1 |
| `r` | Rotation in degrees, clockwise positive, ancestors included. | 0 |
| `o` | Paint order among siblings (higher paints later, on top), after the platform's own z rules: `zPosition`, `z-index`, elevation. A background layer that is last in the child list but painted first gets the lowest value. Any number; need not be an integer. | required |
| `pz` | Web: where the element is painted, through the stacking contexts it belongs to (CSS paints by stacking context, not by the tree: a positioned element with a z-index, or a fixed or sticky one, deep inside ancestors that make no stacking context of their own is painted over later siblings of those ancestors, which `o` along the tree cannot say). A list of numbers compared as a list, element by element, a shorter one that is a prefix of a longer one first; a later key paints on top. It is the key of the element's stacking context followed by `[layer, z, i1, ..., ik, 0]`: `layer` 0 negative z-index, 1 in flow, 2 float, 4 positioned with z-index auto or 0 (and a stacking context made by opacity, a transform, a filter...), 5 positive z-index, 6 the top layer (a modal dialog, an open popover; its `::backdrop` just under it); `z` the z-index; `i1..ik` the tree path from that context (child index + 1 at each level). A float and a positioned element with z-index auto paint their in-flow contents as a whole, so for those contents the context is that element. Converters compare `pz` instead of the `o` path where it is present. | absent: the `o` path |
| `v` | Fraction of the box left visible by clipping ancestors, masks and the screen edge, 0..1. (The tape does not report a change that the screen edge alone explains.) | 1 |
| `ox` `oy` | Scroll offset of the element's content. | 0 |
| `bg` | Background colour `rrggbb`, or `rrggbbaa` when translucent; `""` for none. | `""` |
| `op` | 1 when the element paints its whole box opaquely (used to tell what is covered). | 0 |
| `txt` | The text the element shows, at most 80 characters then `...` (an empty editor's hint or placeholder counts). A password field's text is never written: it is a bullet `•` per character, at most 16, as the screen shows it (Android: a password input type or a PasswordTransformationMethod, Compose: a node marked Password; iOS: a UITextField with secureTextEntry, a SwiftUI SecureField). | absent |
| `font` | How a text is set: size in points and weight (`thin`, `light`, `regular`, `medium`, `semibold`, `bold`, `heavy`, `italic` added), e.g. `17 semibold`; for a text with several runs, the look of most of it. | absent |
| `tc` | The colour the text is set in, `rrggbb[aa]` (of most of it). | absent |
| `spans` | When parts of a text are set differently (a word in bold, a coloured link): the runs in order, each `{"t": text (30 characters at most), "f": font, "tc": colour}`, at most 6. | absent |
| `bc`, `bw`, `bs` | A border: its colour `rrggbb[aa]` and width, and `bs` the sides that have it (`top right bottom left`, some of them) when not all four. On iOS also a border React Native draws as a stretched bitmap, read from that bitmap's edges (with `rad` for its corner). | absent |
| `sc`, `sw`, `sf`, `sp`, `sd` | What a vector shape draws: its line's colour and width, its fill colour, the point (screen units) where its line begins, and `sd` which way the line turns on the screen (`cw` clockwise, `ccw` counter-clockwise). | absent |
| `oc`, `ow` | An outline drawn just outside the box (a focus ring, web): its colour and width. | absent |
| `cap` | How a vector shape's line ends: `round` or `square` (absent: cut flat). | absent |
| `sh` | A shadow the element casts: `[colour rrggbb, strength 0..1, blur radius, offset x, offset y]`. | absent |
| `el` | Android: how far the view is raised (its `z`, elevation plus translation, in dp); the system draws a shadow under a raised view with an outline. | absent |
| `img` | Identity of the bitmap shown: `<width>x<height>#<id>`, plus `@<source>` when a name or URL is known. An id that starts with `~` marks a picture known only by its place (the runtime says "an image is here" but its bitmap is out of reach): the size is then the box on screen in pixels. | absent |
| `il` | Whether the element's picture has loaded (an `<img>` with a source, a CSS background image): 0 not yet (or it failed), 1 loaded (complete, with a natural size). The frame in which it turns 1 is when the picture arrived; `img` appears in the same frame. | absent: not a picture, or not said |
| `se` | Stroke/progress fraction 0..1 for shape-like elements. | absent |
| `st` | What a control says about itself, as words separated by spaces: `selected`, `checked` / `unchecked` / `mixed`, `disabled`, `focused` (a text editor that has the input focus). | absent |
| `rad` | The radius of the element's rounded corners (iOS: corner radius of a clipping or bordered layer; web: border-radius; Android: a shape drawable's corner or a clipping outline's, a Compose background's rounded shape). A converter treats the corners as open when it asks what the element covers. | 0 |
| `bl` | 1 on an element whose box blurs whatever was painted before it (a frosted bar, `backdrop-filter`): what lies under it cannot be read, so converters treat it as a cover. Where a mask limits the blur to part of a layer, the recorder writes that part as an element of its own named `blur-region`. | 0 |
| `surf` | The element draws pixels the recorder cannot describe: `"drawn"` (custom drawing), `"metal"`, `"video"`, `"web"`, `"canvas"`. The tape then says so and a crop is attached. Descendants that the runtime can still describe (Compose semantics under its host view, a web view's layers) are recorded as ordinary elements under it. | absent |
| `sv` | Surface version: an integer that grows each time a `surf` element presented new pixels (a redraw, a video frame). Says when an opaque surface changed. | absent |
| `mir` | 1 when the element is shown mirrored. | 0 |
| `d3` | 1 when the element is turned out of the screen plane (a flip, perspective): its box is a flat projection and `r` is not meaningful. | 0 |

`name` is the developer's identifier when there is one (accessibilityIdentifier, testID,
resource-id, `id`/`data-testid`), otherwise the class or tag name.

## Semantic trees

Where a runtime draws its content into surfaces that hold only pixels (Jetpack Compose, SwiftUI),
the recorder reads the runtime's own description of the screen instead (the Compose semantics
tree, the accessibility tree under a SwiftUI hosting view) and writes its nodes as ordinary
elements under the host: `name` is the test tag or accessibility identifier, else `Text` or
`Image`; `txt` the text or accessibility label; `st` the state. Such a tree says what the runtime
reports, which is not always what is painted: a label can stand for several drawn strings, and a
picture without a description has no node. On iOS these elements take their place from the model
and follow their hosting view when it is animated as a whole; motion inside the hosting view shows
only in its layers.

## What a recorder states about itself

A recorder samples the UI's state after each frame's changes; on most platforms it cannot prove the
compositor presented exactly that state at that refresh. Where the platform offers an independent
witness (before/after screenshots, damage rectangles, frame timelines), the pipeline uses it:
`tape.py` compares screenshots taken before the action and after settling and reports any change
the ledger does not account for. A run directory holds them as `before.png` and `final.png`; a
`before.t` file beside them gives the moment the first one had been taken, in seconds on the
recorder's clock. The converter refuses a "before" picture stamped later than the action and says
that nothing checked the tape against the pixels, which is better than a comparison that cannot fail.

## Rules for a recorder

1. Sample what is actually presented in each refresh, after the frame's changes are committed.
2. Write a frame only when something changed, and only the changed keys.
3. Never guess: when a region's pixels are outside what the recorder can describe, mark it with
   `surf` instead of leaving it out.
4. Stay cheap: the recorder must not turn a smooth animation into a janky one. Report `perf`.
5. Round to what matters: 0.1 for geometry, 0.001 for opacity and scale, 0.1 degree for rotation.
