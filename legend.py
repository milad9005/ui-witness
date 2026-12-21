"""Writes LEGEND.txt: how to read a tape. It is sent to an agent once (it can live in a cached system prompt)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tape  # noqa: E402

EXTRA = """
The first line is "<screen width>x<height> f0-<last frame> @<frames per second>"; coordinates are in
layout units with the origin at the top left.

"Before: the screen showed text ..." lists the text visible before the action, top to bottom (a text in a box of a
unit or less, a label for screen readers, is not drawn and never listed); the rest of
the tape is only what changed after it.

Content and state lines name things by value:
  X text "A" -> "B" @F            the text X holds changed at frame F ("for N frame(s), then back" = a flash;
      "@F, back by @G (the main thread did not run in between ...)" = a flash whose time on screen is unknown).
      When a cross-dissolve of X is declared around @F, the old content fades into the new over that duration.
  X text changed N times fA-B: "first" -> "second" -> "third" ... -> "last"     a ticker (its box follows its text
      and is not tracked: the header gives the box it had at first, and "; its box followed the text: w A -> B"
      where it ended up)
  X image set|replaced @F (WxH px[, source])   X now shows a bitmap of that pixel size (and file or URL name when the
      runtime knows it); the tape cannot say what it depicts
  X color aaaaaa -> bbbbbb ...    background colour, rrggbb (a fourth pair is alpha)
  X stroke P% -> Q% fA-B / g g g  progress of a ring or bar, with the 25/50/75% gate frames
  X rotation A -> B deg fA-B / g g g      X content offset y A -> B fA-B / g g g   (a scroll)
  X showed A..B, now shows C..D   what a scrolled container displays before and after (rows at least half in view;
      "and part of E" = a row less than half in view; "(E is in range but covered ...)" = hidden under something
      pinned on top); "newly visible text" lists the texts that can now be read and were not there before
  X content offset y A -> B fA-C, stays there until fD, back at A by fE     a scroll that went out and came back
      "(E lies within the top N pt, the status-bar area; the first one below that area is F)" = E is on screen
      only where the system draws its clock and indicators, so the first row in the clear is F;
      "(E reaches below the status-bar area ... but its text lies within it)" = E is the top row a user sees,
      with its label under the clock and indicators
  X visible part P% -> Q% (clipped or masked)     X reveals text "..."      what a mask or clip uncovered
  X appears showing text "..."    X was not visible before; this is what it shows now, texts in reading order;
      "fill rrggbb[aa]" is its own background, "N filled box(es) (colours)" unnamed coloured boxes inside it
  X (first seen @F): x y w h      a track header of something that did not exist before frame F: the pose is where
      it was first sampled, and nothing is known (or claimed) about it before that frame
  (a header's box is the box on the screen, with any scale already applied: "s=80" is told besides, not to be
      applied to the box again)
  X keeps spinning: about N turns (net) in fA-B     a rotation of one and a half turns or more, summed up; with
      "(already turning when first sampled)" the count starts at the first sample that showed it turning
  a text in X "A" -> "B" @F       one of several unnamed labels inside X changed (X text ... = X's own text)
  text "A" in X is hidden fA-B (clipped or masked away), then shown again
  X is visible only fA-B (N frame(s)) showing text "..."     something shown and gone again within the burst
      (showing text "3", then "2" from fC, then "1" from fD: what it said changed while it showed, or while it
      blinked out between showings)
      ("on screen" everywhere means: at least one unit of its box inside the screen, and not fully transparent)
  X removed from the screen @F
  X (its container)               the unnamed layer that holds X and moves it, e.g. a screen's transition container
  the temporary wrapper around X was removed @F    transition scaffolding went away; X itself left only if the tape says so
  X appears @F at x,y (WxH) showing ...    something that turned up there and stayed; it has no track of its own
      "; first visible @F" at the end of an appearance = it came that late in the burst (no track of its own tells when)
      "A filled rrggbb" in an appearance = the named element A inside it has that background
  X is called Y from @F (the same element under a new identifier ...)     e.g. a navigation bar taking the next screen's name
  X is fully covered by Y the whole time    the change happened but the user could not see it
  X ends fully covered by Y (from @F)       X (which keeps animating) is fully covered by Y from @F
  X stands for N elements that move exactly alike: A..B     one track written for all of them
  Hold A-B X.y=V, then jumps ...  X alone held still mid-motion while other things kept moving (typical of a blocked thread)
  X: keeps changing back and forth ... a loop      Runs for the whole capture: ...     endless animations, named once
  "Starts with the action|N ms after the action ..., until it is removed M ms after the action: ..."   an endless
      animation that did not run for the whole capture (a spinner that came and went)
"Later, N ms after the first change" starts a later burst of change (content that arrived after a wait).
N runs from the first change of the first burst to the first change of this one. Its frame numbers
restart at f0, and as in every burst the first change is a few frames in (the frames before it are rest).
"Main thread did not run between fA and fB (N ms)" (several: "N times: fA-fB (ms), fC-fD (ms)"): fA and fB are
refreshes the app was served, and none was served between them, as the recorder reported it. A sample read late
(after a busy main thread) is placed one frame before the moment it was read, which can be inside such a gap.
The exact rule: a sample keeps the refresh time it carries unless it was read more than two frames after that
time AND a main-thread gap begins at that very refresh; only then is it placed one frame before its read time
(and never onto or past the sample after it).
"before f0" / "after fN" = the gap reaches outside the frames this burst prints.
"... but what the system animates on its own was sampled from a second thread (N samples inside the gap, of place,
size and opacity: rows of those run through it)": the recorder kept reading the animations the app had handed to the
system while the app's own thread was blocked, so x, y, w, h and a rows, gates and turns of those elements inside
the gap are observed values. Rows of anything else (scale, rotation) rest on the samples at the gap's two ends, and
so does everything of an element the second thread did not sample. A sample is not taken (or not used) while the
blocked turn itself had handed new animations to the system: the layers then already hold values the screen has
not shown. The exact rule for a ledger that holds such samples: a second-thread sample is ignored when an animation
was declared after the main thread's last sample was read and no later than the second-thread sample was read.
Values the app sets itself could not change in that time (a visible freeze for such animations); animations
handed to the system may have continued unseen. Treat values between those two frames as unknown. A row that
would begin inside such a gap is written from fA, the last frame sampled before it, unless a late sample was
placed at that very frame (a cohort row keeps its own start,
from which its "+n" gates count: read a start inside a gap as "by the first sample after it").
"Main thread did not run for N ms up to|between the action and fA (the first sample)": the gap came before anything of this
change was sampled, so its start is unknown; an element first listed away from its usual start was first
seen there, already moving.
"Frame rate: 120 Hz fA-B, 60 Hz fB-C (frames are counted at R Hz ...)": a variable-refresh display. A burst is counted
at the fastest rate in force between its first and its last change; where the display ran slower inside it the samples
are several frames apart, by design (not a stall). A rate that held only in the frames of rest before or after is
listed for those frames, which are still counted on the burst's clock; a boundary frame belongs to the later rate
(a change of rate that fell between two refreshes is put at the nearer frame).
"Action: touch at x,y, lifted N ms later" is the touch as the app itself received it ("moved to x2,y2 and lifted"
= a drag or swipe; "Action: double tap at x,y (the first touch is the action)" = quick taps in one place, also a mouse
press on a web page). "The action" is the moment the finger went down; "Finger lifted @F" marks the lift in the
burst's frames. Most controls act on the lift: what comes before @F is press feedback, what follows is the response.
A row "A-B x V / -" has no gates because the value ends where it began; when it turned once on the way it is written
as two rows instead, the way out and the way back, each with its own gates.
"inside X, N parts changed along with it, their paths not listed: ..." sums up the inner parts of something that
itself changed shape or faded (the items of a bar that collapses): how many ended invisible, and where the rest ended.
"Action announced by the driver: "..."; the app itself received no touch after that": the tool that drove the app said it
was about to act; no touch reached the app (a key or system gesture such as back, or the action was never delivered).
"The driver reported: ..." is that tool's own account of the outcome, when it left one.
"The first change in the app's own layers came N ms after the action": where the first changed sample of the app's
layers lies on the tape's frame axis (its refresh time; for a sample read late, one frame before the read), not the
moment the read finished (the system keyboard or a system prompt may have reacted earlier: they are reported as events).
"(as first sampled: ...)" = a main-thread gap came before that sample, so the change may have begun earlier.
"f0 below is N ms after the action" (alone as "The frames: ...", or after the first change) places the action on the
first burst's frames: frame fK of that burst is N + K x (1000 / fps) ms after the action.
"(cut off by the screen edge)" / "(partly covered)" after a text in "Before:": less than half of it is on screen / a
third or more of it lies under something opaque.
"X appears ... (under Y, in view from @F)": X came into being behind something opaque and could be seen from frame F.
"X state plain -> selected @F" and "Before, by their own account: X selected | Y checked": what controls say about themselves
(a selected tab, a switch that is on, a disabled button), where the runtime exposes it.
"X was off the screen from @A and is back @B": X was taken out of the tree and put back within the burst (a
transition handing a screen from one container to another); its track runs on through the break.
"X was on screen fA-B, then pushed out of view and dropped from the tree": a list let go of a row that had moved off
screen; it is not gone from the list. "; dimmed: "A" to N%" at the end of an appearance line: that text is drawn at that share of its container's opacity.
"; state: X selected | Y>control holding "A" checked": what the controls that arrived say about themselves.
A text that lies wholly under something opaque painted later, or under a picture, is not listed as shown.
"No action marker ..." means the recording does not know when the action happened: all times count from
the first change the recorder saw ("... and no rest of 0.8 s or more before the change": not even a pause tells
where the action may have been).
"(what arrived @F at x,y is a window of its own ...)" (Android): a dialog or menu has a window of its own; how the
system brings that window in and what it does to the screen behind it (dimming) is not recorded.
"Across the gap between fA and fB: X y V1 -> V2" gives the last value sampled before a longer gap and the first one
after it (", then V3 at fN" = a catch-up jump in the very next frame); the path between is unknown. Only the three
longest gaps of a burst get such a line.
"Declared animations" lists what the app handed to the system instead of moving things itself, as
"@frame element property values curve": a spring gives stiffness k, damping c, mass m and damping ratio
zeta; "by [dx,dy]" is a relative move; "flipping by N deg about the vertical (y) axis" is a turn out of
the screen plane; "cross-dissolve" is a fade between old and new content.
"none (values were set per frame)" means the app (or its animation library) moved things itself.
A declaration is stamped with the moment the app made it (on the web: the animation's start on the page's timeline,
which is the frame after the style change); the sample that first shows its effect carries its refresh time, which
on iOS lies about one frame earlier: "X text "A" -> "B" @5" and "@6 X cross-dissolve" are one event.
"(on something that could not be seen when it was declared: hidden, transparent or off the screen)" after a
declaration (iOS only) means the target was out of sight at that moment AND is out of sight where it rests: the
animation runs without showing. Something that enters from off the screen, or fades in, is not marked.
"The pixels at x,y WxH changed inside X" names a region in 8-unit tiles where the pictures differ: an approximate place,
not the exact bounds of the change.
"N other layers unchanged" counts the layers that lie on the screen, are neither transparent nor clipped away, and have
no change of any kind recorded in the burst; whether something else covers them is not considered. "(declared N ms before f0)" marks an animation declared earlier (with a delay) that plays
in this burst. "unnamed-CALayer" is a layer the recorder does not walk, such as a mask; "X's mask" when it knows whose.
"Before: ... "A" (within the status-bar area)" = that text lies where the system draws its status bar.
"@A-B N animations on M element(s) (...): properties, each with its own values; curve": a long list of declared
animations that share one curve (a bar re-laying out its parts), told together.
A row normally ends where its value rests for 7 frames or more; a value that creeps a pixel at a time with rests
between the steps (an ambient drift) is written as one slow row across those rests.
"N element(s) drift slowly through this burst (ambient motion: each stays within P pt of its place and size ...)":
things that keep shifting a little for most of the burst (a floating card); they are named, their paths are not listed.
"Still changing when this report was cut at 4 s": the burst did not end, the report of it did; what follows under
"Later" is the same change going on. A screen with ambient motion never comes to rest.
"The page loaded a new document @F: its clock starts again, so this tape ends there": a web page that navigated after
the action; the tape stops at that moment and Screen now is the screen just before it, not the new page.
"System keyboard shows ...: its top edge ends at y=Y, height H; it covers A, B": the keyboard's final place, and
the named things of the app that end up under it.
"X is a snapshot surface ... (it appeared @F exactly where A was, as that was hidden: a picture standing in for it)":
the system swapped A for a picture of it, which is what then moves.
"X: N of its internal layers changed ... (something inside it moved by dx,dy)": how far the layer that moved most went.
"Later, N ms after the first change, the same change going on": the burst above was cut by the 4 s limit; this one's
f0 is the next sample after its last frame (no frames of rest lie between them).
'(the "before" picture was taken N ms before the action and the app's layers changed in between ...)': the picture
is not the screen the action started from.
"X shows a picture of its content from @F (a snapshot ...)": the system replaced X's live views by a picture of them.
"X (which kept animating) is removed @F after shrinking from WxH to wxh": an endless animation's element dismissed.
"; its text in view from @F" at the end of an appearance: the thing was there from the frame given, its text later.
"X reveals text "A", fill rrggbb": what a growing clip uncovered, text and background.
"SwiftUI draws part of this screen: N of the M texts ...": those texts are accessibility labels, not drawn glyphs.
"The frame SwiftUI reports for X (left edge A..B, ...) keeps stretching and shrinking around a part that never
changes": SwiftUI's frame for X takes in something drawn over it that sweeps to and fro (a sheen). The tape then
uses the part every sample contains as X's box, and gives X no motion rows for it.
"fully covered" means no part of the element's on-screen box (the box around its corners when it is turned) is left open.
Lists are cut: an appearance or a "newly visible text" line gives at most 12 texts, "Before:" 10, each text at most
40 characters (30 in "Before:"); "(+N more)" counts what is left out, "the first 3:" marks a cut list of picture sizes.
Thresholds: "visible" and "shown" mean an opacity above 2%; "dimmed" is given below 60% of the container's opacity.
"N element(s) go on shifting by less than a unit until fN": nothing to see, but the burst lasts that long because of them.
"Read from the pixels of the settled screen": a second witness for content. Text recognition was run on the final
screenshot and set against the tree, knowing nothing of the app. "drawn, in no element's text" = words on the screen
that no element accounts for (a hint, text inside a canvas or web view, a system prompt, text the runtime does not
expose); "X "A" reads "B"" = the element's own text is A (often an accessibility label) but B is what is drawn in its
box; "in the tree, not read from the pixels" = an element has that text, yet nothing like it was recognised there (an
icon carrying only a label, something covered or blurred, text too faint, or simply missed by the recogniser: the
line says nothing was read there, not that nothing is drawn); "drawn text that changed colour since
the "before" picture: "A" at x,y c1 -> c2" = the same words in the same place in both pictures, in another colour
(a selected tab's tint). Recognition can misread: a stray character next to a word is usually an icon. These lines
speak of the two screenshots only, not of what happened in between.
"...; between the two pictures its pixels changed in x,y (WxH), from c1 to c2 (N% of its box differs)" and
"a c patch moved from x,y (WxH) to x,y (WxH)": what the before and after screenshots show of a surface the recorder
cannot look into, in words. The box is that of the changed pixels; c1 and c2 are colours really found among them:
the most common one, "c and d" when two share the place, "many colours (most of all c)" otherwise (colours are
grouped in steps of 16 per channel; c is the middle colour of the largest group). The box is that of every pixel
that changed at all within 4 units of the place. Up to two
places are given, the largest first; "and in N smaller or further place(s)" counts the rest. Endpoints only.
"Screen now (...)": the settled screen, whole, as a screenshot of it would show it: every element that shows something
of its own (a text, a picture, a fill, a state), nested as held, in reading order (of two things that meet, the
later line is painted over the earlier), each "name "text" left,top-right,bottom (wxh)" and then: "fill rrggbb[aa]" its background
("(drawn rrggbb)" when the screen shows that colour a unit or two off, by colour management),
"font 17 semibold" how its text is set (semibold and heavier weights look bold on the screen; regular and lighter do not), "text rrggbb" the colour of its letters ("(read from the pixels)" when the
runtime does not say), "runs: "A" ... | "B" ..." parts of the text set differently (a bold or coloured word),
"letters left,top-right,bottom" where the letters are when they fill much less than the box, "round N" corner radius ("upper corners round about N (from the pixels)" when the runtime does not say but the
screenshot shows them rounded, as on a system sheet),
"border W rrggbb" ("border bottom W rrggbb" when only some sides have it, like a row's divider at its bottom edge),
"line rrggbb W wide, drawn N%, starting at x,y, running clockwise" (a vector shape's line, how much of it is drawn,
where it begins and which way it goes round on the screen), "its line's paint spans l,t-r,b (from the pixels)" where that line's paint reaches on the screen (a line is
centred on its path, so it reaches half its width beyond the path), "shape filled rrggbb", "round line ends" (a line's ends are rounded; a line without it ends cut flat), "casts a shadow
rrggbb at N%, blur B, offset x,y" (an element without it casts no shadow of its own; a system material may still
draw a soft one), "raised N dp (Android draws a soft shadow under it)" an Android view's elevation, "outline W rrggbb (drawn just outside the box)" a focus ring or outline, "ink left,top-right,bottom" the tight box of a text's letters in the screenshot (the top
of the capitals or ascenders to the lowest descender; a text's box is larger), "words' ink x "A" l-r, "B" l-r" where each
word's letters start and end along the line (the white space between words is the gap between them), "text caret" the blinking caret,
"drawn in N lines (from the pixels): "first" / "second" / ..." a text that wraps, line by line as the screenshot's
reading gives them (more than 8: the first three, "...", the last two), "picture WxH px (crop: ...)" a picture and a small crop of it showing what it depicts ("drawn as flat tiles, C across x R
down (column edges at x ...; row edges at y ...), rows top to bottom, each left to right: c c c / c c c" when the picture is
a grid of flat colours: every tile's colour, read from the screenshot), "progress N%" a progress indicator's value, with "its paint rrggbb spans l,t-r,b, leaving the top-left
quarter of that span empty, drawn with strokes about W wide (from the pixels)" what it draws (a ring, a bar), "drawn surface (draws its
own pixels)" a view that paints itself, with "its drawing spans left,top-right,bottom (wxh) on rrggbb" where its
painted pixels lie on its own background, and a crop, "turned N degrees" (rotated clockwise by N; for something that keeps turning, the tilt its edges show in the
screenshot and which way its top edge slopes are read from the pixels and given too; "its paint spans l,t-r,b" is
where a turned shape's corners reach on the screen), "system material, looks rrggbb round about N (from the
pixels)" a card or bar the system paints from a material (glass, blur) that has no fill of its own ("drawn at
l,t-r,b (wxh)" where it shows when the system draws it smaller than its view: a search field's pill inside a full-width bar; "casts a soft
shadow below it (from the pixels ...)" when the screen under it is darker and fades out), "N% on screen" (cut by the
screen's edge), "N% visible (clipped)" (cut by something that holds it), "N% under X" (that much of its on-screen
part lies under the opaque X, or under the system keyboard; a fill that lets almost nothing through counts as opaque),
"seen through the see-through X (rrggbbaa) over it" (a scrim or overlay lies over it: it shows darker or tinted), "opacity 0.40", a state ("selected", "checked", "focused", "disabled"), "under the
status bar". What is wholly under something opaque (one thing, or several together such as a header and a menu) is left out of the list and named at the end ("wholly covered by
something opaque, so not seen ...": each with its box and what covers it; none of it shows on the screen). In the brief form only what is not as it was before the action
is listed in full; "(unchanged since before the action, in short: "text" l,t-r,b; picture l,t-r,b ...)" gives the
rest of the screen's texts and pictures by place (read it with the screenshot). A list
longer than 80 elements ends with "(+N more elements, further down the list: ... lie within l,t-r,b ...)", where the
rest of them are on the screen, and their size and rows when they are all alike. Lines in brackets at the top:
"(status bar text rrggbb (light|dark))" the colour the system draws its clock in; "(status bar reads "9:41" at
left,top-right,bottom, ink l,t-r,b)" the clock (and other status bar text) as read from the screenshot: the reading's
box and the tight box of its letters; "(a black camera cutout (pill) at ...)" the camera's cutout seen in the screenshot; "(status bar
crop: ...)" a picture of the status bar (its icons); "(system keyboard ... (crop: ...))"
a picture of the keyboard the system draws; "(keyboard suggestions, left to right: ...)" the words in its suggestion bar as
drawn, with their typographic quotes; "(keyboard bottom row reads: ...)" the word labels of its bottom row (the space
bar's language, "123"); "(a system blur (the scroll edge effect) lies over ...)" iOS blurs what scrolls under
the top or bottom edge: colours there spread past their own edges, and the screen's edge colours at its middle are given; "(since just before the action: new A; moved or resized B; changed look C; every other listed element is as it
was)" which listed elements differ from the recorded layers just before the action; "(before the action the
screen's main background was rrggbb)" (from the "before" screenshot, or from the
recorded layers when that screenshot was taken after the action began). An
element whose fill shows nowhere, because what it holds and what lies over it paint all of it, gets "fill rrggbb (none
of it seen: ...)". An opaque or translucent fill the screenshot shows uniformly darker, where the element can be seen, gets "but shown dimmed
as rrggbb (something darkens the screen over it)": a dialog's scrim the system draws ("but shown faded as rrggbb
(something lightens the screen over it)": a fade toward white drawn over it); the texts it holds then get "text rrggbb
(shown dimmed as rrggbb)" too. "text rrggbb (its letters look rrggbb in the screenshot: ...)" when the screenshot's
reading of that very text finds its letters a plainly different colour (a gradient or veil over them). "(the status bar area is black from edge to edge ...)" when nothing is drawn
in it. "(at the right screen edge the outermost pixels differ ... at y a-b ...)" a thin mark at a screen edge that
no element accounts for (on Samsung phones, the edge panel's tab). A
translucent fill is given as "fill rrggbb (translucent: rrggbbaa over what is behind)": first the colour the screen
shows there, then the see-through colour that makes it.
"Checked against a film of this run, picture by picture": a third witness, for the frames between the screenshots.
The run was filmed while the recorder wrote each refresh's number on the screen, so every picture of the film names
the sample it belongs to. For elements with a plain fill, "X box within A pt on average, B pt at worst" is the
largest distance between the element's edges in the sample and in the picture, and "X opacity within ..." the
difference in opacity, over the pictures taken while it changed (the worst picture is where it moves fastest).
Small numbers mean the tracks above describe what the screen showed, frame by frame; elements not named were not
followed (no plain fill, or one shared with another element).
"X takes over text "A" @F (the same words in the same place under a new holder; ...)": a label was moved from one
container to another, or made again in the same place (a back button's title when a push ends, a tab's icon when
the selection changes). The words and the place are the same; whether their colour or style changed is not known.
"X text "" -> "A" @F; its placeholder "B" goes away": the field was empty and showed the placeholder B until then.
"(inside X)" after a text read from the pixels: X is the surface that paints its own pixels there, or else the
smallest named element around the middle of the text.
" drawn in the system keyboard's area ...": sentences recognised where the system keyboard is up (a tip or a prompt
the system shows over its keys; the keys themselves are never listed).
"N unnamed layer(s) of the system or the framework also changed, not listed": helper layers without a name of the
app's (bar backgrounds, text containers, recycled cells of a UI framework); what they show is told through the
named things that hold them.
"inside X, the text "A" travels from x,y to x,y fA-B on a transition helper that is removed @F": the system
carried a text across (the old title of a navigation bar sliding to the back button's place) and dropped the carrier;
"..., where it goes out of sight; its transition helper is removed @F" = the text left the view at the place given,
before the carrier was dropped.
"blur-region" is a part of the screen that the app or system blurs (a frosted bar): what lies under it is smeared
and cannot be read, so it counts as a cover ("under blur-region", "covered").

Limits the tape states itself:
  X is a web|metal|video|drawn|canvas surface ...   X paints pixels the recorder cannot describe
  X redrew itself N time(s) ...                      a self-drawn view changed inside
  System keyboard shows|hides ...                    drawn by the system, outside the tape
  The pixels at x,y WxH changed ..., but no layer the recorder tracks did    the before/after
      screenshots differ where the tape has no explanation (a system prompt, web or video content)
  "crop of X ...: <file>" and "Crop: <file>" point to a small image of exactly that region. Open it
      only when the question is about what that region looks like. "crops of X before and after" are two pictures of
      one screen region, the place X has at the end: when X moved or appeared, the first shows what was there before.
  "N unnamed layer(s) of the system or the framework also changed"   helpers that carry nothing named by the app
  (no before/after screenshots ...) or (the "before" screenshot was taken after the action began ...)
      nothing compared this tape with the pixels: a system prompt or opaque content could be missing
If none of these lines appear and nothing is listed as changed, nothing changed.
"""

text = tape.encoder.legend().replace("No header is sent.", "").rstrip() + "\n" + EXTRA
(Path(__file__).resolve().parent / "LEGEND.txt").write_text(text)
print(f"{len(text)} chars, ~{len(text) / 3.5:.0f} tokens")
