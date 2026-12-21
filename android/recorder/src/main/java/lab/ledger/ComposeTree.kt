package lab.ledger

import android.graphics.Matrix
import android.view.View
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.isFinite
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.findRootCoordinates
import androidx.compose.ui.platform.ViewRootForTest
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import java.util.IdentityHashMap
import java.util.WeakHashMap
import kotlin.math.abs

/**
 * Adapter to the Compose UI testing API, deliberately isolated from the View walker.
 *
 * It runs on the main thread in every drawn frame, so it must be cheap: a node's place is worked
 * out from the semantic node above it (not asked from the root each time), clips are followed once
 * per frame along the chain they sit on, and what was read from a node's semantics and modifiers
 * is kept for as long as those objects stay the same.
 */
internal object ComposeTree {
    private val ids = WeakHashMap<View, MutableMap<Int, Int>>()

    /** What was read from a node last time, valid while the objects it was read from are unchanged. */
    private class Known {
        var config: Any? = null
        var tag: String? = null
        var text: String? = null
        var stroke: Double? = null
        var state: String? = null
        var modifier: Any? = null
        var paint: ComposePaint.Paint? = null
        var font: String? = null
        var ink: String? = null
        /** The fill as the ledger writes it, worked out when the paint is read. */
        var background: String? = null
        /** The element's id (0: not yet looked up), and the walk that last saw the node. */
        var id = 0
        var seen = 0
        /** A picture known by its place ("WxH#~id"), kept while its size in pixels is the same. */
        var place: String? = null
        var placeWidth = -1
        var placeHeight = -1
    }

    // (A value here can hold its own key: a node's semantics configuration and modifier chain carry the app's
    // lambdas, such as a click handler that captures the activity, whose window holds the root view. A WeakHashMap
    // never drops such an entry, and the activity would outlive its destruction. `forgetDetached` drops what was
    // known of a root no longer in a window: it is only a cache. `ids` holds plain numbers and keeps a root's ids.)
    private val known = WeakHashMap<View, MutableMap<Int, Known>>()

    /** Drops what was known of every root view that is no longer attached to a window (an activity was destroyed). */
    fun forgetDetached() {
        known.keys.removeIf { !it.isAttachedToWindow }
    }

    /** Where the time of a walk goes (ns): geometry, clipping, semantics, alpha, paint, children, the rest of a node
     *  (its fill's box, its picture, its record). Only while `timing` is on (files/ledger.timing). */
    val spent = LongArray(7)
    @JvmField var timing = false

    // Shared by the walks, one at a time, and emptied for each: a new map every walk grew its table again and again.
    private val alphas = IdentityHashMap<Any, Float>(512)
    private val layers = IdentityHashMap<Any, ComposePaint.Above>(512)
    private val climb = ArrayList<Any>()
    private var walking = false

    /** Counts walks, so that a node can tell whether this walk has seen it. */
    private var walks = 0

    fun isRoot(view: View) = view is ViewRootForTest

    private class Pass(
        val capture: Capture, val ids: MutableMap<Int, Int>, val known: MutableMap<Int, Known>,
        val alpha: Float, val density: Float, val window: Clip, val output: MutableMap<Int, Element>,
        /** Where the root coordinator lies on the screen, for the clips of the layers above a node. */
        val screen: Place?
    ) {
        val stamp = ++walks
        // (a walk inside a walk, which does not happen, would get maps of its own)
        val shared = !walking
        val alphas = if (shared) ComposeTree.alphas.also { it.clear() } else IdentityHashMap()
        val layers = if (shared) ComposeTree.layers.also { it.clear() } else IdentityHashMap()
        val climb = if (shared) ComposeTree.climb else ArrayList()
    }

    fun walk(
        capture: Capture, view: View, parent: Int, depth: Int, alpha: Float, density: Float,
        output: MutableMap<Int, Element>
    ) {
        val root = (view as ViewRootForTest).semanticsOwner.unmergedRootSemanticsNode
        val coords = root.layoutInfo.coordinates
        if (!coords.isAttached) return
        val matrix = onScreen(coords) ?: return
        // (the root semantic node is usually laid out by the root coordinator itself)
        val top = try { coords.findRootCoordinates() } catch (_: RuntimeException) { null }
        val screen = if (top === coords) matrix else top?.let { try { onScreen(it) } catch (_: RuntimeException) { null } }
        val pass = Pass(capture, ids.getOrPut(view) { mutableMapOf() }, known.getOrPut(view) { mutableMapOf() }, alpha, density,
            Clip.mapped(matrix, 0f, 0f, coords.size.width.toFloat(), coords.size.height.toFloat()), output, screen)
        if (pass.shared) walking = true
        try {
            val over = ComposePaint.above(coords, pass.layers, pass.window, pass.screen, pass.climb)
            root.children.forEachIndexed { order, node -> visit(pass, node, coords, matrix, over, parent, depth, order) }
        } finally {
            if (pass.shared) {
                walking = false
                // (nothing of this walk is held on to after it)
                pass.alphas.clear()
                pass.layers.clear()
            }
        }
        // A node keeps its id while it goes unvisited (inside something invisible), so that it is the
        // same element when it is seen again; semantics ids are never reused. Only a very large map is pruned.
        // (what was known of a node not seen in this walk is dropped; the nodes known are the ones seen)
        pass.known.values.removeIf { it.seen != pass.stamp }
        if (pass.stamp % 512 == 0) forgetDetached()
        if (pass.ids.size > 4000) pass.ids.keys.retainAll(pass.known.keys)
    }

    /** Whether a node's editable text is a password: the node, or one of the few above it, is marked Password. */
    private fun secret(node: SemanticsNode, config: androidx.compose.ui.semantics.SemanticsConfiguration): Boolean {
        if (SemanticsProperties.Password in config) return true
        var above = node.parent
        var steps = 0
        while (above != null && steps++ < 4) {
            if (SemanticsProperties.Password in above.config) return true
            above = above.parent
        }
        return false
    }

    private fun placeOf(known: Known, width: Int, height: Int, id: Int): String {
        if (known.placeWidth != width || known.placeHeight != height || known.place == null) {
            known.place = "${width}x${height}#~$id"
            known.placeWidth = width
            known.placeHeight = height
        }
        return known.place!!
    }

    /** From a node's own space to the screen, by following three of its points all the way up. */
    private fun onScreen(coords: LayoutCoordinates): Place? {
        val origin = coords.localToScreen(Offset.Zero)
        val right = coords.localToScreen(Offset(1f, 0f)) - origin
        val down = coords.localToScreen(Offset(0f, 1f)) - origin
        if (!origin.isSpecified || !right.isSpecified || !down.isSpecified ||
            !origin.isFinite || !right.isFinite || !down.isFinite) return null
        return Place.of(right.x, down.x, origin.x, right.y, down.y, origin.y)
    }

    /**
     * From a node's own space to the screen, through the semantic node above it whose matrix is
     * already known. Two points tell a plain offset (nearly every node) from a scaled, turned or
     * flipped one, which then has its axes followed as well.
     */
    private fun within(above: LayoutCoordinates, aboveMatrix: Place, coords: LayoutCoordinates, w: Float, h: Float, plain: Boolean): Place? {
        val origin = above.localPositionOf(coords, Offset.Zero)
        if (!origin.isSpecified || !origin.isFinite) return null
        // no layer between the two: nothing can scale or turn it
        if (plain) return aboveMatrix.translated(origin.x, origin.y)
        val corner = above.localPositionOf(coords, Offset(w, h))
        if (!corner.isSpecified || !corner.isFinite) return null
        if (abs(corner.x - origin.x - w) < 0.01f && abs(corner.y - origin.y - h) < 0.01f) {
            return aboveMatrix.translated(origin.x, origin.y)
        }
        val right = above.localPositionOf(coords, Offset(1f, 0f)) - origin
        val down = above.localPositionOf(coords, Offset(0f, 1f)) - origin
        if (!right.isSpecified || !down.isSpecified || !right.isFinite || !down.isFinite) return null
        return aboveMatrix.concat(Matrix().apply {
            setValues(floatArrayOf(right.x, down.x, origin.x, right.y, down.y, origin.y, 0f, 0f, 1f))
        })
    }

    private fun visit(
        pass: Pass, node: SemanticsNode, above: LayoutCoordinates, aboveMatrix: Place, aboveLayers: ComposePaint.Above?,
        parent: Int, depth: Int, order: Int
    ) {
        val info = node.layoutInfo
        if (!info.isAttached || !info.isPlaced) return
        val coords = info.coordinates
        if (!coords.isAttached) return
        val timed = timing
        val t0 = if (timed) System.nanoTime() else 0L
        val width = coords.size.width.toFloat()
        val height = coords.size.height.toFloat()
        val over = ComposePaint.above(coords, pass.layers, pass.window, pass.screen, pass.climb)
        val plain = over != null && aboveLayers != null && over.layers == aboveLayers.layers
        val matrix = (try { within(above, aboveMatrix, coords, width, height, plain) } catch (_: RuntimeException) { null })
            ?: onScreen(coords) ?: return
        val quad = Clip.mapped(matrix, 0f, 0f, width, height)
        val box = quad.box(pass.density)
        val t1 = if (timed) System.nanoTime() else 0L
        // What clipping ancestors and the window leave of it. Without access to the layer chain,
        // Compose itself is asked, which walks to the root for every node.
        val fraction = if (over != null) quad.fractionIn(over.open) else {
            val uncut = quad.boundingArea()
            val bounds = node.boundsInWindow
            if (uncut <= 0) 0.0 else rounded((bounds.width * bounds.height / uncut).coerceIn(0f, 1f), 1000)
        }
        val t2 = if (timed) System.nanoTime() else 0L
        val known = pass.known.getOrPut(node.id) { Known() }
        val config = node.config
        if (known.config !== config) {
            known.config = config
            known.tag = config.getOrNull(SemanticsProperties.TestTag)
            val editable = config.getOrNull(SemanticsProperties.EditableText)?.text
            // (a password field's text is never written: a bullet per character, see `masked`. The field is marked
            // Password itself; an editable text inside a node so marked is taken as its text too)
            known.text = if (!editable.isNullOrEmpty() && secret(node, config)) masked(editable)
                else (editable ?: config.getOrNull(SemanticsProperties.Text)?.joinToString(" ") { it.text })?.let(::shortText)
            val progress = config.getOrNull(SemanticsProperties.ProgressBarRangeInfo)
            known.stroke = progress?.let {
                val range = it.range.endInclusive - it.range.start
                if (range > 0) rounded((it.current - it.range.start) / range, 1000) else null
            }
            // what a control says about itself: selected (a tab), checked or not (a switch), disabled
            val flags = ArrayList<String>(3)
            if (config.getOrNull(SemanticsProperties.Selected) == true) flags += "selected"
            when (config.getOrNull(SemanticsProperties.ToggleableState)) {
                androidx.compose.ui.state.ToggleableState.On -> flags += "checked"
                androidx.compose.ui.state.ToggleableState.Off -> flags += "unchecked"
                androidx.compose.ui.state.ToggleableState.Indeterminate -> flags += "mixed"
                null -> Unit
            }
            if (config.contains(SemanticsProperties.Disabled)) flags += "disabled"
            // a text field that has the focus shows a caret and takes the keyboard's input
            if (config.contains(SemanticsProperties.EditableText) && config.getOrNull(SemanticsProperties.Focused) == true) flags += "focused"
            known.state = if (flags.isEmpty()) null else flags.joinToString(" ")
            // how the text is set: what its layout was made with (size, weight, colour)
            known.font = null
            known.ink = null
            if (known.text != null) try {
                val results = ArrayList<androidx.compose.ui.text.TextLayoutResult>()
                config.getOrNull(androidx.compose.ui.semantics.SemanticsActions.GetTextLayoutResult)?.action?.invoke(results)
                val style = results.firstOrNull()?.layoutInput?.style
                if (style != null) {
                    val size = if (style.fontSize.isSp) style.fontSize.value * (node.layoutInfo.density.fontScale) else 14f
                    known.font = fontName(size, style.fontWeight?.weight ?: 400, style.fontStyle == androidx.compose.ui.text.font.FontStyle.Italic)
                    if (style.color != androidx.compose.ui.graphics.Color.Unspecified) known.ink = colorString(style.color.toArgb())
                }
            } catch (_: Throwable) {}
        }
        known.seen = pass.stamp
        if (known.id == 0) known.id = pass.ids.getOrPut(node.id) { pass.capture.allocateId() }
        val id = known.id
        val t3 = if (timed) System.nanoTime() else 0L
        val opacity = pass.alpha * (over?.alpha ?: ComposePaint.alpha(coords, pass.alphas))
        val t4 = if (timed) System.nanoTime() else 0L
        val modifier = ComposePaint.modifierOf(info)
        if (modifier == null || modifier !== known.modifier || known.paint == null) {
            known.modifier = modifier
            known.paint = ComposePaint.read(info, coords)
            known.background = known.paint!!.background?.let(::colorString)
        }
        val paint = known.paint!!
        val t5 = if (timed) System.nanoTime() else 0L
        val bitmap = paint.image
        // A picture whose bitmap is out of reach is known by its place: its box in pixels, and an id that
        // starts with "~". One that an image library has not loaded yet is no picture so far.
        val pending = paint.picture != null && paint.picture !is String && ComposePaint.loaded(paint.picture) == false
        val image = bitmap?.let { "${it.width}x${it.height}#${pass.capture.imageId(it)}" }
            ?: if (paint.picture != null && !pending && width >= 1f && height >= 1f) placeOf(known, width.toInt(), height.toInt(), id) else null
        val background = known.background
        val opaque = if (opacity == 1f && paint.background?.ushr(24) == 255) 1 else null
        // A node whose fill is painted on a larger box than its content (a background applied before a
        // padding) is that larger box on the screen: its content box would leave the padding unfilled.
        var shown = box
        var share = fraction
        val outer = paint.fillOn
        if (outer != null && outer.isAttached) {
            val outerWidth = outer.size.width.toFloat()
            val outerHeight = outer.size.height.toFloat()
            val outerMatrix = (try { within(above, aboveMatrix, outer, outerWidth, outerHeight, plain) } catch (_: RuntimeException) { null })
                ?: onScreen(outer)
            if (outerMatrix != null) {
                val outerQuad = Clip.mapped(outerMatrix, 0f, 0f, outerWidth, outerHeight)
                shown = outerQuad.box(pass.density)
                if (over != null) share = outerQuad.fractionIn(over.open)
            }
        }
        pass.output[id] = Element(id, known.tag ?: if (known.text == null) "SemanticsNode" else "Text", parent, depth, arrayOf(
            shown.x, shown.y, shown.w, shown.h, rounded(opacity, 1000), shown.s, shown.r, order, share,
            null, null, background, opaque, known.text, image, known.stroke, null, known.state, known.font, known.ink,
            paint.corner?.let { rounded(it / pass.density) }, null
        ))
        val t6 = if (timed) System.nanoTime() else 0L
        // Nothing inside an invisible node can be seen, nor (in practice) inside one lying more
        // than its own size outside the window, such as the far pages of a pager. What is in
        // there is recorded when it comes into view.
        if (timed) { spent[0] += t1 - t0; spent[1] += t2 - t1; spent[2] += t3 - t2; spent[3] += t4 - t3; spent[4] += t5 - t4; spent[6] += t6 - t5 }
        if (opacity < 0.002f || (width > 0 && height > 0 && quad.farFrom(pass.window))) return
        val children = node.children
        if (timed) spent[5] += System.nanoTime() - t6
        children.forEachIndexed { index, child -> visit(pass, child, coords, matrix, over, id, depth + 1, index) }
    }
}
