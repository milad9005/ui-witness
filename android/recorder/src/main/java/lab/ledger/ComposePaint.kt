package lab.ledger

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.layer.GraphicsLayer
import androidx.compose.ui.graphics.painter.BitmapPainter
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.LayoutInfo
import java.lang.reflect.Field
import java.util.IdentityHashMap

/**
 * Best-effort adapter for the debug fixture's Compose UI/Foundation 1.12.1. Semantics
 * has no alpha, fill or bitmap fields. Missing private members disable the corresponding
 * probe. The public coordinates and semantics walker can still describe that subtree.
 */
internal object ComposePaint {
    private fun field(owner: String, name: String): Field? =
        try { Class.forName(owner).getDeclaredField(name).apply { isAccessible = true } }
        catch (_: ReflectiveOperationException) { null }
        catch (_: LinkageError) { null }
        catch (_: SecurityException) { null }

    private const val COORDINATOR = "androidx.compose.ui.node.NodeCoordinator"
    private const val BACKGROUND = "androidx.compose.foundation.BackgroundElement"
    private const val PAINTER = "androidx.compose.ui.draw.PainterElement"

    private val lastAlpha = field(COORDINATOR, "lastLayerAlpha")
    private val explicitLayer = field(COORDINATOR, "explicitLayer")
    private val ownedLayer = field(COORDINATOR, "layer")
    private val wrappedBy = field(COORDINATOR, "wrappedBy")
    private val clipping = field(COORDINATOR, "isClipping")
    private val modifierGetter: java.lang.reflect.Method? =
        try { Class.forName("androidx.compose.ui.node.LayoutNode").getMethod("getModifier") }
        catch (_: ReflectiveOperationException) { null }
        catch (_: LinkageError) { null }

    // Direct calls (ComposeDirect) while this Compose has the members they were compiled against; reflection after the
    // first one that it lacks. Both read the same member, so what is recorded does not depend on which one is used.
    private var direct = true

    /** For each coordinator climbed in `above`: whether two chains can meet there. */
    private var meetings = BooleanArray(64)

    private fun parentOf(coordinator: Any): Any? {
        if (direct) try { return ComposeDirect.wrappedBy(coordinator) } catch (_: LinkageError) { direct = false }
        return wrappedBy?.get(coordinator)
    }

    /**
     * Whether what lies above this coordinator is kept for the coordinators below it. Two chains can only
     * meet at a layout node's innermost coordinator (the one its children are placed in), so only those
     * need keeping; without the direct calls every coordinator is kept, as before.
     */
    private fun meeting(coordinator: Any): Boolean {
        if (direct) try { return ComposeDirect.innermost(coordinator) } catch (_: LinkageError) { direct = false }
        return true
    }

    private fun layerOf(coordinator: Any): Any? {
        if (direct) try { return ComposeDirect.layer(coordinator) } catch (_: LinkageError) { direct = false }
        return ownedLayer?.get(coordinator)
    }

    /** The modifier chain a node carries: while it is the same object, what it paints has not changed. */
    fun modifierOf(info: LayoutInfo): Any? {
        val getter = modifierGetter ?: return null
        if (!getter.declaringClass.isInstance(info)) return null
        if (direct) try { return ComposeDirect.modifier(info) } catch (_: LinkageError) { direct = false }
        return try { getter.invoke(info) } catch (_: ReflectiveOperationException) { null }
    }

    /**
     * What the layers above a coordinator do to what is drawn under them: the opacity they
     * multiply in, what their clips and the window leave open, and how many of them there are (a
     * node with as many layers above it as its semantic parent sits at a plain offset inside it).
     */
    class Above(@JvmField val alpha: Float, @JvmField val open: Clip, @JvmField val layers: Int)

    /**
     * Followed once per frame along the chain of coordinators and shared by everything below a
     * coordinator. Null when this Compose version does not have the private fields. `screen` is where
     * the root coordinator lies on the screen (asked once per frame): a clip's corners are taken
     * relative to the root and placed with it, since asking each coordinator for its place on the
     * screen makes Compose work out the window's position again every time.
     */
    fun above(coordinates: LayoutCoordinates, cache: IdentityHashMap<Any, Above>, window: Clip, screen: Place?,
              pending: ArrayList<Any>): Above? {
        val up = wrappedBy ?: return null
        if (clipping == null || ownedLayer == null || !up.declaringClass.isInstance(coordinates)) return null
        pending.clear()
        return try {
            // climb to the first coordinator already known, then come back down filling in
            var cursor: Any? = coordinates
            var known: Above? = null
            while (cursor != null) {
                val meets = meeting(cursor)
                if (meets) {
                    known = cache[cursor]
                    if (known != null) break
                }
                // (whether it is a meeting point is kept for the way down)
                if (pending.size == meetings.size) meetings = meetings.copyOf(meetings.size * 2)
                meetings[pending.size] = meets
                pending.add(cursor)
                cursor = parentOf(cursor)
            }
            var state = known ?: Above(1f, window, 0)
            for (index in pending.indices.reversed()) {
                val coordinator = pending[index]
                val owned = layerOf(coordinator)
                // An explicit layer is drawn through a layer the coordinator owns (NodeCoordinator.placeSelf makes
                // one as it takes the explicit layer, and releaseLayer drops the explicit one first), so a
                // coordinator without a layer of its own has none to read.
                val explicit = if (owned == null) null else explicitLayer?.get(coordinator) as? GraphicsLayer
                if (owned != null || explicit != null) {
                    val local = drawnAlpha(explicit?.alpha ?: lastAlpha?.getFloat(coordinator) ?: 1f)
                    var open = state.open
                    if (clipping.getBoolean(coordinator)) {
                        val own = coordinator as LayoutCoordinates
                        if (own.isAttached) {
                            val far = androidx.compose.ui.geometry.Offset(own.size.width.toFloat(), own.size.height.toFloat())
                            val a = if (screen != null) screen.map(own.localToRoot(androidx.compose.ui.geometry.Offset.Zero))
                                    else own.localToScreen(androidx.compose.ui.geometry.Offset.Zero)
                            val b = if (screen != null) screen.map(own.localToRoot(far)) else own.localToScreen(far)
                            if (!a.x.isNaN() && !a.y.isNaN() && !b.x.isNaN() && !b.y.isNaN()) {
                                open = open.intersect(Clip.rectangle(minOf(a.x, b.x), minOf(a.y, b.y), maxOf(a.x, b.x), maxOf(a.y, b.y)))
                            }
                        }
                    }
                    state = Above(state.alpha * local, open, state.layers + 1)
                }
                if (index == 0 || meetings[index]) cache[coordinator] = state
            }
            state
        } catch (_: ReflectiveOperationException) { null }
        catch (_: RuntimeException) { null }
        finally { pending.clear() }
    }

    private val backgroundColor = field(BACKGROUND, "color")
    private val backgroundShape = field(BACKGROUND, "shape")
    private val backgroundBrush = field(BACKGROUND, "brush")
    private val painterField = field(PAINTER, "painter")
    private val painterImage = field(BitmapPainter::class.java.name, "image")

    fun alpha(coordinates: LayoutCoordinates, cache: IdentityHashMap<Any, Float>): Float {
        val parentField = wrappedBy ?: return 1f
        if (!parentField.declaringClass.isInstance(coordinates)) return 1f
        return try { layerAlpha(coordinates, cache) }
        catch (_: ReflectiveOperationException) { 1f }
    }

    private fun layerAlpha(coordinator: Any?, cache: IdentityHashMap<Any, Float>): Float {
        if (coordinator == null) return 1f
        cache[coordinator]?.let { return it }
        val explicit = explicitLayer?.get(coordinator) as? GraphicsLayer
        val local = drawnAlpha(explicit?.alpha ?: if (ownedLayer != null && layerOf(coordinator) != null)
            lastAlpha?.getFloat(coordinator) ?: 1f else 1f)
        val effective = local * layerAlpha(if (wrappedBy != null) parentOf(coordinator) else null, cache)
        cache[coordinator] = effective
        return effective
    }

    /**
     * `picture`: something that paints a picture sits on this node though no bitmap can be read
     * from it (an image loaded by Coil or Glide, a vector icon). It is the painter object when its
     * loading state can be asked later, else the string "unknown".
     */
    /** `fillOn`: where the background is painted when that is a larger box than the node's content
     *  (a fill applied before a padding covers the padding too). */
    data class Paint(val background: Int?, val image: ImageBitmap?, val picture: Any? = null, val fillOn: LayoutCoordinates? = null,
                     val corner: Float? = null)

    private val painterType: Class<*>? = try { Class.forName("androidx.compose.ui.graphics.painter.Painter") } catch (_: Throwable) { null }
    private val painterFields = HashMap<Class<*>, Field?>()
    private val stateGetters = HashMap<Class<*>, java.lang.reflect.Method?>()
    private val valueGetters = HashMap<Class<*>, java.lang.reflect.Method?>()
    private val tailGetters = HashMap<Class<*>, java.lang.reflect.Method?>()
    private val parentGetters = HashMap<Class<*>, java.lang.reflect.Method?>()

    // A class's reflective lookups are made once: `Class.getMethods` builds and sorts the whole list on
    // every call, which on a busy Compose screen was the largest single cost of a sample. (A lookup that
    // finds nothing is remembered too: `getOrPut` would repeat it, since it takes a null as missing.)
    private fun <T> once(cache: HashMap<Class<*>, T?>, cls: Class<*>, find: (Class<*>) -> T?): T? {
        if (cache.containsKey(cls)) return cache[cls]
        val found = try { find(cls) } catch (_: Throwable) { null }
        cache[cls] = found
        return found
    }

    /** A field of the object (or of what it extends) that holds a Painter. */
    private fun painterIn(holder: Any): Any? {
        val type = painterType ?: return null
        val field = once(painterFields, holder.javaClass) { start ->
            var cls: Class<*>? = start
            var found: Field? = null
            while (cls != null && found == null) {
                found = try { cls.declaredFields.firstOrNull { type.isAssignableFrom(it.type) }?.apply { isAccessible = true } }
                        catch (_: Throwable) { null }
                cls = cls.superclass
            }
            found
        }
        return try { field?.get(holder) } catch (_: Throwable) { null }
    }

    /** The modifier node behind a coordinator's element, when the painter lives on the node (Coil 3.1 and later, Glide). */
    private fun painterOnNode(coordinates: LayoutCoordinates, elementClass: String): Any? = try {
        val tail = once(tailGetters, coordinates.javaClass) { cls -> cls.methods.firstOrNull { it.name == "getTail" && it.parameterCount == 0 } }?.invoke(coordinates)
        var node: Any? = tail
        var found: Any? = null
        var hops = 0
        val wanted = elementClass.removeSuffix("Element")
        while (node != null && found == null && hops++ < 24) {
            if (node.javaClass.name.startsWith(wanted) || node.javaClass.name.contains("PainterNode") || node.javaClass.name.contains("GlideNode")) {
                found = painterIn(node)
            }
            val up = once(parentGetters, node.javaClass) { cls -> cls.methods.firstOrNull { it.parameterCount == 0 && (it.name == "getParent" || it.name.startsWith("getParent$")) } }
            node = up?.invoke(node)
        }
        found
    } catch (_: Throwable) { null }

    /** Has an image library's painter got its picture yet? null when that cannot be told. */
    fun loaded(painter: Any): Boolean? = try {
        val getter = once(stateGetters, painter.javaClass) { cls -> cls.methods.firstOrNull { it.parameterCount == 0 && it.name == "getState" } }
        var state: Any? = getter?.invoke(painter)
        // Coil 3 keeps the state in a StateFlow (read by a plain call while this app's coroutines library has
        // it), Coil 2 in a plain property
        val read = if (!flows) NOT_A_FLOW else try {
            val flow = state
            if (flow is kotlinx.coroutines.flow.StateFlow<*>) flow.value else NOT_A_FLOW
        } catch (_: LinkageError) { flows = false; NOT_A_FLOW }
        state = if (read !== NOT_A_FLOW) read else viaGetter(state)
        if (state == null) null else verdicts.getOrPut(state.javaClass) { verdict(state.javaClass.simpleName) }.value
    } catch (_: Throwable) { null }

    private var flows = true
    private val NOT_A_FLOW = Any()

    private fun viaGetter(state: Any?): Any? {
        val value = state?.let { once(valueGetters, it.javaClass) { cls -> cls.methods.firstOrNull { m -> m.parameterCount == 0 && m.name == "getValue" } } }
        return if (value != null) value.invoke(state) else state
    }

    /** What a state class says (its simple name is worked out once per class, not on every frame). */
    private class Verdict(@JvmField val value: Boolean?)
    private val verdicts = HashMap<Class<*>, Verdict>()
    private fun verdict(name: String) = Verdict(when {
        name.contains("Success") -> true
        name.contains("Loading") || name.contains("Empty") || name.contains("Error") -> false
        else -> null
    })

    fun read(info: LayoutInfo, coordinates: LayoutCoordinates): Paint {
        var background: Int? = null
        var fillOn: LayoutCoordinates? = null
        var image: ImageBitmap? = null
        var picture: Any? = null
        var corner: Float? = null
        for (modifier in info.getModifierInfo()) {
            val element = modifier.modifier
            try {
                when (element.javaClass.name) {
                    // The fill of the tracked coordinator, or one applied before a padding on the same
                    // node: that one is larger than the tracked box and so fills all of it.
                    BACKGROUND -> if ((modifier.coordinates === coordinates ||
                            (modifier.coordinates.size.width >= coordinates.size.width && modifier.coordinates.size.height >= coordinates.size.height)) &&
                        background == null &&
                        roundedOrPlain(backgroundShape?.get(element), modifier.coordinates).also { corner = it ?: corner } != null &&
                        backgroundBrush != null && backgroundBrush.get(element) == null) {
                        background = backgroundColor?.getLong(element)?.let { Color(it.toULong()).toArgb() }
                        // (the fill's own box: a film of the phone showed rows drawn 20 dp wider than the
                        // padded box they were recorded with)
                        if (background != null && modifier.coordinates !== coordinates) fillOn = modifier.coordinates
                    }
                    PAINTER -> {
                        val held = painterField?.get(element)
                        val painter = held as? BitmapPainter
                        if (painter != null) image = painterImage?.get(painter) as? ImageBitmap
                        else if (held != null && held.javaClass.simpleName != "ColorPainter") picture = held
                    }
                    else -> {
                        // an image library's own modifier: Coil ("ContentPainter..."), Glide, or anything holding a Painter
                        val name = element.javaClass.name
                        if (picture == null && (name.contains("Painter") || name.contains("Glide") || name.startsWith("coil"))) {
                            picture = painterIn(element) ?: painterOnNode(modifier.coordinates, name)
                                ?: if (name.contains("ContentPainter") || name.contains("Glide")) "unknown" else null
                        }
                    }
                }
            } catch (_: ReflectiveOperationException) {
                // Older or incompatible Compose builds keep their public semantics only.
            }
        }
        return Paint(background, image, picture, fillOn, corner?.takeIf { it > 0f })
    }

    /**
     * A background's shape: 0 for a plain rectangle, the corner radius in pixels for a rectangle with
     * equal rounded corners (a card, a chip, a pill), null for any other shape (its fill is not one box).
     */
    private fun roundedOrPlain(shape: Any?, coordinates: LayoutCoordinates): Float? {
        if (shape === RectangleShape) return 0f
        val outlined = shape as? androidx.compose.ui.graphics.Shape ?: return null
        return try {
            val size = androidx.compose.ui.geometry.Size(coordinates.size.width.toFloat(), coordinates.size.height.toFloat())
            val density = androidx.compose.ui.unit.Density(1f)
            when (val outline = outlined.createOutline(size, androidx.compose.ui.unit.LayoutDirection.Ltr, density)) {
                is androidx.compose.ui.graphics.Outline.Rectangle -> 0f
                is androidx.compose.ui.graphics.Outline.Rounded -> {
                    val box = outline.roundRect
                    val corners = listOf(box.topLeftCornerRadius.x, box.topRightCornerRadius.x, box.bottomLeftCornerRadius.x, box.bottomRightCornerRadius.x)
                    if (corners.maxOrNull()!! - corners.minOrNull()!! <= 0.5f) corners[0] else null
                }
                else -> null
            }
        } catch (_: Throwable) { null }
    }
}
