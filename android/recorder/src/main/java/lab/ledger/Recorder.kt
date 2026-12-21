package lab.ledger

import android.app.Activity
import android.app.Application
import android.content.res.Resources
import android.graphics.Matrix
import android.graphics.PixelFormat
import android.graphics.drawable.BitmapDrawable
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.view.Choreographer
import android.view.SurfaceView
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsAnimation
import android.view.inspector.WindowInspector
import android.webkit.WebView
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.WeakHashMap
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.roundToLong

internal fun now() = System.nanoTime() / 1e9
internal fun rounded(value: Float, precision: Int = 10): Double {
    val scaled = value * precision
    // A float so large that scaling it overflows (a place pushed 10^38 away by a division by a scale near 0) is a
    // whole number already: it is written as it is, not as the infinity the overflow would make of it.
    if (scaled.isInfinite() && !value.isInfinite()) return value.toDouble()
    return rint(scaled.toDouble()).toFloat().toDouble() / precision
}

/** The tag of everything the recorder logs (android/run.sh and attach/run.sh collect it). */
internal const val TAG = "lab.motion"

/** How many failures the recorder takes before it stops recording (the app always goes on). */
private const val FAILURE_LIMIT = 30

/**
 * The opacity a view or a Compose layer is drawn with: the renderer clamps it to 0..1 (an alpha of 1.5, or one
 * divided by a scale that reached 0, is drawn as 1). NaN is left as it is: what it is drawn as is not known,
 * and `settle` handles it.
 */
internal fun drawnAlpha(alpha: Float): Float = if (alpha > 1f) 1f else if (alpha < 0f) 0f else alpha

private const val TWO_52 = 4503599627370496.0
/**
 * Math.rint (what kotlin.math.round does) in plain arithmetic: in a debuggable app Math.rint is a call into
 * native code, made for every number of every element of every frame. Adding and taking away 2^52 leaves a
 * double of smaller size rounded to a whole number, halves to even, as rint does; zero, NaN, infinities and
 * numbers that are already whole keep their value, and a negative number its sign (rint(-0.3) is -0.0).
 */
internal fun rint(value: Double): Double = when {
    !(value < TWO_52 && value > -TWO_52) || value == 0.0 -> value
    value > 0.0 -> (value + TWO_52) - TWO_52
    else -> -((-value + TWO_52) - TWO_52)
}
/** A framework class is written with its package, so that a reader can tell it from a developer's identifier. */
internal fun className(view: View): String {
    val full = view.javaClass.name
    return if (full.startsWith("android.") || full.startsWith("androidx.") || full.startsWith("com.android.") ||
        full.startsWith("com.google.android.material.")) full else view.javaClass.simpleName
}

/**
 * What a key event's `key` says: `enter`, `text` for a key that types a character (never the character itself),
 * else the platform's own name of the key in lower case (`back`, `del`, `tab`, `space`, `dpad_down`, `escape`).
 */
internal fun keyName(code: Int, printing: Boolean): String = when {
    code == android.view.KeyEvent.KEYCODE_ENTER || code == android.view.KeyEvent.KEYCODE_NUMPAD_ENTER -> "enter"
    printing -> "text"
    else -> {
        val name: String? = android.view.KeyEvent.keyCodeToString(code)
        name?.removePrefix("KEYCODE_")?.lowercase() ?: "key $code"
    }
}

internal fun viewName(view: View): String =
    if (view.id == View.NO_ID) className(view)
    else try { view.resources.getResourceEntryName(view.id) }
    catch (_: Resources.NotFoundException) { className(view) }

object Recorder {
    private var capture: Capture? = null

    // A recorder must never take down the app it observes: every way in (the attach agent, the debug provider, the
    // fixture, an app's call) catches whatever goes wrong, says so in the log, and leaves the app alone.

    /** Main-thread entry point shared by the debug provider and external bootstrap experiments. */
    @JvmStatic fun start(app: Application) {
        try {
            Handler(Looper.getMainLooper()).post {
                try {
                    if (capture == null && app.applicationInfo.flags and
                        android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0) capture = Capture(app)
                } catch (error: Throwable) {
                    android.util.Log.e(TAG, "recorder could not start (the app goes on without it)", error)
                }
            }
        } catch (error: Throwable) {
            android.util.Log.e(TAG, "recorder could not start (the app goes on without it)", error)
        }
    }

    /** Fixture-only control for collecting multiple independent runs without relaunching Android. */
    fun trial(app: Application, activity: Activity, output: File, enabled: Boolean) {
        try { capture?.stop() } catch (error: Throwable) { android.util.Log.e(TAG, "recorder could not stop", error) }
        capture = try { if (enabled) Capture(app, output).also { it.bind(activity) } else null }
        catch (error: Throwable) {
            android.util.Log.e(TAG, "recorder could not start (the app goes on without it)", error)
            null
        }
    }

    @JvmStatic fun isRunning() = capture != null

    /** Optional debug call-site bridge. There is no global public animator start listener. */
    fun declaration(view: View, fields: Map<String, Any>) {
        try { capture?.declare(view, fields) } catch (error: Throwable) { capture?.fail("declaration", error) }
    }

    fun action(t: Double, what: String) {
        try { capture?.event("action", t, mapOf("what" to what)) } catch (error: Throwable) { capture?.fail("action", error) }
    }
}

internal val stateKeys = arrayOf("x", "y", "w", "h", "a", "s", "r", "o", "v",
    "ox", "oy", "bg", "op", "txt", "img", "se", "surf", "st", "font", "tc", "rad", "el")

/** How a text is set, as the iOS and web recorders write it: "17 semibold" (size in dp, weight name). */
internal fun fontName(size: Float, weight: Int, italic: Boolean): String {
    val name = when {
        weight <= 250 -> "thin"; weight <= 350 -> "light"; weight <= 450 -> "regular"; weight <= 550 -> "medium"
        weight <= 650 -> "semibold"; weight <= 750 -> "bold"; else -> "heavy"
    }
    val rounded = kotlin.math.round(size * 10) / 10
    val sizeText = if (rounded == kotlin.math.floor(rounded)) rounded.toInt().toString() else rounded.toString()
    return "$sizeText $name" + if (italic) " italic" else ""
}

internal class Element(
    val id: Int, val name: String, val parent: Int?, val depth: Int, val state: Array<Any?>
) {
    /** Whether a number of the state is one JSON cannot hold (NaN, an infinity): `settle` then mends it. */
    @JvmField val unsettled = state.any { !Json.finite(it) }

    // (a number JSON cannot hold is never written: org.json would throw on the recorder's thread. `settle` has
    // already put a finite value in its place; this is the last guard)
    fun full() = JSONObject().apply {
        put("id", id)
        put("name", name)
        parent?.let { put("parent", it) }
        put("depth", depth)
        state.forEachIndexed { index, value -> if (value != null && Json.finite(value)) put(stateKeys[index], value) }
    }

    fun delta(old: Element): JSONObject? {
        var result: JSONObject? = null
        state.forEachIndexed { index, value ->
            if (value != old.state[index] && Json.finite(value)) {
                if (result == null) result = JSONObject()
                result.put(stateKeys[index], value ?: JSONObject.NULL)
            }
        }
        return result
    }
}

private const val KEY_H = 3
private const val KEY_A = 4

/**
 * Mends an element whose state holds a number JSON cannot hold, before it is compared or written (a transform
 * that divided by a scale which reached 0, an opacity worked out as 0/0). Such a number says nothing a reader
 * could use, so:
 * - a key the element had a finite value for in the last sample keeps that value (a reader sees no change);
 * - an optional key without one is left absent (its default: scale 1, no rotation, all visible, ...);
 * - when its place or size (x, y, w, h) cannot be told, it is not shown in this sample (a = 0), at the place it
 *   had (or 0 for an element seen for the first time): an element that cannot be placed on the screen is not
 *   seen there. Its place and opacity come back with the first sample that can tell them.
 * Returns the names of the keys mended (for the log).
 */
internal fun settle(element: Element, earlier: Element?): List<String> {
    val state = element.state
    val mended = ArrayList<String>(2)
    var placeLost = false
    for (index in state.indices) {
        val value = state[index]
        if (Json.finite(value)) continue
        mended += stateKeys[index]
        if (index <= KEY_H) placeLost = true
        val last = earlier?.state?.get(index)
        state[index] = when {
            last != null && Json.finite(last) -> last
            index <= KEY_A -> 0.0
            else -> null
        }
    }
    if (placeLost) state[KEY_A] = 0.0
    return mended
}

internal fun colorString(color: Int): String? {
    val alpha = color ushr 24
    if (alpha == 0) return null
    val rgb = (color and 0xffffff).toString(16).padStart(6, '0')
    return if (alpha == 255) rgb else rgb + alpha.toString(16).padStart(2, '0')
}

/**
 * What the ledger says of a secret text (a password field's): a bullet for each character, as the screen shows it, at
 * most 16, so that a reader still sees that something was typed and roughly how much, never what. An empty text is
 * written as it is (the field's hint shows then, and a hint is no secret).
 */
internal const val SECRET_BULLET = "\u2022"
internal fun masked(text: CharSequence): String =
    SECRET_BULLET.repeat(minOf(Character.codePointCount(text, 0, text.length), 16))

/**
 * Whether a text view holds a password: its input type says so (a text, web, visible or number password), or it is
 * drawn through a PasswordTransformationMethod. (A field whose "show password" is on keeps its input type and stays
 * secret: the ledger may be read by someone who never saw the screen.)
 */
internal fun isPassword(inputType: Int, transformation: Any?): Boolean {
    val kind = inputType and android.text.InputType.TYPE_MASK_CLASS
    val variation = inputType and android.text.InputType.TYPE_MASK_VARIATION
    return transformation is android.text.method.PasswordTransformationMethod ||
        kind == android.text.InputType.TYPE_CLASS_TEXT && (variation == android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == android.text.InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
            variation == android.text.InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD) ||
        kind == android.text.InputType.TYPE_CLASS_NUMBER && variation == android.text.InputType.TYPE_NUMBER_VARIATION_PASSWORD
}

/** The text of a text view as the ledger writes it: its text, masked when the view holds a password (see `masked`). */
internal fun textOf(text: CharSequence, inputType: Int, transformation: Any?): String =
    if (isPassword(inputType, transformation)) masked(text) else shortText(text)

internal fun shortText(value: CharSequence): String {
    val text = value.toString()
    val length = text.codePointCount(0, text.length)
    return if (length <= 80) text else text.substring(0, text.offsetByCodePoints(0, 80)) + "..."
}

internal class Capture(private val app: Application, path: File = File(app.filesDir, "ledger.jsonl")) :
    Application.ActivityLifecycleCallbacks, Choreographer.FrameCallback {
    private val ui = Handler(Looper.getMainLooper())
    private val reader = if (Build.VERSION.SDK_INT >= 28) Handler.createAsync(Looper.getMainLooper()) else ui
    private var servedVsync = 0L          // the last refresh the app was served
    private var servedPeriod = 0.0
    private var latestVsync = 0L
    private var readPending = false
    private var overtaken = 0             // refreshes served while a read was still waiting (not read on their own)
    private val missed = ArrayList<LongArray>()  // stalls seen since the last read: (from, to)
    private val thread = HandlerThread("motion-ledger").apply { start() }
    private val io = Handler(thread.looper)
    private var running = true
    private val writer = path.also { it.delete() }.bufferedWriter()
    private val choreographer = Choreographer.getInstance()
    private val activities = mutableSetOf<Activity>()
    private val probes = WeakHashMap<View, View>()
    private val ids = WeakHashMap<View, Pair<Int, Int>>()
    private val names = WeakHashMap<View, Pair<Int, String>>()
    private val drawableIds = WeakHashMap<Any, Int>()
    private val drawFlags = mutableMapOf<Class<*>, Boolean>()
    private var nextId = 0
    private var previous = emptyMap<Int, Element>()
    private var firstVsync = 0L
    private var previousVsync = 0L
    private var fps = 60.0
    private var rate = 60.0
    private var lastFrame = -1L
    private var density = 1f
    private var screenWidth = 0f
    private var screenHeight = 0f
    @Volatile private var header = false
    private var focused: Boolean? = null
    private var keyboard = 0
    private val costs = mutableListOf<Double>()
    private var lastPerf = 0L
    private val pending = ArrayDeque<Pair<String, JSONObject>>()
    private val composeAvailable = available("androidx.compose.ui.platform.ViewRootForTest")
    private var composeBroken = false
    private var rested = 0
    private class Window {
        var drawn = true
        var unwatched = false
        var order = -1
        var x = 0
        var y = 0
        var elements: List<Element>? = null
    }
    private val windows = WeakHashMap<View, Window>()
    private val recyclerAvailable = available("androidx.recyclerview.widget.RecyclerView")
    private val screenLocation = IntArray(2)
    private val namedColors = mutableMapOf<Int, String?>()

    // The interval at which this app is being served frames. A 120 Hz panel can serve an app at
    // 60 Hz while the display itself stays at 120 (a frame-rate override), so the display's rate
    // is not enough: the frame timeline says what the app really gets.
    private var interval = 0L
    private val vsyncCallback: Choreographer.VsyncCallback? =
        if (Build.VERSION.SDK_INT >= 33) Choreographer.VsyncCallback { data ->
            try {
                val lines = data.frameTimelines
                interval = if (lines.size >= 2) lines[1].expectedPresentationTimeNanos - lines[0].expectedPresentationTimeNanos else 0L
            } catch (error: Throwable) { fail("frame", error) }
            doFrame(data.frameTimeNanos)
        } else null
    private val marker = object : android.content.BroadcastReceiver() {
        override fun onReceive(context: android.content.Context, intent: android.content.Intent) {
            try {
                keyframe()
                event("action", now(), mapOf("what" to (intent.getStringExtra("what") ?: "marker")))
            } catch (error: Throwable) { fail("marker", error) }
        }
    }

    // ---- What goes wrong in the recorder stays in the recorder. Every callback the app's threads make into it, and
    // every line its own thread writes, catches whatever is thrown and hands it here: the first time something goes
    // wrong in a place, it is logged (tag lab.motion) and the ledger says so in an event of kind "recorder_error";
    // recording goes on. After `FAILURE_LIMIT` failures in all the recorder stops recording, cleanly.
    private val failed = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
    private val failures = java.util.concurrent.atomic.AtomicInteger()
    private val mended = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

    internal fun fail(where: String, error: Throwable) {
        try {
            val count = failures.incrementAndGet()
            if (failed.add(where)) {
                android.util.Log.e(TAG, "recorder error in $where (the app goes on; so does the recording)", error)
                if (header) {
                    val said = "${error.javaClass.simpleName}: ${error.message ?: ""}".take(200)
                    val line = JSONObject().put("ev", JSONObject().put("kind", "recorder_error").put("t", now())
                        .put("where", where).put("error", said)).toString()
                    io.post { try { writer.appendLine(line); writer.flush() } catch (_: Throwable) {} }
                }
            }
            if (count == FAILURE_LIMIT) {
                android.util.Log.e(TAG, "$count recorder errors: recording stops (the app goes on)")
                ui.post { try { stop("$count recorder errors") } catch (_: Throwable) {} }
            }
        } catch (_: Throwable) {}
    }

    /** Runs a ledger write on the recorder's thread; what it throws is reported, never rethrown. */
    private fun write(where: String, block: () -> Unit) {
        io.post { try { block() } catch (error: Throwable) { fail(where, error) } }
    }

    // A keyframe: every element as the last sample left it, written in full ("new") with "key": 1, just
    // before an action's marker. A reader can then start at it instead of at the start of the ledger, so
    // a step costs the same at the end of a day of recording as at its beginning. Read in order with the
    // rest, it changes nothing: each element is set to what it already was. (On the main thread, like the
    // samples; `previous` is replaced by each sample, never changed in place.)
    private fun keyframe() {
        if (!header || lastFrame < 0) return
        val state = previous
        val f = lastFrame
        val t = previousVsync / 1e9
        write("keyframe") {
            val all = JSONArray()
            state.values.forEach { all.put(it.full()) }
            writer.appendLine(Json.line(JSONObject().put("f", f).put("t", t).put("key", 1).put("new", all)))
            writer.flush()
        }
        // (and the refresh rate in force, which a reader starting here would otherwise take from the header)
        if (kotlin.math.abs(rate - fps) > 0.5) event("rate", t, mapOf("fps" to rate.roundToInt()))
    }

    private fun nextFrame() {
        if (Build.VERSION.SDK_INT >= 33) choreographer.postVsyncCallback(vsyncCallback!!)
        else choreographer.postFrameCallback(this)
    }

    // ---- Time away from the screen (#8). Frames stop while the app is in the background or the display is off (the
    // freezer may stop the whole process), and the first refresh after it comes back would otherwise read as one long
    // stall: "the app froze". `awayAt` is the last moment the app was known to be away, or to come back (System.nanoTime,
    // the refreshes' clock); a gap between refreshes that holds such a moment is time away, not a stall. The app is
    // away when none of its activities is started (counted from the recorder's start: an activity started before it
    // is not in `started`, and its stop alone does not count as going away unless nothing else is started) or when
    // the display is not on. The focus events (`inactive`, `active`) are written as before.
    @Volatile private var awayAt = 0L
    private var away = false
    private val started = mutableSetOf<Activity>()
    private val displays = app.getSystemService(android.hardware.display.DisplayManager::class.java)
    private val displayWatch = object : android.hardware.display.DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) = Unit
        override fun onDisplayRemoved(displayId: Int) = Unit
        override fun onDisplayChanged(displayId: Int) {
            try {
                // (turning off and turning back on both mark the gap; a change of rate or size on an on display does not)
                val state = displays?.getDisplay(displayId)?.state ?: return
                if (state != android.view.Display.STATE_ON || lastDisplayState != android.view.Display.STATE_ON) awayAt = System.nanoTime()
                lastDisplayState = state
            } catch (error: Throwable) { fail("display", error) }
        }
    }
    private var lastDisplayState = try {
        displays?.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.state ?: android.view.Display.STATE_ON
    } catch (_: Throwable) { android.view.Display.STATE_ON }

    init {
        app.registerActivityLifecycleCallbacks(this)
        try { displays?.registerDisplayListener(displayWatch, ui) } catch (_: Throwable) {}
        nextFrame()
        // Whoever performs an action can mark it: adb shell am broadcast -a lab.motion.ACTION -p <package>
        try {
            val filter = android.content.IntentFilter("lab.motion.ACTION")
            if (Build.VERSION.SDK_INT >= 33) app.registerReceiver(marker, filter, android.content.Context.RECEIVER_EXPORTED)
            else app.registerReceiver(marker, filter)
        } catch (_: Throwable) {}
    }

    fun bind(activity: Activity) {
        activities += activity
        addProbe(activity)
        watchTouches(activity.window)
    }

    // ---- Touches and keys as each window receives them: the exact time and place of the action. Every window of the
    // app that has a Window.Callback is watched, not only an activity's: a Dialog, a BottomSheetDialog, a Compose
    // Dialog (reached through the window its decor view belongs to). A window is watched once; the app's own callback
    // is always called, with the event untouched, and its answer returned; `stop` puts the app's own back wherever the
    // recorder's is still the one installed.
    // Not reached (logged once per kind of window):
    // - a window without a Window: a PopupWindow (its touch interceptor is public, but the PopupWindow cannot be found
    //   from its root: the outer-instance field of PopupDecorView is hidden from reflection on Android 10 and 17), a
    //   Compose Popup, a view an app adds to the WindowManager itself;
    // - a back key that an app on Android 13+ takes through OnBackInvokedCallback (targetSdk 36 does by default):
    //   it never reaches a window; nor does an action of the on-screen keyboard (done, search).
    private val watched = WeakHashMap<android.view.Window, Boolean>()

    private inner class Watcher(val inner: android.view.Window.Callback) : android.view.Window.Callback by inner {
        val owner: Capture get() = this@Capture
        override fun dispatchTouchEvent(event: android.view.MotionEvent): Boolean {
            if (running) try { touch(event) } catch (error: Throwable) { fail("touch", error) }
            return inner.dispatchTouchEvent(event)
        }
        override fun dispatchKeyEvent(event: android.view.KeyEvent): Boolean {
            if (running) try { key(event) } catch (error: Throwable) { fail("key", error) }
            return inner.dispatchKeyEvent(event)
        }
    }

    private fun watchTouches(window: android.view.Window?) {
        if (window == null || watched.containsKey(window)) return
        val inner = window.callback ?: return
        watched[window] = true
        // (a watcher an earlier recorder could not take back, because something wrapped it, records nothing now)
        window.callback = Watcher(inner)
    }

    /** The window a decor view belongs to: a private framework field (on the list of those an app may read), looked up once. */
    private object Hidden {
        val decorWindow: java.lang.reflect.Field? = try {
            Class.forName("com.android.internal.policy.DecorView").getDeclaredField("mWindow").apply { isAccessible = true }
        } catch (_: Throwable) { null }
    }
    private val unreachable = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

    /** Watches the input of a window root that is not an activity's (called once per root, when the walker first finds it). */
    private fun watchRoot(root: View) {
        val kind = root.javaClass.name
        val window = if (kind == "com.android.internal.policy.DecorView") Hidden.decorWindow?.get(root) as? android.view.Window else null
        if (window != null) watchTouches(window) else unreachableInput(kind)
    }

    private fun unreachableInput(kind: String) {
        if (unreachable.add(kind)) android.util.Log.w(TAG, "touches in a window of $kind are not recorded (no way in)")
    }

    /** Puts the app's own input callbacks back wherever the recorder's are still the ones installed. */
    private fun unwatch() {
        for (window in watched.keys.toList()) try {
            val callback = window.callback
            if (callback is Watcher && callback.owner === this) window.callback = callback.inner
        } catch (_: Throwable) {}
        watched.clear()
    }

    /**
     * A key as the window receives it (back, enter, a key a driver sends): a press (`down`, not its repeats) and its
     * release (`up`, or `cancel`). A key that types a character is written as `text`, never as the character: what
     * someone types (a password) stays out of the ledger.
     */
    private fun key(event: android.view.KeyEvent) {
        val phase = when {
            event.action == android.view.KeyEvent.ACTION_DOWN && event.repeatCount == 0 -> "down"
            event.action == android.view.KeyEvent.ACTION_UP -> if (event.isCanceled) "cancel" else "up"
            else -> return
        }
        event("key", event.eventTime / 1e3, mapOf("phase" to phase, "key" to keyName(event.keyCode, event.isPrintingKey)))
    }

    /** The activity a window root belongs to, through the context of its content view. */
    private fun activityOf(root: View): Activity? {
        var context = root.findViewById<View>(android.R.id.content)?.context
        while (context is android.content.ContextWrapper) {
            if (context is Activity) return context
            context = context.baseContext
        }
        return null
    }

    private fun touch(event: android.view.MotionEvent) {
        val phase = when (event.actionMasked) {
            android.view.MotionEvent.ACTION_DOWN, android.view.MotionEvent.ACTION_POINTER_DOWN -> "down"
            android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_POINTER_UP -> "up"
            android.view.MotionEvent.ACTION_CANCEL -> "cancel"
            else -> return
        }
        val index = event.actionIndex
        // eventTime is uptimeMillis, the same monotonic clock as the frame timestamps
        event("touch", event.eventTime / 1e3, mapOf("phase" to phase,
            "at" to JSONArray(listOf(rounded(event.getRawX(index) / density), rounded(event.getRawY(index) / density)))))
    }

    /**
     * Stops recording and gives the app back every callback the recorder put in. `why`: it stops on its own (too
     * many failures); the ledger then ends with an event saying so, `{"ev": {"kind": "recorder_error", "where":
     * "stopped", "stopped": 1, ...}}`, so that a reader can tell a recording that ended from an app that went quiet.
     */
    fun stop(why: String? = null) {
        if (stopped) return
        running = false
        stopped = true
        if (why != null && header) {
            val line = JSONObject().put("ev", JSONObject().put("kind", "recorder_error").put("t", now()).put("where", "stopped")
                .put("error", "$why: the recording stops here (the app goes on)").put("stopped", 1)).toString()
            io.post { try { writer.appendLine(line); writer.flush() } catch (_: Throwable) {} }
        }
        try { unwatch() } catch (_: Throwable) {}
        try { displays?.unregisterDisplayListener(displayWatch) } catch (_: Throwable) {}
        started.clear()
        try {
            choreographer.removeFrameCallback(this)
            if (Build.VERSION.SDK_INT >= 33) choreographer.removeVsyncCallback(vsyncCallback)
        } catch (_: Throwable) {}
        try { app.unregisterReceiver(marker) } catch (_: Throwable) {}
        try { app.unregisterActivityLifecycleCallbacks(this) } catch (_: Throwable) {}
        probes.forEach { (decor, probe) -> try { (decor as ViewGroup).removeView(probe) } catch (_: Throwable) {} }
        probes.clear()
        stamps.forEach { (decor, stamp) -> try { (decor as ViewGroup).removeView(stamp) } catch (_: Throwable) {} }
        stamps.clear()
        activities.clear()
        io.post {
            try { writer.close() } catch (_: Throwable) {}
            thread.quitSafely()
        }
    }
    private var stopped = false

    private fun available(name: String): Boolean =
        try { Class.forName(name, false, app.classLoader); true }
        catch (_: ClassNotFoundException) { false }

    internal fun allocateId() = ++nextId
    internal fun imageId(image: Any) = drawableIds.getOrPut(image) { allocateId() }

    private fun id(view: View): Int {
        // A recycled holder can immediately bind a new item without an intervening sampled detach.
        val old = ids[view]
        if (old?.first == view.id) return old.second
        return allocateId().also { ids[view] = view.id to it }
    }

    private fun name(view: View): String {
        val old = names[view]
        if (old?.first == view.id) return old.second
        return viewName(view).also { names[view] = view.id to it }
    }

    private fun emit(kind: String, value: JSONObject) {
        if (!header && kind != "hdr") {
            pending.addLast(kind to value)
            return
        }
        write(kind) {
            writer.appendLine(Json.line(JSONObject().put(kind, value)))
            writer.flush()
        }
    }

    // (an app's or a platform's fields can hold any number: one JSON cannot hold is left out)
    fun declare(view: View, fields: Map<String, Any>) =
        emit("decl", Json.fields(fields).put("layer", id(view)).put("name", name(view)).put("at", now()))

    fun event(kind: String, t: Double, fields: Map<String, Any> = emptyMap()) =
        emit("ev", Json.fields(fields).put("kind", kind).put("t", t))

    private fun roots(): List<View> =
        if (Build.VERSION.SDK_INT >= 29) WindowInspector.getGlobalWindowViews()
        else activities.mapNotNull { it.window.peekDecorView() }

    override fun doFrame(frameTimeNanos: Long) {
        if (!running) return
        try { frame(frameTimeNanos) } catch (error: Throwable) { fail("frame", error) }
    }

    private fun frame(frameTimeNanos: Long) {
        // Ask for the next refresh at once: every refresh the app is served must reach the recorder,
        // whatever becomes of this one's read. (Asking only after the read made the recorder miss a
        // frame whenever the main thread was busy, and report the frame it missed as part of a stall;
        // Android's own frame statistics showed it: see android/framestats.py.)
        nextFrame()
        // A stall is a gap between refreshes the app was served, read or not.
        val period = if (interval > 0) interval.toDouble() else 1e9 / rate
        if (servedVsync != 0L && frameTimeNanos - servedVsync > kotlin.math.max(period, servedPeriod) * 1.6) {
            missed += longArrayOf(servedVsync, frameTimeNanos)
        }
        servedVsync = frameTimeNanos
        servedPeriod = period
        latestVsync = frameTimeNanos
        if (stamping && header) {
            // the number the sample of this refresh will carry, drawn in this refresh's own traversal
            numbered = max(numbered + 1, ((frameTimeNanos - firstVsync) / (1e9 / fps)).roundToLong())
            stamps.values.forEach { (it as StampView).value = numbered; it.invalidate() }
        }
        if (readPending) {
            overtaken++  // the read already waiting will see this frame's state and carry its time
            return
        }
        readPending = true
        // The read runs after this frame's traversal. An asynchronous message is not held back by the
        // barrier a view root posts when it schedules its next traversal, so it cannot slip behind
        // the next frame.
        reader.post {
            readPending = false
            if (running) {
                // A recorder must never take the app down with it.
                try { sample(latestVsync) } catch (error: Throwable) { fail("sample", error) }
            }
        }
    }

    private fun sample(vsync: Long) {
        val started = System.nanoTime()
        val roots = roots().filter { it.isAttachedToWindow && it.width > 0 && it.height > 0 }
        if (!header) {
            val root = roots.firstOrNull() ?: return
            val metrics = root.resources.displayMetrics
            density = metrics.density
            val display = root.display ?: return
            fps = if (interval > 0) 1e9 / interval else display.refreshRate.toDouble().takeIf { it > 0 } ?: 60.0
            rate = fps
            @Suppress("DEPRECATION")
            android.graphics.Point().also {
                display.getRealSize(it)
                screenWidth = it.x.toFloat()
                screenHeight = it.y.toFloat()
            }
            firstVsync = vsync
            lastPerf = vsync
            emit("hdr", JSONObject().put("v", 2).put("platform", "android")
                .put("screen", JSONArray(listOf(rounded(screenWidth / density), rounded(screenHeight / density))))
                .put("scale", density.toDouble()).put("fps", fps.roundToInt()).put("t0", vsync / 1e9)
                // the wall clock at t0, so that something timed outside the app (a screenshot) can be placed on this clock
                .put("wall", System.currentTimeMillis() / 1e3 - (System.nanoTime() - vsync) / 1e9))
            header = true
            while (pending.isNotEmpty()) {
                val (kind, data) = pending.removeFirst()
                emit(kind, data)
            }
        }
        val period = 1e9 / fps
        val t = vsync / 1e9
        // A variable-refresh display changes its rate while the app runs (120 Hz while touched or
        // animating, 60 Hz at rest): say when, and judge a missed refresh against the rate in force.
        val rateBefore = rate
        val current = if (interval > 0) 1e9 / interval
                      else roots.firstOrNull()?.display?.refreshRate?.toDouble()?.takeIf { it > 0 } ?: rate
        if (kotlin.math.abs(current - rate) > 0.5) {
            rate = current
            event("rate", t, mapOf("fps" to rate.roundToInt()))
        }
        for ((from, to) in missed.map { it[0] to it[1] }) {
            // (no stall for a gap in which the app was away from the screen: frames stop then, and that is no freeze)
            if (awayAt >= from) continue
            emit("stall", JSONObject().put("from", from / 1e9).put("to", to / 1e9).put("ms", (to - from) / 1e6))
        }
        missed.clear()
        previousVsync = vsync
        val hasFocus = roots.any { it.hasWindowFocus() }
        if (focused != null && hasFocus != focused) event(if (hasFocus) "active" else "inactive", t)
        focused = hasFocus
        if (Build.VERSION.SDK_INT >= 30) {
            val bottom = roots.firstNotNullOfOrNull { it.rootWindowInsets }
                ?.getInsets(WindowInsets.Type.ime())?.bottom ?: 0
            // Animation callbacks provide the announced target. Polling also covers inset-only changes.
            if (bottom != keyboard && probes.values.none { (it as InsetsProbe).animating }) {
                keyboard = bottom
                keyboardEvent(bottom, t, null)
            }
        }

        val elements = LinkedHashMap<Int, Element>(max(16, previous.size * 2))
        val screen = Clip.rectangle(0f, 0f, screenWidth, screenHeight)
        var walked = false
        roots.forEachIndexed { order, root ->
            root.getLocationOnScreen(screenLocation)
            // A window in which nothing was drawn since the last sample shows what it showed then:
            // its elements are kept as they are, and a screen at rest costs the app nothing.
            var state = windows[root]
            if (state == null) {
                state = Window()
                windows[root] = state
                val activity = activityOf(root)?.takeIf { it.window.peekDecorView() === root }
                if (activity != null) { activities += activity; watchTouches(activity.window) }
                else try { watchRoot(root) } catch (error: Throwable) { fail("input", error) }
                val mark = state
                val observer = root.viewTreeObserver
                if (observer.isAlive) observer.addOnDrawListener { mark.drawn = true } else mark.unwatched = true
            }
            val kept = state.elements
            if (kept != null && !state.drawn && !state.unwatched && state.order == order &&
                state.x == screenLocation[0] && state.y == screenLocation[1]) {
                kept.forEach { elements[it.id] = it }
            } else {
                state.drawn = false
                state.order = order
                state.x = screenLocation[0]
                state.y = screenLocation[1]
                val rootMatrix = Matrix().apply {
                    setTranslate(screenLocation[0].toFloat(), screenLocation[1].toFloat())
                }
                // (written straight into this frame's elements: a window's ids are its own, so what it adds
                // follows what was there before it)
                val before = elements.size
                walk(root, null, 0, order, rootMatrix, screen, 1f, elements)
                // (an element with a number JSON cannot hold is mended here, before it is compared or kept)
                state.elements = if (elements.size == before) emptyList()
                    else ArrayList<Element>(elements.size - before).also { list ->
                        var index = 0
                        for (element in elements.values) if (index++ >= before) {
                            if (element.unsettled) mend(element)
                            list.add(element)
                        }
                    }
                walked = true
            }
        }
        val walkEnded = System.nanoTime()
        val before = previous
        previous = elements
        // Counts refreshes on the header's clock, and never repeats when the display runs faster than that.
        val f = if (stamping && numbered > lastFrame) numbered else max(lastFrame + 1, ((vsync - firstVsync) / period).roundToLong())
        lastFrame = f
        write("frame line") {
            val added = JSONArray()
            val changes = JSONObject()
            val gone = JSONArray()
            elements.forEach { (id, element) ->
                val old = before[id]
                if (old == null) added.put(element.full())
                else element.delta(old)?.let { changes.put(id.toString(), it) }
            }
            before.keys.forEach { if (it !in elements) gone.put(it) }
            if (added.length() + changes.length() + gone.length() != 0) {
                val tick = JSONObject().put("f", f).put("t", t)
                if (added.length() > 0) tick.put("new", added)
                if (changes.length() > 0) tick.put("ch", changes)
                if (gone.length() > 0) tick.put("gone", gone)
                writer.appendLine(Json.line(tick))
                writer.flush()
            }
        }
        if (walked) costs += (walkEnded - started) / 1e6 else rested++
        if (vsync - lastPerf >= 1_000_000_000L) {
            // "frames": how many refreshes were walked; "rested": how many needed no walk because nothing was drawn
            val record = JSONObject().put("t", t).put("elements", elements.size).put("frames", costs.size).put("rested", rested)
            if (overtaken > 0) record.put("overtaken", overtaken)
            overtaken = 0
            if (costs.isNotEmpty()) {
                costs.sort()
                record.put("walk_ms_p50", costs[costs.size / 2]).put("walk_ms_max", costs.last())
                if (composeAvailable && ComposeTree.timing) record.put("compose_ms", JSONArray(ComposeTree.spent.map { rounded((it / 1e6 / costs.size).toFloat(), 100) }))
            }
            if (composeAvailable && ComposeTree.timing) ComposeTree.spent.fill(0)
            emit("perf", record)
            costs.clear()
            rested = 0
            lastPerf = vsync
        }
    }

    /** See `settle`. The first time a key of an element is mended, the log says so. */
    private fun mend(element: Element) {
        val keys = settle(element, previous[element.id])
        for (key in keys) if (mended.add("${element.name}.$key")) {
            android.util.Log.w(TAG, "${element.name} (#${element.id}): its $key was not a finite number (NaN or an infinity); " +
                "recorded as its last finite value, or as not shown when its place is unknown")
        }
    }

    private fun keyboardEvent(bottom: Int, t: Double, duration: Double?) {
        val frame = if (bottom == 0) listOf(0, 0, 0, 0)
                    else listOf(0, rounded((screenHeight - bottom) / density),
                                rounded(screenWidth / density), rounded(bottom / density))
        val fields = mutableMapOf<String, Any>("to" to JSONArray(frame), "show" to (bottom > 0))
        if (duration != null) fields["dur"] = duration
        event("keyboard", t, fields)
    }

    private inner class InsetsProbe(root: View) : View(root.context) {
        var animating = false
        init {
            importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
            if (Build.VERSION.SDK_INT >= 30) {
                setWindowInsetsAnimationCallback(object : WindowInsetsAnimation.Callback(DISPATCH_MODE_CONTINUE_ON_SUBTREE) {
                    override fun onPrepare(animation: WindowInsetsAnimation) {
                        if (animation.typeMask and WindowInsets.Type.ime() != 0) {
                            animating = true
                            imeAtDispatch = null
                        }
                    }
                    override fun onStart(animation: WindowInsetsAnimation, bounds: WindowInsetsAnimation.Bounds):
                        WindowInsetsAnimation.Bounds {
                        try {
                            if (animation.typeMask and WindowInsets.Type.ime() != 0) {
                                val target = imeAtDispatch ?: rootWindowInsets?.getInsets(WindowInsets.Type.ime())?.bottom
                                if (target != null) {
                                    keyboard = target
                                    keyboardEvent(target, now(), animation.durationMillis.takeIf { it >= 0 }?.div(1000.0))
                                }
                            }
                        } catch (error: Throwable) { fail("keyboard", error) }
                        return bounds
                    }
                    override fun onProgress(insets: WindowInsets, runningAnimations: List<WindowInsetsAnimation>) = insets
                    override fun onEnd(animation: WindowInsetsAnimation) {
                        if (animation.typeMask and WindowInsets.Type.ime() != 0) animating = false
                    }
                })
                setOnApplyWindowInsetsListener { _, insets ->
                    try { if (animating) announcedIme(insets) } catch (error: Throwable) { fail("keyboard", error) }
                    insets
                }
            }
        }

        @android.annotation.TargetApi(30)
        private fun announcedIme(insets: WindowInsets) {
            imeAtDispatch = insets.getInsets(WindowInsets.Type.ime()).bottom
        }

        var imeAtDispatch: Int? = null
    }

    // ---- A frame stamp, for checking the ledger against a screen recording (switched on by the file
    // files/ledger.stamp). A strip of 16 black or white cells at the top edge of every activity window
    // spells the number of the refresh being sampled, so that every picture of a recording names the
    // sample of the ledger it belongs to. From the left: white, black (the two references), the frame
    // number modulo 4096 in 12 cells (highest bit first), their parity, white; cells of 4 dp, from
    // x = 100 dp. The strip is not part of the app and is left out of the ledger. (The same layout
    // as the iOS recorder's: see ledger/ledger.m and pixelcheck.py.)
    private val stamping = java.io.File(app.filesDir, "ledger.stamp").exists()
    // Where the time of a Compose walk goes, in the perf records' compose_ms (switched on by the file
    // files/ledger.timing): timing every node costs the app a clock read per part of every node.
    init { if (composeAvailable) ComposeTree.timing = java.io.File(app.filesDir, "ledger.timing").exists() }
    private val stamps = WeakHashMap<View, View>()
    private var numbered = 0L
    private inner class StampView(root: View) : View(root.context) {
        var value = 0L
        private val paint = android.graphics.Paint()
        override fun onDraw(canvas: android.graphics.Canvas) {
            val cell = 4 * resources.displayMetrics.density
            var parity = false
            for (index in 0 until 16) {
                var white = index == 0 || index == 15
                if (index in 2..13) {
                    white = ((value shr (13 - index)) and 1L) == 1L
                    parity = parity xor white
                }
                if (index == 14) white = parity
                paint.color = if (white) android.graphics.Color.WHITE else android.graphics.Color.BLACK
                canvas.drawRect(index * cell, 0f, (index + 1) * cell, cell, paint)
            }
        }
    }

    private fun addProbe(activity: Activity) {
        val decor = activity.window.decorView as? ViewGroup ?: return
        if (stamping && !stamps.containsKey(decor)) {
            val scale = decor.resources.displayMetrics.density
            val stamp = StampView(decor)
            stamp.elevation = 1e4f
            decor.addView(stamp, android.widget.FrameLayout.LayoutParams((64 * scale).roundToInt(), (4 * scale).roundToInt()).apply {
                leftMargin = (100 * scale).roundToInt()
            })
            stamps[decor] = stamp
        }
        if (Build.VERSION.SDK_INT < 30) return
        if (!probes.containsKey(decor)) {
            val probe = InsetsProbe(decor)
            decor.addView(probe, ViewGroup.LayoutParams(0, 0))
            probes[decor] = probe
        }
    }

    override fun onActivityCreated(activity: Activity, state: Bundle?) { activities += activity }
    override fun onActivityStarted(activity: Activity) {
        try {
            // (back on the screen: the gap behind it was time away. Only after the recorder saw the app go away: after
            // an attach to an app in front, the first activity started is a new screen, and its slow start a real stall.)
            if (away) { awayAt = System.nanoTime(); away = false }
            started += activity
            activities += activity; addProbe(activity); watchTouches(activity.window)
        }
        catch (error: Throwable) { fail("activity", error) }
    }
    override fun onActivityResumed(activity: Activity) = Unit
    override fun onActivityPaused(activity: Activity) = Unit
    override fun onActivityStopped(activity: Activity) {
        try {
            started -= activity
            // (no activity of the app started any longer: it went to the background, or the screen went off)
            if (started.isEmpty()) { awayAt = System.nanoTime(); away = true }
        } catch (error: Throwable) { fail("activity", error) }
    }
    override fun onActivitySaveInstanceState(activity: Activity, state: Bundle) = Unit
    override fun onActivityDestroyed(activity: Activity) {
        activities -= activity
        started -= activity
        // (once its window is gone, which happens after this callback, in the same message)
        if (composeAvailable) ui.post { try { ComposeTree.forgetDetached() } catch (error: Throwable) { fail("activity", error) } }
        try {
            activity.window.peekDecorView()?.let { decor ->
                probes.remove(decor)?.let { (decor as ViewGroup).removeView(it) }
                stamps.remove(decor)?.let { (decor as ViewGroup).removeView(it) }
            }
        } catch (error: Throwable) { fail("activity", error) }
    }

    private fun walk(
        view: View, parent: Int?, depth: Int, order: Int, matrix: Matrix, inheritedClip: Clip,
        inheritedAlpha: Float, output: MutableMap<Int, Element>
    ) {
        if (view is InsetsProbe || view is StampView || view.visibility == View.GONE) return
        val id = id(view)
        val alpha = if (view.visibility == View.VISIBLE) drawnAlpha(view.alpha) * inheritedAlpha else 0f
        val rectangle = view.clipBounds
        val clip = if (rectangle == null) inheritedClip else inheritedClip.intersect(
            Clip.mapped(matrix, rectangle.left.toFloat(), rectangle.top.toFloat(),
                rectangle.right.toFloat(), rectangle.bottom.toFloat()))
        val quad = Clip.mapped(matrix, 0f, 0f, view.width.toFloat(), view.height.toFloat())
        val inner = if (Build.VERSION.SDK_INT >= 23) (view.background as? android.graphics.drawable.DrawableWrapper)?.drawable?.bounds else null
        // (the fill of a wrapped background is drawn on the inner drawable's bounds: that is the element's box on the screen)
        val box = if (inner != null && !inner.isEmpty && (inner.left > 0 || inner.top > 0 || inner.right < view.width || inner.bottom < view.height))
            Clip.mapped(matrix, inner.left.toFloat(), inner.top.toFloat(), inner.right.toFloat(), inner.bottom.toFloat()).box(density)
            else quad.box(density)
        val fraction = quad.fractionIn(clip)
        val drawable = (view as? ImageView)?.drawable
        val source = drawable?.let {
            val bitmap = (it as? BitmapDrawable)?.bitmap
            val width = bitmap?.width ?: it.intrinsicWidth
            val height = bitmap?.height ?: it.intrinsicHeight
            val sourceName = ImageResource.name(view)
            if (width > 0 && height > 0) {
                "${width}x${height}#${imageId(bitmap ?: it)}" +
                    (sourceName?.let { "@$it" } ?: "")
            } else null
        }
        val progress = (view as? ProgressBar)?.takeUnless { it.isIndeterminate || it.max <= 0 }
        // a background wrapped in an inset (an AlertDialog's panel): the drawable inside is what is painted, at its own bounds
        val wrapped = if (Build.VERSION.SDK_INT >= 23) (view.background as? android.graphics.drawable.DrawableWrapper)?.drawable else null
        val gradient = (wrapped ?: view.background) as? GradientDrawable
        // a plain shape drawable with one fill colour (a card or a chip): its colour and corner
        val shapeFill = if (Build.VERSION.SDK_INT >= 24 && gradient != null && gradient.colors == null)
            gradient.color?.defaultColor else null
        val solid = ((wrapped ?: view.background) as? ColorDrawable)?.color ?: shapeFill
        val corner = cornerOf(view, gradient)
        val background = solid?.let { if (namedColors.size >= 512) colorString(it)
                                      else namedColors.getOrPut(it) { colorString(it) } }
        @Suppress("DEPRECATION")
        val painted = if (Build.VERSION.SDK_INT >= 23) (view.background as? android.graphics.drawable.DrawableWrapper)?.drawable ?: view.background else view.background
        val opaque = if (alpha == 1f && !view.clipToOutline && (painted?.opacity == PixelFormat.OPAQUE ||
                (painted is GradientDrawable && solid != null && (solid ushr 24) == 255))) 1 else null
        val recycler = if (recyclerAvailable) view as? RecyclerView else null
        val scrolledX = recycler?.computeHorizontalScrollOffset() ?: view.scrollX
        val scrolledY = recycler?.computeVerticalScrollOffset() ?: view.scrollY
        val compose = composeAvailable && ComposeTree.isRoot(view)
        val surface = when {
            compose -> "canvas"
            view is WebView -> "web"
            view is SurfaceView || view is TextureView -> "drawn"
            view is TextView -> null
            view is ImageView && (drawable == null || source != null) -> null
            view is ProgressBar && progress == null -> "drawn"
            view is ProgressBar -> null
            view is ImageView || draws(view) -> "drawn"
            else -> null
        }
        output[id] = Element(id, name(view), parent, depth, arrayOf(
            box.x, box.y, box.w, box.h, rounded(alpha, 1000), box.s, box.r, order, fraction,
            scrolledX.takeIf { it != 0 }?.let { rounded(it / density) },
            scrolledY.takeIf { it != 0 }?.let { rounded(it / density) },
            background, opaque, (view as? TextView)?.let { shown(it) }, source,
            progress?.let { rounded(it.progress.toFloat() / it.max, 1000) }, surface, stateOf(view),
            (view as? TextView)?.let { text ->
                val face = text.typeface
                val weight = if (Build.VERSION.SDK_INT >= 28 && face != null) face.weight else if (face?.isBold == true) 700 else 400
                fontName(text.textSize / density, weight, face?.isItalic == true)
            },
            (view as? TextView)?.let { colorString(it.currentTextColor) },
            corner?.let { rounded(it / density) },
            view.z.takeIf { it > 0.5f }?.let { rounded(it / density) }
        ))
        // In an app the recorder was attached to, Compose is whatever version that app ships:
        // if the adapter does not fit it, the views are still recorded and the app is left alone.
        if (compose && !composeBroken) try {
            ComposeTree.walk(this, view, id, depth + 1, alpha, density, output)
        } catch (error: Throwable) {
            composeBroken = true
            android.util.Log.e(TAG, "Compose adapter switched off (Compose content is no longer recorded)")
            // (the ledger says so: from here on the Compose content of every window is missing from it)
            fail("compose", error)
        }
        if (view !is ViewGroup) return
        val childrenClip = when {
            view.clipToPadding && (view.paddingLeft or view.paddingTop or view.paddingRight or view.paddingBottom) != 0 ->
                clip.intersect(Clip.mapped(matrix, view.paddingLeft.toFloat(), view.paddingTop.toFloat(),
                    (view.width - view.paddingRight).toFloat(), (view.height - view.paddingBottom).toFloat()))
            view.clipChildren -> clip.intersect(quad)
            else -> clip
        }
        val children = (0 until view.childCount).map { view.getChildAt(if (Build.VERSION.SDK_INT >= 29) view.getChildDrawingOrder(it) else it) }
        val paintOrder = if (children.any { it.z != 0f }) children.sortedBy { it.z } else children
        paintOrder.forEachIndexed { index, child ->
            val transform = Matrix(matrix).apply {
                preTranslate((child.left - view.scrollX).toFloat(), (child.top - view.scrollY).toFloat())
                if (!child.matrix.isIdentity) preConcat(child.matrix)
            }
            walk(child, id, depth + 1, index, transform, childrenClip, alpha, output)
        }
    }

    private val outlineScratch = android.graphics.Outline()

    /** The corner radius the view is drawn with, in pixels: its shape drawable's, or its rounded outline's when it clips to it. */
    private fun cornerOf(view: View, gradient: GradientDrawable?): Float? {
        if (Build.VERSION.SDK_INT >= 24 && gradient != null && gradient.shape == GradientDrawable.RECTANGLE) {
            val radius = gradient.cornerRadius
            if (radius > 0f) return minOf(radius, view.width / 2f, view.height / 2f)
        }
        if (Build.VERSION.SDK_INT >= 24 && view.clipToOutline && view.outlineProvider != null) {
            outlineScratch.setEmpty()
            try { view.outlineProvider.getOutline(view, outlineScratch) } catch (_: RuntimeException) { return null }
            val radius = outlineScratch.radius
            if (radius > 0f) return minOf(radius, view.width / 2f, view.height / 2f)
        }
        return null
    }

    /** What a control says about itself: selected, checked or not, disabled. */
    private fun stateOf(view: View): String? {
        val checkable = view as? android.widget.Checkable
        // a text editor that has the focus shows a caret and takes the keyboard's input
        val editing = view.isFocused && view is TextView && view.onCheckIsTextEditor()
        if (checkable == null && !view.isSelected && view.isEnabled && !editing) return null
        val flags = ArrayList<String>(4)
        if (view.isSelected) flags += "selected"
        if (checkable != null) flags += if (checkable.isChecked) "checked" else "unchecked"
        if (!view.isEnabled) flags += "disabled"
        if (editing) flags += "focused"
        return flags.joinToString(" ")
    }

    /** What a text view shows: its text (masked in a password field), or its hint while the text is empty. */
    private fun shown(view: TextView): String? {
        val text = view.text
        if (text != null && text.isNotEmpty()) return textOf(text, view.inputType, view.transformationMethod)
        val hint = view.hint
        return if (hint != null && hint.isNotEmpty()) shortText(hint) else text?.let(::shortText)
    }

    private fun draws(view: View): Boolean =
        if (view.willNotDraw()) false
        else drawFlags.getOrPut(view.javaClass) {
            generateSequence(view.javaClass as Class<*>) { it.superclass }
                .takeWhile { it != View::class.java }
                .any { cls -> cls.declaredMethods.any { it.name == "onDraw" && it.parameterCount == 1 } }
        }
}

internal object ImageResource {
    fun name(view: ImageView): String? {
        if (Build.VERSION.SDK_INT < 29) return null
        // Public inspection metadata is populated only when view attribute debugging is enabled.
        val id = view.getAttributeSourceResourceMap()[android.R.attr.src] ?: return null
        // This may identify the layout which authored the attribute instead of its value.
        return try {
            if (view.resources.getResourceTypeName(id) in setOf("drawable", "mipmap")) {
                view.resources.getResourceEntryName(id)
            } else null
        } catch (_: Resources.NotFoundException) { null }
    }
}
