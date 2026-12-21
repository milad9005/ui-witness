package lab.ledger

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.random.Random

/**
 * The crash of 2026-12-12 (a debug build on a phone, a tap on an avatar): an element's state held an
 * infinity, and `Element.full` handed it to org.json on the recorder's thread, which threw and took the app down.
 * These tests run on the JVM (`./build.sh :recorder:testDebugUnitTest`).
 */
class NonFiniteTest {
    /** A state as the walker makes it, in the order of `stateKeys`. */
    private fun state(x: Double = 10.0, y: Double = 20.0, w: Double = 100.0, h: Double = 50.0, a: Double = 1.0,
                      s: Double? = 1.0, r: Double? = 0.0, v: Double = 1.0, rad: Double? = null): Array<Any?> =
        arrayOf(x, y, w, h, a, s, r, 0, v, null, null, null, null, null, null, null, null, null, null, null, rad, null)

    private fun key(name: String) = stateKeys.indexOf(name)

    /** (compiled against android.jar's org.json, which has no keySet) */
    private fun names(record: JSONObject?) = record!!.keys().asSequence().toSet()

    /** The recorder's `Element.full` before the fix, as it was (Recorder.kt:110-116 at 1c30d779). */
    private fun oldFull(element: Element) = JSONObject().apply {
        put("id", element.id)
        put("name", element.name)
        element.parent?.let { put("parent", it) }
        put("depth", element.depth)
        element.state.forEachIndexed { index, value -> if (value != null) put(stateKeys[index], value) }
    }

    private fun assertWritable(json: String) {
        assertFalse(json, json.contains("Infinity") || json.contains("NaN"))
        JSONObject(json)  // and it reads back
    }

    @Test fun theOldSerializerThrowsOnTheValueTheWalkerMade() {
        // a view whose alpha became 0.2 / scale with the scale at 0 (the lab's "story" scene), as the walker rounds it
        val alpha = rounded(0.2f / 0f * 1f, 1000)
        assertTrue(alpha.isInfinite())
        val element = Element(7, "glow", 3, 2, state(a = alpha))
        try {
            oldFull(element)
            fail("the old serializer accepted an infinity")
        } catch (expected: JSONException) {}
    }

    @Test fun fullAndDeltaNeverWriteANonFiniteNumber() {
        val element = Element(7, "glow", 3, 2, state(a = Double.POSITIVE_INFINITY, s = Double.NaN, rad = Double.NEGATIVE_INFINITY))
        assertTrue(element.unsettled)
        val full = element.full()
        assertFalse(full.has("a"))
        assertFalse(full.has("s"))
        assertFalse(full.has("rad"))
        assertEquals(10.0, full.getDouble("x"), 0.0)
        assertWritable(full.toString())
        val before = Element(7, "glow", 3, 2, state(a = 0.5, s = 0.8))
        val delta = element.delta(before)
        // (a number that cannot be written is no change a reader could apply: the key keeps its last value)
        assertNull(delta)
        val moved = Element(7, "glow", 3, 2, state(x = 12.0, a = Double.NaN))
        val change = moved.delta(before)!!
        assertEquals(setOf("x", "s"), names(change))
        assertWritable(change.toString())
    }

    @Test fun aFiniteStateIsNotTouched() {
        val element = Element(1, "card", null, 0, state(x = 1.5, rad = 4.0))
        assertFalse(element.unsettled)
        val copy = element.state.copyOf()
        assertTrue(settle(element, null).isEmpty())
        assertTrue(copy.contentEquals(element.state))
        assertEquals(oldFull(element).toString(), element.full().toString())
    }

    @Test fun aNonFiniteKeyKeepsItsLastFiniteValue() {
        val earlier = Element(7, "glow", 3, 2, state(a = 0.2, s = 0.5, v = 0.75))
        val element = Element(7, "glow", 3, 2, state(a = Double.NaN, s = Double.POSITIVE_INFINITY, v = Double.NaN))
        assertEquals(listOf("a", "s", "v"), settle(element, earlier))
        assertEquals(0.2, element.state[key("a")])
        assertEquals(0.5, element.state[key("s")])
        assertEquals(0.75, element.state[key("v")])
        assertNull(element.delta(earlier))  // a reader sees no change
    }

    @Test fun anOptionalKeyWithoutAnEarlierValueIsLeftAbsent() {
        val element = Element(7, "glow", 3, 2, state(s = Double.NaN, r = Double.NEGATIVE_INFINITY, rad = Double.NaN))
        settle(element, null)
        assertNull(element.state[key("s")])
        assertNull(element.state[key("r")])
        assertNull(element.state[key("rad")])
        assertEquals(1.0, element.state[key("a")])  // its place is known: it stays shown
        val full = element.full()
        assertFalse(full.has("s") || full.has("r") || full.has("rad"))
        assertTrue(full.has("x") && full.has("a"))
    }

    @Test fun anElementThatCannotBePlacedIsNotShown() {
        // seen before: it stays where it was, not shown
        val earlier = Element(9, "dot", 3, 2, state(x = 40.0, y = 300.0))
        val element = Element(9, "dot", 3, 2, state(x = Double.POSITIVE_INFINITY, y = 300.0, w = Double.NaN, a = 1.0))
        settle(element, earlier)
        assertEquals(40.0, element.state[key("x")])
        assertEquals(100.0, element.state[key("w")])
        assertEquals(0.0, element.state[key("a")])
        assertEquals(setOf("a"), names(element.delta(earlier)!!))
        // seen for the first time: a box of no size at 0, not shown (a "new" element must have x, y, w, h and a)
        val fresh = Element(10, "dot", 3, 2, state(x = Double.NaN, y = Double.NEGATIVE_INFINITY))
        settle(fresh, null)
        val full = fresh.full()
        for (name in listOf("x", "y", "w", "h", "a")) assertTrue(name, full.has(name))
        assertEquals(0.0, full.getDouble("x"), 0.0)
        assertEquals(0.0, full.getDouble("y"), 0.0)
        assertEquals(0.0, full.getDouble("a"), 0.0)
        assertWritable(full.toString())
    }

    @Test fun roundedNoLongerOverflowsToInfinity() {
        // 1e38 dp times 10 overflows a float: it used to come out as an infinity
        assertTrue(rint((1e38f * 10).toDouble()).isInfinite())
        assertEquals(1e38f.toDouble(), rounded(1e38f), 0.0)
        assertEquals(-Float.MAX_VALUE.toDouble(), rounded(-Float.MAX_VALUE, 1000), 0.0)
        assertTrue(rounded(Float.POSITIVE_INFINITY).isInfinite())  // (a true infinity stays one: `settle` handles it)
        assertTrue(rounded(Float.NaN).isNaN())
    }

    @Test fun roundedIsUnchangedForEveryOrdinaryNumber() {
        val old = { value: Float, precision: Int -> rint((value * precision).toDouble()).toFloat().toDouble() / precision }
        val random = Random(20261213)
        repeat(200_000) {
            val value = when (it % 4) {
                0 -> random.nextFloat() * 2f
                1 -> (random.nextFloat() - 0.5f) * 5000f
                2 -> (random.nextFloat() - 0.5f) * 1e7f
                else -> Float.fromBits(random.nextInt()).takeIf { f -> f.isFinite() && kotlin.math.abs(f) < 1e30f } ?: 0f
            }
            for (precision in intArrayOf(10, 100, 1000)) assertEquals(old(value, precision), rounded(value, precision), 0.0)
        }
    }

    @Test fun aHugeTransformStillMakesAnInfinityThatSettleMends() {
        // a box pushed 3e38 px away: its centre, (left + right) / 2, overflows a float
        val box = Clip.rectangle(3e38f, 0f, 3e38f + 288f, 100f).box(2.625f)
        assertTrue(box.x.isInfinite())
        val element = Element(4, "far", 1, 1, state(x = box.x, y = box.y, w = box.w, h = box.h))
        settle(element, Element(4, "far", 1, 1, state()))
        assertEquals(0.0, element.state[key("a")])
        assertWritable(element.full().toString())
    }

    @Test fun drawnAlphaIsWhatTheRendererDraws() {
        assertEquals(1f, drawnAlpha(Float.POSITIVE_INFINITY), 0f)
        assertEquals(1f, drawnAlpha(1.5f), 0f)
        assertEquals(0f, drawnAlpha(Float.NEGATIVE_INFINITY), 0f)
        assertEquals(0.25f, drawnAlpha(0.25f), 0f)
        assertTrue(drawnAlpha(Float.NaN).isNaN())
    }

    @Test fun eventFieldsLeaveOutWhatJsonCannotHold() {
        val fields = Json.fields(mapOf("what" to "tap", "dur" to Double.NaN, "fps" to 120, "scale" to Float.POSITIVE_INFINITY,
            "to" to listOf(0.0, Double.POSITIVE_INFINITY, 10.0, 20.0), "at" to listOf(1.5, 2.5),
            "spring" to mapOf("stiffness" to 300.0, "damping" to Double.NaN)))
        assertEquals(setOf("what", "fps", "at", "spring"), names(fields))
        assertEquals(setOf("stiffness"), names(fields.getJSONObject("spring")))
        assertWritable(fields.toString())
    }

    @Test fun aLineWithARefusedNumberIsWrittenWithoutIt() {
        // org.json from json.org refuses the number already when it is put; Android's only when the line is
        // written. A JSONObject can be given one past put through a map's values view; either way `line` leaves
        // it out instead of throwing.
        val record = JSONObject().put("f", 3).put("new", JSONArray().put(JSONObject().put("id", 1).put("x", 2.0)))
        assertEquals(record.toString(), Json.line(record))
        val cleaned = Json.clean(JSONObject().put("t", 1.0).put("pair", JSONArray().put(1.0).put(2.0))) as JSONObject
        assertEquals(setOf("t", "pair"), names(cleaned))
    }
}
