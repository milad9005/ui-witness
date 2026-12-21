package lab.ledger

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

/** Fixes from the review of 2026-12-13 that need no device (`./build.sh :recorder:testDebugUnitTest`). */
class RecorderReviewTest {
    /**
     * A list holding NaN, as Android's org.json takes it: its JSONArray.put(Object) does not check the number (only
     * writing the list fails). json.org's checks it at once, so on the JVM the number is put past that check.
     */
    private fun refusedList(): JSONArray {
        val list = JSONArray().put(1.0)
        try {
            list.put(Double.NaN as Any)
        } catch (_: JSONException) {
            val field = JSONArray::class.java.declaredFields.first { java.util.List::class.java.isAssignableFrom(it.type) }
            field.isAccessible = true
            @Suppress("UNCHECKED_CAST")
            (field.get(list) as MutableList<Any?>).add(Double.NaN)
        }
        return list
    }

    /** Json.line before the fix (Json.kt:34-36 at f3c2b048). */
    private fun oldLine(record: JSONObject): String? =
        try { record.toString() } catch (_: JSONException) { (Json.clean(record) as? JSONObject ?: JSONObject()).toString() }

    @Test fun toStringReturnsNullOnARefusedNumberInsteadOfThrowing() {
        // (Android's JSONObject.toString catches its JSONException and returns null; json.org's does the same)
        val record = JSONObject().put("f", 3).put("to", refusedList())
        val written: String? = record.toString()
        assertNull(written)
        // the old guard never saw an exception: the line it handed the writer was null (written as "null")
        assertNull(oldLine(record))
    }

    @Test fun aLineWithARefusedNumberIsWrittenWithoutIt() {
        val record = JSONObject().put("f", 3).put("t", 12.5).put("to", refusedList())
            .put("new", JSONArray().put(JSONObject().put("id", 1).put("x", 2.0)))
        val line = Json.line(record)
        assertFalse(line, line.contains("NaN") || line.contains("null"))
        val back = JSONObject(line)
        assertEquals(setOf("f", "t", "new"), back.keys().asSequence().toSet())  // the list that held NaN is left out
        assertEquals(2.0, back.getJSONArray("new").getJSONObject(0).getDouble("x"), 0.0)
    }

    @Test fun aRefusedNumberDeepInsideIsLeftOutWithItsList() {
        val inner = JSONObject().put("kind", "key").put("at", refusedList()).put("phase", "down")
        val ev = JSONObject(Json.line(JSONObject().put("ev", inner))).getJSONObject("ev")
        assertEquals(setOf("kind", "phase"), ev.keys().asSequence().toSet())
        assertEquals("key", ev.getString("kind"))
    }

    @Test fun anOrdinaryLineIsUnchanged() {
        val record = JSONObject().put("ev", JSONObject().put("kind", "touch").put("t", 1.25).put("phase", "down")
            .put("at", JSONArray(listOf(201.5, 640.0))))
        assertEquals(record.toString(), Json.line(record))
    }

    @Test fun aKeyThatTypesACharacterIsNeverWrittenAsThatCharacter() {
        assertEquals("text", keyName(android.view.KeyEvent.KEYCODE_A, printing = true))
        assertEquals("text", keyName(android.view.KeyEvent.KEYCODE_7, printing = true))
        assertEquals("enter", keyName(android.view.KeyEvent.KEYCODE_ENTER, printing = false))
        assertEquals("enter", keyName(android.view.KeyEvent.KEYCODE_NUMPAD_ENTER, printing = false))
        // (KeyEvent.keyCodeToString is a stub on the JVM: the code is written when the platform names nothing)
        assertEquals("key 4", keyName(android.view.KeyEvent.KEYCODE_BACK, printing = false))
    }
}
