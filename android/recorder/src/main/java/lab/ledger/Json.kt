package lab.ledger

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

/**
 * org.json refuses NaN and the infinities: JSONObject.put throws at once, and a JSONArray that holds one throws when
 * it is written. The ledger is written on the recorder's own thread, where nothing would catch that, so one such
 * number took the whole app down (Element.full, "Forbidden numeric value: Infinity"). Every record goes through
 * here or through Element, and neither lets a number JSON cannot hold through: such a number is left out.
 */
internal object Json {
    @JvmStatic fun finite(value: Any?): Boolean = when (value) {
        is Double -> !value.isNaN() && !value.isInfinite()
        is Float -> !value.isNaN() && !value.isInfinite()
        else -> true
    }

    /** What clean gives for something to leave out. */
    private val OMIT = Any()

    /** An object of these fields, without a field that is (or is a list that holds) a number JSON cannot hold. */
    fun fields(fields: Map<String, Any?>): JSONObject {
        val result = JSONObject()
        for ((key, value) in fields) {
            val clean = clean(value)
            if (clean !== OMIT && clean != null) result.put(key, clean)
        }
        return result
    }

    /**
     * One ledger line. A record that holds a refused number (it cannot, but if) is written without it.
     * (Android's JSONObject.toString does not throw on one: it catches its own JSONException and returns null, as
     * json.org's does. A null here used to reach the writer, which wrote the word "null" as the line.)
     */
    fun line(record: JSONObject): String {
        val text: String? = try { record.toString() } catch (_: JSONException) { null }
        if (text != null) return text
        val cleaned: String? = try { (clean(record) as? JSONObject)?.toString() } catch (_: JSONException) { null }
        return cleaned ?: "{}"
    }

    /**
     * The value with every number JSON cannot hold left out: from an object, the key that holds it; a list that
     * holds one is left out as a whole (a list of numbers is a point or a box, and without one of its numbers
     * it would be another).
     */
    internal fun clean(value: Any?): Any? = when (value) {
        null -> null
        is Double, is Float -> if (finite(value)) value else OMIT
        is JSONObject -> {
            val result = JSONObject()
            val keys = value.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                val clean = clean(value.opt(key))
                if (clean !== OMIT && clean != null) result.put(key, clean)
            }
            result
        }
        is JSONArray -> {
            val result = JSONArray()
            var omitted = false
            for (index in 0 until value.length()) {
                val clean = clean(value.opt(index))
                if (clean === OMIT) { omitted = true; break }
                result.put(clean ?: JSONObject.NULL)
            }
            if (omitted) OMIT else result
        }
        is Map<*, *> -> fields(value.entries.associate { (key, item) -> key.toString() to item })
        is Collection<*> -> {
            val result = JSONArray()
            var omitted = false
            for (item in value) {
                val clean = clean(item)
                if (clean === OMIT) { omitted = true; break }
                result.put(clean ?: JSONObject.NULL)
            }
            if (omitted) OMIT else result
        }
        else -> value
    }
}
