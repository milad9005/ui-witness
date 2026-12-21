package lab.ledger

import android.text.InputType
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** A password field's text never reaches the ledger (`./build.sh :recorder:testDebugUnitTest`). */
class PasswordTest {
    private val text = InputType.TYPE_CLASS_TEXT
    private val number = InputType.TYPE_CLASS_NUMBER

    @Test fun everyPasswordInputTypeIsSecret() {
        for (variation in listOf(InputType.TYPE_TEXT_VARIATION_PASSWORD, InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
                                 InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)) {
            assertTrue(isPassword(text or variation, null))
            // (flags such as no-suggestions or multi-line do not change it)
            assertTrue(isPassword(text or variation or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS, null))
        }
        assertTrue(isPassword(number or InputType.TYPE_NUMBER_VARIATION_PASSWORD, null))
    }

    @Test fun ordinaryInputTypesAreNot() {
        for (type in listOf(InputType.TYPE_NULL, text, text or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
                            text or InputType.TYPE_TEXT_VARIATION_URI, text or InputType.TYPE_TEXT_VARIATION_PERSON_NAME,
                            number, number or InputType.TYPE_NUMBER_FLAG_DECIMAL, InputType.TYPE_CLASS_PHONE,
                            // (the number class's password variation, 0x10, is the text class's URI variation: not a password there)
                            text or InputType.TYPE_NUMBER_VARIATION_PASSWORD)) {
            assertFalse("type $type", isPassword(type, null))
        }
    }

    @Test fun aPasswordTransformationIsSecretWhateverTheInputType() {
        assertTrue(isPassword(InputType.TYPE_NULL, android.text.method.PasswordTransformationMethod()))
        assertFalse(isPassword(InputType.TYPE_NULL, android.text.method.HideReturnsTransformationMethod()))
    }

    @Test fun aSecretIsABulletPerCharacterAtMost16() {
        val secret = text or InputType.TYPE_TEXT_VARIATION_PASSWORD
        assertEquals("••••••", textOf("abc123", secret, null))
        assertEquals("•".repeat(16), textOf("correct horse battery staple", secret, null))
        assertEquals("••", textOf("😀é", secret, null))  // (characters, not UTF-16 units)
        assertEquals("abc123", textOf("abc123", text, null))
        for (shown in listOf(textOf("abc123", secret, null), textOf("hunter2hunter2hunter2", secret, null))) {
            assertFalse(shown.contains("abc") || shown.contains("hunter") || shown.contains("1"))
        }
    }

    @Test fun theLedgerLineHoldsOnlyTheBullets() {
        val element = Element(3, "password", 1, 2, arrayOf(10.0, 20.0, 300.0, 48.0, 1.0, null, null, 0, 1.0, null, null,
            null, null, textOf("abc123", text or InputType.TYPE_TEXT_VARIATION_PASSWORD, null),
            null, null, null, "focused", null, null, null, null))
        val line = Json.line(JSONObject().put("f", 1).put("t", 1.0).put("new", org.json.JSONArray().put(element.full())))
        assertFalse(line, line.contains("abc123"))
        // read back as an ordinary text
        assertEquals("••••••", JSONObject(line).getJSONArray("new").getJSONObject(0).getString("txt"))
    }
}
