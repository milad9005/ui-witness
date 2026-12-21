"""Scrubs log text (an Android crash or ANR excerpt) before the witness keeps or prints it.

A line that names a credential (authorization, bearer, token, cookie, password, secret, an API or private key, ...)
is dropped whole. On the lines that remain, values that identify a person or open an account are replaced:
JSON web tokens, long opaque strings (32 or more key-like characters: keys, hashes, session ids), AWS access key
ids, e-mail addresses, phone numbers and IP addresses (v4 and v6). Package and class names, file:line positions,
process ids and short numbers are kept, so a stack trace still reads as one.
"""
import re

SECRET_LINE = re.compile(r"authorization|bearer|token|cookie|jwt|x-api-key|api[_-]?key|private[_-]?key|access[_-]?key"
                         r"|password|passwd|secret|credential", re.IGNORECASE)
JWT = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*(?![A-Za-z0-9_-])")
OPAQUE = re.compile(r"(?<![A-Za-z0-9_+/-])[A-Za-z0-9_+/-]{32,}={0,2}(?![A-Za-z0-9_+/-])")
AWS_KEY = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")
EMAIL = re.compile(r"(?<![\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")
HEX4 = r"[0-9A-Fa-f]{1,4}"
IPV6 = re.compile(rf"(?<![\w:])(?:(?:{HEX4}:){{7}}{HEX4}|(?:{HEX4}:){{1,6}}(?::{HEX4}){{1,6}}|(?:{HEX4}:){{1,7}}:|::(?:{HEX4}:){{0,6}}{HEX4})"
                  rf"(?:%\w+)?(?![\w:])")
# +<country> ..., (555) 123-4567, 555-123-4567, 555.123.4567, or 10 to 15 digits in a row
PHONE = re.compile(r"(?<![\w.+-])(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{2,4}(?:[ .-]?\d{2,4}){1,4}"
                   r"|\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}|\d{3}[.-]\d{3}[.-]\d{4}|\d{10,15})(?![\w.-])")

REDACTED = "«redacted»"


def scrub(line):
    """The line with personal and secret values replaced, or None when the whole line must be dropped."""
    if SECRET_LINE.search(line):
        return None
    line = JWT.sub(REDACTED, line)
    line = EMAIL.sub("«email»", line)
    line = AWS_KEY.sub(REDACTED, line)
    line = OPAQUE.sub(REDACTED, line)
    line = IPV6.sub(lambda found: "«ip»" if re.search(r"\d", found.group()) else found.group(), line)  # (not Kotlin's a::b)
    line = IPV4.sub("«ip»", line)
    return PHONE.sub("«phone»", line)


def scrub_text(text):
    """scrub() on every line; dropped lines leave no gap. Line endings are kept."""
    return "".join(clean for line in text.splitlines(keepends=True) if (clean := scrub(line)) is not None)
