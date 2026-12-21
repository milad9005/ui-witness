"""Synthetic crash log excerpts only; no devices or real log content."""
import importlib.util
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('session', LAB / 'session.py')
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)
sys.path.append(str(LAB))
import witness_scrub  # noqa: E402


class LogScrub(unittest.TestCase):
    def test_policy_before_witness_evidence(self):
        fake = 'FATAL EXCEPTION: main\nPASSWORD: FAKE\nvalue=' + 'a' * 32 + '\n'
        self.assertEqual(session.scrub_android_log(fake), 'FATAL EXCEPTION: main\nvalue=«redacted»\n')

    def test_crash_excerpt_scrubbed_before_truncating(self):
        fake = ('100.0 1 1 E AndroidRuntime: FATAL EXCEPTION: main\n'
                '100.0 1 1 E AndroidRuntime: Process: com.example.app, PID: 1\n'
                '100.0 1 1 E AndroidRuntime: ' + 'x' * 200 + ' PASSWORD: FAKE\n')
        with patch.object(session, 'run', return_value=type('Reply', (), {'stdout': fake})()):
            result = session.android_log('com.example.app', 99, 'crash')
        self.assertIn('FATAL EXCEPTION', result)
        self.assertIn('Process: com.example.app, PID: 1', result)
        self.assertNotIn('PASSWORD', result)
        self.assertNotIn('x' * 32, result)


class Scrubber(unittest.TestCase):
    def test_a_stack_trace_reads_as_one(self):
        lines = ['AndroidRuntime: Process: com.example.app, PID: 4000',
                 'AndroidRuntime: java.lang.IllegalStateException: boom',
                 '\tat com.example.app.Main.onClick(Main.kt:12)',
                 'ActivityManager: ANR in com.example.app (com.example.app/.Main)',
                 'at 10:42:01.123 Foo::bar a::b android.view.View@a1b2c3 id 1234567']
        for line in lines:
            self.assertEqual(witness_scrub.scrub(line), line)

    def test_credential_lines_are_dropped(self):
        for line in ('Authorization: Bearer abc', 'set-cookie: a=b', 'x-api-key: 123', 'api_key=abc', 'the token expired',
                     'password: hunter2', 'client secret abc', 'private-key loaded'):
            self.assertIsNone(witness_scrub.scrub(line), line)

    def test_values_are_replaced(self):
        cases = {
            'user jane.doe+qa@example.co.uk failed': 'user «email» failed',
            'connect to /192.0.2.20:443 failed': 'connect to /«ip»:443 failed',
            'hosts fe80::1%wlan0 2001:db8::8a2e:370:7334 2001:0db8:0000:0000:0000:ff00:0042:8329': 'hosts «ip» «ip» «ip»',
            'call +1 415-555-0132, (415) 555-0132, 415.555.0132 or 4155550132': 'call «phone», «phone», «phone» or «phone»',
            'id AKIAIOSFODNN7EXAMPLE x': 'id «redacted» x',
            'header eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl ok': 'header «redacted» ok',
            'value=' + 'Ab3_' * 8 + '==': 'value=«redacted»',
        }
        for line, expected in cases.items():
            self.assertEqual(witness_scrub.scrub(line), expected)

    def test_text_keeps_its_line_endings(self):
        self.assertEqual(witness_scrub.scrub_text('a\nthe token\nb\r\nc'), 'a\nb\r\nc')


if __name__ == '__main__':
    unittest.main()
