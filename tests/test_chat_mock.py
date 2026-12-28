"""The debug mock session speaks the chat wire protocol: it thinks, answers with the prompt and applies settings."""
from pathlib import Path
import subprocess
import unittest

MOCK = Path(__file__).resolve().parents[1] / 'build/debug/mock-session'


def frame(verb, text=''):
    return f'{verb}\t{text.encode().hex()}\n'.encode()


def converse(*frames):
    """Send frames then QUIT. Return the (verb, text) pairs the mock wrote."""
    done = subprocess.run([MOCK, '-u', 'session'], input=b''.join((*frames, frame('QUIT'))),
                          capture_output=True, timeout=20, check=True)
    assert not done.stderr, done.stderr
    return [(v.decode(), bytes.fromhex(h.decode()).decode())
            for v, h in (line.split(b'\t') for line in done.stdout.splitlines())]


class MockSession(unittest.TestCase):
    def test_thinks_then_echoes_the_prompt(self):
        out = converse(frame('SEND', 'héllo big world'))
        verbs = [v for v, _ in out]
        self.assertEqual(verbs[:4], ['READY', 'SETTINGS', 'CONTEXT', 'COMMANDS'])
        self.assertEqual(verbs[-3:], ['STATS', 'STATUS', 'DONE'])
        first_text = verbs.index('TEXT')
        self.assertTrue(all(v == 'THINK' for v in verbs[4:first_text]) and first_text > 4)
        self.assertEqual(''.join(t for v, t in out if v == 'TEXT'), 'You said: héllo big world')
        self.assertIn('3 words', ''.join(t for v, t in out if v == 'THINK'))

    def test_effort_none_skips_thinking(self):
        out = converse(frame('SET', 'effort none'), frame('SEND', 'hi'))
        self.assertNotIn('THINK', [v for v, _ in out])
        self.assertEqual(''.join(t for v, t in out if v == 'TEXT'), 'You said: hi')

    def test_settings_are_applied_or_rejected(self):
        out = converse(frame('SET', 'ram 8'), frame('SET', 'context 99999'))
        settings = [t for v, t in out if v == 'SETTINGS']
        self.assertIn(f'ram {8 << 30} 16', settings[1])
        self.assertIn('context 8192 32768', settings[2])
        self.assertEqual([t for v, t in out if v == 'ERROR'], ['Invalid local setting'])
        self.assertEqual([v for v, _ in out].count('DONE'), 2)

    def test_long_replies_report_their_speed_while_they_stream(self):
        out = converse(frame('SEND', 'long'))
        status = [t for v, t in out if v == 'STATUS']
        self.assertTrue(status[1:] and all(t.startswith('decode_tps ') for t in status[:-1]))

    def test_tools_prompt_makes_calls_with_output_and_ends(self):
        out = converse(frame('SEND', 'tools'), frame('YES', 'mock-nonce'))
        calls = [t.split('\t')[0] for v, t in out if v == 'TOOL']
        self.assertEqual(calls, ['ls', 'read', 'edit', 'write'])
        self.assertEqual([t for v, t in out if v == 'TOOLEND'], ['ok', 'error', 'declined'])  # unanswered: declined
        self.assertIn('line 30 of src/main.c', ''.join(t for v, t in out if v == 'TOOLOUT'))
        self.assertEqual([v for v, _ in out][-4:], ['TEXT', 'STATS', 'STATUS', 'DONE'])

    def test_new_starts_a_conversation_and_keeps_the_settings(self):
        out = converse(frame('SET', 'ram 8'), frame('NEW'))
        self.assertEqual([v for v, _ in out][-5:], ['READY', 'SETTINGS', 'CONTEXT', 'COMMANDS', 'DONE'])
        self.assertIn(f'ram {8 << 30} 16', out[-4][1])


if __name__ == '__main__':
    unittest.main()
