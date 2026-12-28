"""Drive the compiled ncurses interface over a pseudo-terminal using a small session fixture."""
import json
import os
from pathlib import Path
import signal
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_chat_ui import scripted_chat

FIXTURE = '''import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for name in ('binary', 'model', 'workspace'):
    p.add_argument('--' + name)
a = p.parse_args()
def record(*fields):
    with (Path(a.workspace) / 'events').open('a') as f:
        print(json.dumps(fields), file=f)
def send(kind, value=''):
    print(kind + '\\t' + value.encode().hex(), flush=True)
record('open', a.binary, os.getpid())
effort, ram, context, output = 'none', 3, 512, 4096
qsa, kv, borrow, draft = 'off', 'kv4', 'off', 'off'
def settings():
    experiments = f'\\nqsa {qsa} off,on\\nkv {kv} kv4,kv5,disk5\\nborrow {borrow} off,on\\ndraft {draft} off,lookup2'
    if a.binary == 'second':
        experiments = ''
    send('SETTINGS', f'effort {effort} none,low,high\\nram {ram << 30} 16\\ncontext {context} 32768\\noutput {output}{experiments}')
send('READY', a.binary + ' · file tools')
settings()
for raw in sys.stdin:
    verb, payload = raw.rstrip('\\n').split('\\t')
    value = bytes.fromhex(payload).decode()
    record(verb, value)
    if verb == 'SET':
        field, value = value.split(' ')
        if field == 'ram' and int(value) <= 16: ram = int(value)
        elif field == 'context' and 128 <= int(value) <= 32768: context = int(value)
        elif field == 'output' and 1 <= int(value) <= 32768: output = int(value)
        elif field == 'effort' and value in ('none','low','high'): effort = value
        elif field == 'qsa' and value in ('off','on'): qsa = value
        elif field == 'kv' and value in ('kv4','kv5','disk5'): kv = value
        elif field == 'borrow' and value in ('off','on'): borrow = value
        elif field == 'draft' and value in ('off','lookup2'): draft = value
        else: send('ERROR', 'Invalid local setting')
        settings()
        send('DONE')
        continue
    if verb == 'QUIT':
        break
    if verb == 'SEND' and value == 'reasoning-test':
        send('THINK')
        send('THINK', 'internal café ')
        send('THINK', 'reasoning')
        send('CONTEXT', '128 512')
        end = time.monotonic() + 5
        while not (Path(a.workspace) / 'release-reasoning').exists():
            if time.monotonic() >= end:
                raise TimeoutError('PTY did not release the reasoning turn')
            time.sleep(.01)
        send('NOTICE', 'Omitted older turns from the prompt.')
        send('TEXT', 'Separate response')
        send('NOTICE', 'Reply ended at its token limit.')
        send('STATS', 'Prefill 32 tok · 64.0 tok/s   Decode 8 tok · 4.0 tok/s')
        send('DONE')
    elif verb == 'SEND' and value == 'cancellation-test':
        send('TEXT', 'Visible partial before cancellation')
        time.sleep(20)
        send('TEXT', 'Must never reach the transcript')
    elif verb == 'SEND':
        send('TOOL', 'write\\ttest')
        send('CONFIRM', 'nonce-123\\n--- a/test\\n+++ b/test\\n+hello')
    if verb in ('YES','NO'):
        send('TOOLOUT', 'Wrote test (6 bytes).' if verb == 'YES' else 'Write declined.')
        send('TOOLEND', 'ok' if verb == 'YES' else 'declined')
        send('TEXT', 'Saved' if verb == 'YES' else 'Declined')
        send('DONE')
'''


class ChatTerminal(unittest.TestCase):
    def test_chat_controls_and_backend_lifecycle_at_100_columns(self):
        self.run_scenario(100)

    def test_chat_controls_and_backend_lifecycle_on_a_wide_terminal(self):
        self.run_scenario(180)

    def run_scenario(self, columns):
        chat = scripted_chat(self, FIXTURE, sys.executable, columns=columns,
                             models=('Alpha', 'first', '.', 'Beta', 'second', '.'))
        folder = Path(chat.workspace.name)

        def events(*start):
            """What the backends recorded that begins so: events('open', 'first')."""
            path = folder / 'events'
            lines = path.read_text().splitlines() if path.exists() else []
            return [event for event in map(json.loads, lines) if event[:len(start)] == list(start)]

        def end_backends():
            for *_, pid in events('open'):
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        self.addCleanup(end_backends)

        def escape(closes, text='Write a message'):
            """Each step waits for what the one before it changed, so no key arrives before the view it is for."""
            chat.escape()
            chat.shows(text, absent=closes)

        chat.shows('Alpha')
        chat.wait(lambda: events('open', 'first'))
        chat.shows('palette')
        chat.send('/model\r')
        chat.shows('Beta')
        escape('Beta')
        chat.send('/')
        chat.shows('Keys and commands')
        chat.shows('Switch model')
        chat.send('mo\t')
        chat.shows('› /model')
        chat.send('\r')
        chat.shows('Beta')
        escape('Beta')

        chat.send('draft\x13')  # Ctrl-S with a draft in the composer
        chat.shows('Local model settings')
        chat.send('\r\x1bOB\r')
        chat.wait(lambda: events('SET', 'effort low'))
        chat.shows('RAM budget')
        chat.shows('Context window')
        chat.send('\x1bOB\r')
        chat.shows('Budget in GiB')
        chat.send('4\r')
        chat.wait(lambda: events('SET', 'ram 4'))
        chat.shows('4 GiB', absent='Budget in GiB')
        chat.send('\x1bOB\r8192\r')
        chat.wait(lambda: events('SET', 'context 8192'))
        chat.shows('8192 tokens')
        escape('Local model settings', 'draft')
        chat.send('\x15/output 1024\r')
        chat.wait(lambda: events('SET', 'output 1024'))
        chat.shows('1024 tokens')
        escape('1024 tokens')
        for command, setting in (('/qsa on', 'qsa on'), ('/kv disk5', 'kv disk5')):
            chat.send(command + '\r')
            chat.wait(lambda: events('SET', setting))
            chat.shows('Decoder experiments')
            escape('Decoder experiments')

        chat.send('/exp')
        chat.shows('/experiments')
        chat.send('\t\r')
        for text in ('Decoder experiments', 'Expert borrowing', 'Not in this build', 'PLE read-ahead'):
            chat.shows(text)
        chat.send('\x1bOB\r')  # KV cache choices explain the highlighted format
        chat.shows('KIVI')
        chat.send('\x1b\x1bOA')  # Escape and Up in one burst are two keys
        chat.shows('edit', absent='KIVI')
        chat.send('\x1bOB\x1bOB\r\x1bOB\r')
        chat.wait(lambda: events('SET', 'borrow on'))
        chat.resize(12, 42)
        chat.shows('interface')
        chat.send('\t\t')  # experiments, interface, then the model settings again
        chat.shows('Local model settings')
        chat.resize(30, columns)
        chat.shows('Local model settings')
        escape('Local model settings')
        chat.send('/ram 30\r')
        chat.shows('Invalid local setting')
        self.assertTrue(events('SET', 'ram 30'))
        escape('Invalid local setting')

        reasoning = 'internal café reasoning'
        chat.send('reasoning-test\r')
        chat.shows('128/512')
        chat.shows('Thinking', absent=reasoning)
        chat.send('\x14')  # Ctrl-T while the model is still responding
        chat.shows(reasoning, absent='Separate response')
        (folder / 'release-reasoning').touch()
        for text in ('Separate response', 'System', 'Omitted older turns from the prompt.',
                     'Reply ended at its token limit.', 'Prefill 32 tok', 'Decode 8 tok'):
            chat.shows(text)
        chat.send('/think\r')
        chat.shows('▸', absent=reasoning)  # the reasoning caption is folded now
        chat.resize(16, 28)
        chat.shows('25%', absent='internal')
        chat.shows('Write a message')
        chat.resize(30, columns)
        chat.shows('Separate response')
        chat.send('/think\r')
        chat.shows(reasoning)
        self.assertEqual(events('SEND'), [['SEND', 'reasoning-test']])

        chat.send('/help\r')
        chat.shows('Navigation')
        chat.send('\x1b[6~' * 3)  # the help is longer than the screen: scroll to the end
        for text in ('Project folder', str(folder.parent.parent), 'File tools'):
            chat.shows(text)
        chat.send('\x07')  # Ctrl-G closes help
        chat.shows('a message', absent='Project folder')
        chat.shows('128/512')

        chat.send('caffè\r')
        chat.shows('+hello')
        self.assertTrue(events('SEND', 'caffè'))
        chat.send('\x07')
        chat.shows('Navigation')
        chat.send('y\x07y')  # Approval in help and input queued at close are ignored.
        chat.shows('+hello', absent='Navigation')
        self.assertFalse(events('YES'))
        chat.send('n')
        chat.shows('Declined')
        self.assertTrue(events('NO', 'nonce-123'))
        self.assertFalse(events('YES'))

        old_pid = events('open')[0][2]
        chat.send('cancellation-test\r')
        chat.shows('Visible partial before cancellation')
        chat.send('\x03')
        # This backend never reads the STOP frame, so the interface gives up waiting and cancels hard.
        chat.wait(lambda: len(events('open', 'first')) == 2, timeout=10)
        chat.shows('Request cancelled.', absent='Must never reach the transcript')
        chat.shows('Visible partial before cancellation')
        with self.assertRaises(ProcessLookupError):
            os.kill(old_pid, 0)
        old_pid = events('open', 'first')[-1][2]
        chat.send('unsent draft\t')
        chat.shows('Beta')
        chat.send('\x1bOB\r')  # xterm application-cursor Down, then Enter
        chat.wait(lambda: events('open', 'second'))
        chat.resize(30, 240)  # the mode shows only beside the whole path, however long this checkout's is
        chat.shows('file tools', absent=reasoning)
        chat.resize(30, columns)
        chat.shows('unsent draft')
        # The draft survives the model switch, so remove it before the command and type it again after.
        chat.send('\x7f' * len('unsent draft') + '/experiments\r')
        chat.shows('No experiments are available', absent='Expert borrowing')
        escape('No experiments are available')
        new_pid = events('open', 'second')[0][2]
        with self.assertRaises(ProcessLookupError):
            os.kill(old_pid, 0)
        chat.send('unsent draft\r')
        chat.shows('Allow write?')  # keys typed before a question appears are dropped
        self.assertTrue(events('SEND', 'unsent draft'))
        chat.send('\x04')
        # Darwin's terminal-mode restore waits for the PTY output to drain.
        chat.wait(lambda: chat.proc.poll() is not None)
        self.assertEqual(chat.proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(new_pid, 0)


if __name__ == '__main__':
    unittest.main()
