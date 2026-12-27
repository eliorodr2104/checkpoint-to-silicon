"""Drive the compiled ncurses interface over a pseudo-terminal using a small session fixture."""
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest

UI = Path(__file__).resolve().parents[1] / 'build/chat-ui'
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
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.chat-terminal-') as temp:
            root = Path(temp)
            backend = root / 'backend.py'
            backend.write_text(FIXTURE)
            master, slave = pty.openpty()
            self.addCleanup(os.close, master)
            try:
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 30, columns, 0, 0))
                proc = subprocess.Popen([UI, sys.executable, backend, root,
                                         'Alpha', 'first', root, 'Beta', 'second', root],
                                        stdin=slave, stdout=slave, stderr=slave,
                                        env={**os.environ, 'TERM':'xterm-256color', 'LC_ALL':'en_US.UTF-8'})
            finally:
                os.close(slave)
            screen = bytearray()

            def events():
                path = root / 'events'
                return [json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []

            def wait_for(check, timeout=10):
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    if check():
                        return
                    if select.select([master], [], [], .05)[0]:
                        try:
                            screen.extend(os.read(master, 16384))
                        except OSError:
                            break
                if check():
                    return
                self.fail(f'UI did not reach expected state, events={events()} terminal={bytes(screen[-500:])!r}')

            def escape():
                os.write(master, b'\x1b')
                # Escape and a character in one burst would be Alt with that character: let the UI read the
                # Escape first, draining its output so a full terminal buffer cannot hold it back
                end = time.monotonic() + .15
                while time.monotonic() < end:
                    if select.select([master], [], [], .02)[0]:
                        screen.extend(os.read(master, 16384))

            def resize(rows, width):
                fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', rows, width, 0, 0))
                os.kill(proc.pid, signal.SIGWINCH)

            try:
                wait_for(lambda: b'Alpha' in screen)
                wait_for(lambda: any(e[:2] == ['open','first'] for e in events()))
                wait_for(lambda: b'palette' in screen)
                os.write(master, b'/model\r')
                wait_for(lambda: b'Beta' in screen)
                escape()
                wait_for(lambda: b'Write a message' in screen)
                screen.clear()
                os.write(master, b'/')
                wait_for(lambda: b'Keys and commands' in screen and b'Switch model' in screen)
                screen.clear()
                os.write(master, b'mo\t')
                wait_for(lambda: b'/model' in screen or b'del' in screen)
                os.write(master, b'\r')
                wait_for(lambda: b'Beta' in screen)
                escape()
                wait_for(lambda: b'Write a message' in screen)
                screen.clear()
                os.write(master, b'draft\x13')  # Ctrl-S with a draft in the composer
                wait_for(lambda: b'Local model settings' in screen)
                os.write(master, b'\r\x1bOB\r')
                wait_for(lambda: ['SET', 'effort low'] in events())
                screen.clear()
                resize(30, columns)  # curses sends changed cells only, so force a full repaint before scraping
                wait_for(lambda: b'RAM budget' in screen and b'Context window' in screen)
                screen.clear()
                os.write(master, b'\x1bOB\r')
                wait_for(lambda: b'Budget in GiB' in screen)
                os.write(master, b'4\r')
                wait_for(lambda: ['SET','ram 4'] in events())
                resize(30, columns + 1)
                wait_for(lambda: b'4 GiB' in screen)
                screen.clear()
                os.write(master, b'\x1bOB\r8192\r')
                wait_for(lambda: ['SET','context 8192'] in events())
                resize(30, columns)
                wait_for(lambda: b'8192 tokens' in screen)
                escape()
                wait_for(lambda: b'draft' in screen)
                os.write(master, b'\x15/output 1024\r')
                wait_for(lambda: ['SET', 'output 1024'] in events())
                resize(30, columns + 1)
                wait_for(lambda: b'1024 tokens' in screen)
                escape()
                wait_for(lambda: b'Write a message' in screen)
                for width, command, setting in ((columns + 3, b'/qsa on', 'qsa on'),
                                                (columns + 4, b'/kv disk5', 'kv disk5')):
                    screen.clear()
                    os.write(master, command + b'\r')
                    wait_for(lambda: ['SET', setting] in events())
                    resize(30, width)
                    wait_for(lambda: b'edit' in screen)
                    escape()
                    resize(30, columns + 1)
                    wait_for(lambda: b'Write a message' in screen)
                screen.clear()
                os.write(master, b'/exp')
                wait_for(lambda: b'/experiments' in screen)
                os.write(master, b'\t\r')
                wait_for(lambda: b'Decoder experiments' in screen and b'Expert borrowing' in screen)
                wait_for(lambda: b'Not in this build' in screen and b'PLE read-ahead' in screen)
                os.write(master, b'\x1bOB\r')  # KV cache choices explain the highlighted format
                wait_for(lambda: b'KIVI' in screen)
                os.write(master, b'\x1b\x1bOA')
                wait_for(lambda: b'Where attention keeps past tokens' in screen or b'edit' in screen)
                os.write(master, b'\x1bOB\x1bOB\r\x1bOB\r')
                wait_for(lambda: ['SET', 'borrow on'] in events())
                resize(12, 42)
                wait_for(lambda: b'interface' in screen)
                screen.clear()
                os.write(master, b'\t\t')  # experiments, interface, then the model settings again
                wait_for(lambda: b'Local model settings' in screen)
                resize(30, columns + 1)
                escape()
                wait_for(lambda: b'Write a message' in screen)
                os.write(master, b'/ram 30\r')
                wait_for(lambda: b'Invalid local setting' in screen)
                self.assertIn(['SET','ram 30'], events())
                escape()
                wait_for(lambda: b'Write a message' in screen)
                screen.clear()
                reasoning = 'internal café reasoning'.encode()
                os.write(master, b'reasoning-test\r')
                wait_for(lambda: b'128/512' in screen)
                self.assertIn(b'Thinking', screen)
                self.assertNotIn(reasoning, screen)
                os.write(master, b'\x14')  # Ctrl-T while the model is still responding
                wait_for(lambda: reasoning in screen)
                self.assertNotIn(b'Separate response', screen)
                (root / 'release-reasoning').touch()
                wait_for(lambda: b'Separate response' in screen)
                wait_for(lambda: b'System' in screen and b'Omitted older turns from the prompt.' in screen
                         and b'Reply ended at its token limit.' in screen)
                wait_for(lambda: b'Prefill 32 tok' in screen and b'Decode 8 tok' in screen)
                screen.clear()
                screen.clear()
                os.write(master, b'/think\r')
                wait_for(lambda: '▸'.encode() in screen)  # the reasoning caption is folded now
                screen.clear()
                resize(16, 28)
                wait_for(lambda: b'25%' in screen)
                self.assertIn(b'Write a message', screen)
                self.assertNotIn(b'internal', screen)
                screen.clear()
                resize(30, columns)
                wait_for(lambda: b'Separate response' in screen)
                screen.clear()
                os.write(master, b'/think\r')
                wait_for(lambda: reasoning in screen)
                self.assertEqual([e for e in events() if e[0] == 'SEND'], [['SEND', 'reasoning-test']])
                screen.clear()
                os.write(master, b'/help\r')
                wait_for(lambda: b'Navigation' in screen)
                os.write(master, b'\x1b[6~' * 3)  # the help is longer than the screen: scroll to the end
                wait_for(lambda: b'Project folder' in screen)
                # curses sends only changed cells; repaint fully so the path does not depend on earlier rows.
                screen.clear()
                resize(30, columns)
                wait_for(lambda: str(root.parent.parent).encode() in screen and b'File tools' in screen)
                os.write(master, b'\x07')  # Ctrl-G closes help
                wait_for(lambda: b'a message' in screen)
                screen.clear()
                resize(30, columns + 1)
                wait_for(lambda: b'128/512' in screen)
                screen.clear()
                os.write(master, 'caffè\r'.encode())
                wait_for(lambda: b'+hello' in screen)
                self.assertIn(['SEND', 'caffè'], events())
                screen.clear()
                os.write(master, b'\x07')
                wait_for(lambda: b'Navigation' in screen)
                screen.clear()
                os.write(master, b'y\x07y')  # Approval in help and input queued at close are ignored.
                wait_for(lambda: b'Navigation' not in screen[-200:])
                resize(30, columns)  # repaint whole rows: the help covered only part of them
                wait_for(lambda: b'+hello' in screen)
                self.assertFalse(any(e[0] == 'YES' for e in events()))
                os.write(master, b'n')
                wait_for(lambda: b'Declined' in screen)
                self.assertIn(['NO', 'nonce-123'], events())
                old_pid = events()[0][2]
                os.write(master, b'cancellation-test\r')
                wait_for(lambda: b'Visible partial before cancellation' in screen)
                os.write(master, b'\x03')
                # This backend never reads the STOP frame, so the interface gives up waiting and cancels hard.
                wait_for(lambda: ['STOP', ''] in events() or sum(e[:2] == ['open','first'] for e in events()) == 2)
                wait_for(lambda: sum(e[:2] == ['open','first'] for e in events()) == 2, timeout=10)
                screen.clear()
                resize(30, columns + 1)
                wait_for(lambda: b'Visible partial before cancellation' in screen and b'Request cancelled.' in screen)
                self.assertNotIn(b'Must never reach the transcript', screen)
                with self.assertRaises(ProcessLookupError):
                    os.kill(old_pid, 0)
                old_pid = next(e[2] for e in reversed(events()) if e[:2] == ['open','first'])
                screen.clear()
                os.write(master, b'unsent draft\t')
                wait_for(lambda: b'Beta' in screen)
                os.write(master, b'\x1bOB\r')  # xterm application-cursor Down, then Enter
                wait_for(lambda: any(e[:2] == ['open','second'] for e in events()))
                wait_for(lambda: b'Write a message' in screen or b'unsent draft' in screen)
                resize(30, 240)  # the mode shows only beside the whole path, however long this checkout's is
                wait_for(lambda: b'file tools' in screen)
                resize(30, columns + 1)
                self.assertNotIn(reasoning, screen)
                # The draft survives the model switch, so remove it before the command and type it again after.
                os.write(master, b'\x7f' * len('unsent draft'))
                screen.clear()
                os.write(master, b'/experiments\r')
                wait_for(lambda: b'No experiments are available' in screen)
                self.assertNotIn(b'Expert borrowing', screen)
                escape()
                wait_for(lambda: b'Write a message' in screen)
                new_pid = next(e[2] for e in events() if e[:2] == ['open','second'])
                with self.assertRaises(ProcessLookupError):
                    os.kill(old_pid, 0)
                os.write(master, b'unsent draft\r')
                wait_for(lambda: ['SEND', 'unsent draft'] in events())
                os.write(master, b'\x04')
                # Darwin's terminal-mode restore waits for the PTY output to drain.
                wait_for(lambda: proc.poll() is not None)
                self.assertEqual(proc.wait(timeout=5), 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(new_pid, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                for event in events():
                    if event[0] == 'open':
                        try:
                            os.kill(event[2], signal.SIGTERM)
                        except ProcessLookupError:
                            pass


if __name__ == '__main__':
    unittest.main()
