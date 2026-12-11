"""Drive the chat interface over a pseudo-terminal against the debug mock backend (no model is loaded)."""
import fcntl
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
import unittest

BUILD = Path(__file__).resolve().parents[1] / 'build'
UI, MOCK = BUILD / 'chat-ui', BUILD / 'debug/mock-session'


class Chat:
    """One interface process on its own terminal. `screen` holds the bytes drawn since the last mark()."""

    def __init__(self, test, rows=30, columns=100):
        self.test, self.screen, self.size = test, bytearray(), (rows, columns)
        self.workspace = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.chat-ui-')
        test.addCleanup(self.workspace.cleanup)
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', rows, columns, 0, 0))
        self.proc = subprocess.Popen([UI, MOCK, 'mock', self.workspace.name, 'Mock model', 'mock', 'mock'],
                                     stdin=slave, stdout=slave, stderr=slave,
                                     env={**os.environ, 'TERM': 'xterm-256color', 'LC_ALL': 'en_US.UTF-8'})
        os.close(slave)
        test.addCleanup(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        os.close(self.master)

    def pump(self, seconds=.05):
        if select.select([self.master], [], [], seconds)[0]:
            try:
                self.screen.extend(os.read(self.master, 16384))
            except OSError:
                pass

    def wait(self, check, timeout=8):
        """Run until check() holds. A string argument means: that text was drawn since the last mark()."""
        test = (lambda: check.encode() in self.screen) if isinstance(check, str) else check
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if test():
                return
            self.pump()
        if not test():
            self.test.fail(f'did not reach {check!r}; terminal={bytes(self.screen[-600:])!r}')

    def send(self, data):
        os.write(self.master, data.encode() if isinstance(data, str) else data)

    def mark(self):
        self.screen.clear()

    def repaint(self):
        """curses draws only changed cells, so resize by one column to see the whole screen again."""
        rows, columns = self.size
        self.size = (rows, columns + 1 if columns < 120 else columns - 1)
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack('HHHH', *self.size, 0, 0))
        os.kill(self.proc.pid, signal.SIGWINCH)

    def fresh(self):
        self.mark()
        self.repaint()
        self.pump(.3)
        return bytes(self.screen)

    def shows(self, text, timeout=8, absent=None):
        """Wait until a full repaint contains text, and not absent."""
        self.wait(lambda: text.encode() in (screen := self.fresh()) and not (absent and absent.encode() in screen), timeout)

    def ready(self):
        self.wait('Context 0 / 8192')  # drawn once the backend reported its settings


class SettingsDuringReply(unittest.TestCase):
    def test_interface_settings_apply_at_once_and_model_settings_wait_for_the_reply(self):
        chat = Chat(self)
        chat.ready()
        chat.send('long\r')
        chat.wait('You said')
        # Interface settings take effect while the reply is still streaming.
        chat.mark()
        chat.send('/theme light\r')
        chat.wait('Interface')
        chat.shows('Light')
        chat.send('\x1b')
        chat.send('/mouse off\r')
        chat.shows('Off')
        chat.send('\x1b')
        # A model setting is queued, shown as such, and applied after the reply.
        chat.send('/effort high\r')
        chat.shows('high · queued')
        chat.shows('high', absent='queued', timeout=15)
        chat.send('\x1b')
        chat.shows('Write a message')
        chat.mark()
        chat.send('\x04')
        chat.wait(lambda: chat.proc.poll() is not None)


class StoppingAReply(unittest.TestCase):
    def stopped_chat(self, key):
        chat = Chat(self)
        chat.ready()
        chat.send('long\r')
        chat.wait('five')  # words are drawn one at a time
        chat.send(key)
        chat.wait('Stopped.')
        return chat

    def check_stop_keeps_history_and_session(self, key):
        chat = self.stopped_chat(key)
        time.sleep(.5)  # nothing more of the reply arrives
        screen = chat.fresh()
        self.assertIn(b'one two three', screen)
        self.assertNotIn(b'forty', screen)
        self.assertNotIn(b'Request cancelled', screen)
        # Still in the chat, in the same session: the next message is answered and the old text is kept.
        chat.send('hello\r')
        chat.shows('You said: hello')
        self.assertIn(b'one two three', chat.fresh())

    def test_escape_stops_the_reply_and_stays_in_the_chat(self):
        self.check_stop_keeps_history_and_session('\x1b')

    def test_first_ctrl_c_stops_the_reply_and_stays_in_the_chat(self):
        self.check_stop_keeps_history_and_session('\x03')

    def test_second_ctrl_c_at_rest_exits(self):
        chat = self.stopped_chat('\x03')
        chat.shows('Write a message')
        chat.send('\x03')
        chat.wait(lambda: chat.proc.poll() is not None)
        self.assertEqual(chat.proc.wait(timeout=5), 0)

    def test_stopping_a_confirmation_declines_it_and_ends_the_turn(self):
        chat = Chat(self)
        chat.ready()
        chat.send('confirm\r')
        chat.wait('Allow this action?')
        chat.send('\x1b')
        chat.wait('Stopped.')
        self.assertIn(b'Declined', chat.fresh())
        chat.send('hello\r')
        chat.shows('You said: hello')


class WorkspacePath(unittest.TestCase):
    def test_header_shows_the_workspace_with_a_tilde_and_cuts_the_left_when_narrow(self):
        chat = Chat(self)
        chat.ready()
        folder = Path(chat.workspace.name).resolve()
        chat.shows(f'~/{folder.relative_to(Path.home())}' if folder.is_relative_to(Path.home()) else str(folder))
        narrow = Chat(self, columns=60)
        narrow.ready()
        narrow.shows('…')
        screen = narrow.fresh()
        self.assertIn(Path(narrow.workspace.name).name.encode(), screen)  # the end of the path survives
        self.assertNotIn(b'~/', screen)  # the start does not


if __name__ == '__main__':
    unittest.main()
