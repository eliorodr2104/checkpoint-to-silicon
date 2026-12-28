"""Drive the chat interface over a pseudo-terminal against the debug mock backend (no model is loaded)."""
import fcntl
import os
from pathlib import Path
import pty
import select
import struct
import subprocess
import re
import shutil
import signal
import sys
import tempfile
import termios
import time
import unicodedata
import unittest
import codecs

BUILD = Path(__file__).resolve().parents[1] / 'build'
UI, MOCK = BUILD / 'chat-ui', BUILD / 'debug/mock-session'


def setUpModule():
    if not MOCK.is_file():  # or every test waits in vain for its backend
        raise FileNotFoundError(f'{MOCK} is not built. Run make test-chat.')


class Screen:
    """The part of a terminal that curses uses on xterm-256color: enough to read the rows back as text."""
    CSI = re.compile(rb'\x1b\[([?<=>0-9;:]*)([@-~])')

    def __init__(self, rows, columns):
        self.rows, self.columns, self.y, self.x, self.pending = rows, columns, 0, 0, b''
        self.region, self.saved = (0, rows - 1), (0, 0)
        self.cells = [[' '] * columns for _ in range(rows)]
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self.last = ' '

    def lines(self):
        return [''.join(line).rstrip() for line in self.cells]

    def put(self, char):
        if unicodedata.east_asian_width(char) in 'WF':
            width = 2
        else:
            width = 0 if unicodedata.combining(char) else 1
        if not width:
            return
        if self.x + width > self.columns:
            self.x, self.y = 0, min(self.y + 1, self.rows - 1)
        self.cells[self.y][self.x] = char
        if width == 2 and self.x + 1 < self.columns:
            self.cells[self.y][self.x + 1] = ''
        self.x, self.last = min(self.x + width, self.columns - 1) if self.x + width >= self.columns else self.x + width, char
        if self.x >= self.columns:
            self.x = self.columns - 1

    def feed(self, data):
        data = self.pending + data
        self.pending, i = b'', 0
        while i < len(data):
            byte = data[i:i + 1]
            if byte == b'\x1b':
                m = self.CSI.match(data, i)
                if m:
                    self.csi(m.group(1).decode(), m.group(2).decode())
                    i = m.end()
                    continue
                if i + 1 >= len(data) or (data[i + 1:i + 2] in b'([)' and i + 2 >= len(data)) or data[i + 1:i + 2] == b'[':
                    self.pending = data[i:]
                    return
                code = data[i + 1:i + 2]
                if code == b'7': self.saved = (self.y, self.x)
                if code == b'8': self.y, self.x = self.saved
                i += 3 if code in b'()' else 2  # charset selection, keypad mode, save and restore cursor
                continue
            i += 1
            if byte == b'\r':
                self.x = 0
            elif byte == b'\n':
                if self.y == self.region[1]:  # a line feed on the last row of the region scrolls it
                    del self.cells[self.region[0]]
                    self.cells.insert(self.region[1], [' '] * self.columns)
                else:
                    self.y = min(self.y + 1, self.rows - 1)
            elif byte == b'\x08':
                self.x = max(self.x - 1, 0)
            elif byte == b'\t':
                self.x = min((self.x // 8 + 1) * 8, self.columns - 1)
            elif byte[0] >= 32:
                for char in self.decoder.decode(byte):
                    self.put(char)

    def csi(self, args, final):
        n = [int(v) if v.isdigit() else 0 for v in args.lstrip('?').split(';')] if args else [0]
        first = n[0] or 1
        row = self.cells[self.y]
        if final == 'r':
            self.region = (first - 1, (n[1] if len(n) > 1 and n[1] else self.rows) - 1)
            return
        if args[:1] in ('?', '<', '=', '>') or final in 'mhlnqcu':  # modes, replies, the keyboard protocol
            return
        if final in 'Hf':
            self.y = min((n[0] or 1) - 1, self.rows - 1)
            self.x = min(((n[1] if len(n) > 1 else 0) or 1) - 1, self.columns - 1)
        elif final == 'A': self.y = max(self.y - first, 0)
        elif final == 'B': self.y = min(self.y + first, self.rows - 1)
        elif final == 'C': self.x = min(self.x + first, self.columns - 1)
        elif final == 'D': self.x = max(self.x - first, 0)
        elif final == 'G': self.x = min(first - 1, self.columns - 1)
        elif final == 'd': self.y = min(first - 1, self.rows - 1)
        elif final == 'K':
            lo, hi = {0: (self.x, self.columns), 1: (0, self.x + 1), 2: (0, self.columns)}[n[0]]
            row[lo:hi] = [' '] * (hi - lo)
        elif final == 'J':
            if n[0] in (0, 2):
                for y in range(self.y if n[0] == 0 else 0, self.rows):
                    self.cells[y] = [' '] * self.columns if y != self.y or n[0] == 2 else self.cells[y][:self.x] + [' '] * (self.columns - self.x)
        elif final == 'X': row[self.x:self.x + first] = [' '] * min(first, self.columns - self.x)
        elif final == 'P': del row[self.x:self.x + first]; row.extend([' '] * (self.columns - len(row)))
        elif final == '@': row[self.x:self.x] = [' '] * first; del row[self.columns:]
        elif final == 'b':
            for _ in range(first): self.put(self.last)
        elif final in 'LMST':
            top, bottom = (self.y, self.region[1]) if final in 'LM' else self.region
            for _ in range(first):
                if final in 'MS': del self.cells[top]; self.cells.insert(bottom, [' '] * self.columns)
                else: del self.cells[bottom]; self.cells.insert(top, [' '] * self.columns)


class Chat:
    """One interface process on its own terminal. `screen` holds the bytes drawn since the last mark()."""

    def __init__(self, test, rows=30, columns=100, path=None, env=None, kitty=False, backend=(MOCK, 'mock'),
                 models=('Mock model', 'mock', 'mock')):
        """kitty: answer the keyboard query as a terminal with the kitty keyboard protocol; otherwise as one without.
        backend: the interpreter and the session script the interface starts.
        models: the name, decoder and folder of each model it offers."""
        self.test, self.screen, self.kitty, self.queried = test, bytearray(), kitty, False
        self.display = Screen(rows, columns)
        self.workspace = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.chat-ui-')
        test.addCleanup(self.workspace.cleanup)
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', rows, columns, 0, 0))
        self.proc = subprocess.Popen([UI, *backend, self.workspace.name, *models],
                                     stdin=slave, stdout=slave, stderr=slave,
                                     env={**os.environ, 'TERM': 'xterm-256color', 'LC_ALL': 'en_US.UTF-8',
                                          **({'PATH': path} if path else {}), **(env or {})})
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
                data = os.read(self.master, 16384)
            except OSError:
                return
            self.screen.extend(data)
            self.display.feed(data)
            if not self.queried and b'\x1b[?u\x1b[c' in self.screen:  # answer like a terminal: flags, then attributes
                self.queried = True
                self.send((b'\x1b[?0u' if self.kitty else b'') + b'\x1b[?62;22c')

    def rows(self):
        """The screen as a list of text lines."""
        self.pump(.05)
        return self.display.lines()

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

    def resize(self, rows, columns):
        """Change the terminal size. The interface repaints the whole screen after a resize."""
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack('HHHH', rows, columns, 0, 0))
        self.pump(.1)
        self.display = Screen(rows, columns)
        os.kill(self.proc.pid, signal.SIGWINCH)

    def escape(self):
        """A lone Escape. Sent with a character right behind it, it would be read as Alt with that character."""
        self.send('\x1b')
        time.sleep(.1)

    def text(self):
        return '\n'.join(self.rows())

    def shows(self, text, timeout=8, absent=None):
        """Wait until the screen shows text, and not absent."""
        self.wait(lambda: text in self.text() and not (absent and absent in self.text()), timeout)

    def idle(self):
        """Wait until the reply that is running has ended: the status line says Ready."""
        self.wait(lambda: ' ✓ Ready' in self.status_line())

    def box(self):
        """Index of the top border of the composer box: the last row that is a whole rounded edge."""
        rows = self.rows()
        tops = [i for i, line in enumerate(rows) if line.startswith(' ╭─') and line.endswith('╮')]
        return tops[-1] if tops else None

    def status_line(self):
        """The row above the composer box."""
        top = self.box()
        return self.rows()[top - 1] if top else ''

    def ready(self):
        self.wait(lambda: 'ctx 0/8192' in self.text())  # drawn once the backend reported its settings


def scripted_chat(test, script, interpreter='/bin/sh', **options):
    """A chat whose backend is this script instead of the mock."""
    folder = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.chat-ui-')
    test.addCleanup(folder.cleanup)
    file = Path(folder.name) / 'session'
    file.write_text(script)
    return Chat(test, backend=(interpreter, file), **options)


# The start of a scripted backend in Python.
SESSION = '''
import sys, time
from pathlib import Path
def send(verb, text=''):
    print(verb, text.encode().hex(), sep='\\t', flush=True)
def start(commands=''):
    send('READY', 'Scripted')
    send('SETTINGS', f'effort low low,high\\nram {4 << 30} 16\\ncontext 8192 8192\\noutput 100')
    send('CONTEXT', '0 8192')
    if commands:
        send('COMMANDS', commands)
'''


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
        chat.escape()
        chat.send('/mouse off\r')
        chat.shows('Off')
        chat.escape()
        # A model setting is queued, shown as such, and applied after the reply.
        chat.send('/effort high\r')
        chat.shows('high · queued')
        chat.shows('high', absent='queued', timeout=15)
        chat.escape()
        chat.shows('Write a message')
        chat.mark()
        chat.send('\x04')
        chat.wait(lambda: chat.proc.poll() is not None)

    def test_the_seconds_count_from_the_change(self):
        chat = scripted_chat(self, SESSION + '''
start()
for line in sys.stdin:
    if line.startswith('SET'):
        time.sleep(.5)
        start()
        send('DONE')
''', sys.executable)
        chat.ready()
        chat.send('/effort high\r')
        chat.wait(lambda: re.search(r'Applying settings… 0s', chat.status_line()))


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
        chat.shows('one two three')
        time.sleep(.5)  # nothing more of the reply arrives
        screen = chat.text()
        self.assertNotIn('forty', screen)
        self.assertNotIn('Request cancelled', screen)
        # Still in the chat, in the same session: the next message is answered and the old text is kept.
        chat.send('hello\r')
        chat.shows('You said: hello')
        self.assertIn('one two three', chat.text())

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

    def test_ctrl_c_at_rest_clears_a_draft_before_it_exits(self):
        chat = Chat(self)
        chat.ready()
        chat.send('a long draft')
        chat.shows('› a long draft')
        chat.send('\x03')
        chat.shows('Write a message')
        chat.send('\x19')  # Ctrl-Y brings it back
        chat.shows('› a long draft')
        chat.send('\x03\x03')
        chat.wait(lambda: chat.proc.poll() is not None)

    def test_stopping_a_confirmation_declines_it_and_ends_the_turn(self):
        chat = Chat(self)
        chat.ready()
        chat.send('confirm\r')
        chat.wait('Allow write?')
        chat.escape()
        chat.wait('Stopped.')
        chat.shows('Declined')
        chat.send('hello\r')
        chat.shows('You said: hello')


class DecliningAWrite(unittest.TestCase):
    def test_a_declined_call_keeps_its_preview_and_the_session(self):
        chat = Chat(self)
        chat.ready()
        chat.send('confirm\r')
        chat.shows('Allow write?')
        chat.send('n')
        chat.shows('Declined')  # the reply goes on after the refusal
        chat.idle()
        self.assertRegex(chat.text(), r'▸ [^ ] write  notes\.md +declined\n')
        chat.send('\x0f')  # Ctrl-O: the preview, then what the tool returned on a line of its own
        chat.shows('Write declined.')
        rows = chat.rows()
        self.assertEqual(rows.index(' │   │ Write declined.'), rows.index(' │   │ +hello') + 1)
        chat.send('hello\r')
        chat.shows('You said: hello')
        self.assertNotIn('backend response', chat.text())


class NewConversation(unittest.TestCase):
    def backend(self, chat):
        """The process id of the running backend."""
        return subprocess.run(['pgrep', '-P', str(chat.proc.pid)], capture_output=True, text=True).stdout.split()

    def test_an_idle_backend_stays_with_its_settings(self):
        chat = Chat(self)
        chat.ready()
        pid = self.backend(chat)
        chat.send('/ram 6\r')
        chat.wait(lambda: '/6.0G' in chat.status_line())
        chat.escape()
        chat.send('hello\r')
        chat.shows('You said: hello')
        chat.idle()
        self.assertRegex(chat.status_line(), r'Ready · 16.0 tok/s .* ctx [1-9]')
        chat.send('draft\x10new\r')  # from the palette, which keeps what the prompt holds
        chat.shows('New conversation.', absent='You said')
        chat.wait(lambda: re.search(r'✓ Ready +RAM \d\.\d/6\.0G .*ctx 0/8192$', chat.status_line()))  # no old speed
        self.assertEqual((len(pid), self.backend(chat)), (1, pid))
        self.assertIn('│ › draft', chat.text())
        chat.send('\x15again\r')
        chat.shows('You said: again')

    def test_a_busy_backend_gives_way_to_a_new_one(self):
        chat = Chat(self)
        chat.ready()
        pid = self.backend(chat)
        chat.send('long\r')
        chat.shows('You said')
        chat.send('/new\r')
        chat.shows('New conversation.', absent='You said')
        chat.ready()
        self.assertNotEqual(self.backend(chat), pid)


class StoppedBackend(unittest.TestCase):
    def test_the_notice_says_why(self):
        for script, reason in (('echo Traceback >&2; echo "ModuleNotFoundError: No module named x" >&2; exit 1',
                                'ModuleNotFoundError: No module named x'), ('kill -9 $$', 'Killed: 9'),
                               ('exec >&-; sleep .3; echo late >&2; exit 1', 'late')):  # its output ends first
            with self.subTest(script=script):
                chat = scripted_chat(self, script)
                chat.shows('Backend stopped with an error. Use /reset to open a new session.')
                self.assertIn(f' │ {reason}', chat.rows())
                self.assertNotIn('Traceback', chat.text())
                self.assertIn('Disconnected', chat.status_line())

    def test_it_has_ended_when_its_decoder_has(self):
        # A decoder needs a moment to give its memory back, and the next session counts on it. This one has little
        # memory, in many pieces.
        decoder = ('import mmap, time\n'
                   'pieces = [mmap.mmap(-1, 16384, prot=1 + i % 2 * 2) for i in range(300000)]\n'
                   'print(flush=True); time.sleep(60)')
        chat = scripted_chat(self, SESSION + f'''
import subprocess
decoder = subprocess.Popen([sys.executable, '-c', {decoder!r}], stdout=subprocess.PIPE)
decoder.stdout.readline()
start()
send('NOTICE', f'decoder {{decoder.pid}}.')
sys.stdin.readline()
''', sys.executable)
        chat.shows('decoder ')
        pid = int(re.search(r'decoder (\d+)\.', chat.text())[1])
        chat.send('\x04')
        chat.wait(lambda: chat.proc.poll() is not None)
        self.assertRaises(ProcessLookupError, os.kill, pid, 0)

    def test_a_protocol_error_says_what_to_do(self):
        chat = scripted_chat(self, 'echo nonsense; sleep 5')
        chat.shows('Invalid or incomplete backend response. Use /reset to open a new session.')
        chat.wait(lambda: 'Disconnected' in chat.status_line())


class WorkspacePath(unittest.TestCase):
    MODE = ' · file tools (mock)'

    def header(self, columns, **options):
        chat = Chat(self, columns=columns, **options)
        chat.ready()
        folder = Path(chat.workspace.name).resolve()
        path = f'~/{folder.relative_to(Path.home())}' if folder.is_relative_to(Path.home()) else str(folder)
        return chat.rows()[0], path

    def test_the_mode_never_takes_the_place_of_a_part_of_the_path(self):
        path = len(self.header(200)[1])  # every test workspace has a name of the same length
        first, last = len(' C2Si  '), 1  # the path's column, and the last column, which stays free
        for columns in (first + path + last, first + path + len(self.MODE) + last - 1):
            with self.subTest(columns=columns):
                row, shown = self.header(columns)
                self.assertEqual(row, f' C2Si  {shown}')
        for columns in (first + path + len(self.MODE) + last, 200):
            with self.subTest(columns=columns):
                row, shown = self.header(columns)
                self.assertEqual(row, f' C2Si  {shown}{self.MODE}')

    def test_a_path_wider_than_the_screen_keeps_its_end(self):
        row, shown = self.header(60)
        self.assertTrue(row.startswith(' C2Si  …'), row)
        self.assertTrue(shown.endswith(row[len(' C2Si  …'):]), row)
        self.assertEqual(len(row), 59)


class GrowingComposer(unittest.TestCase):
    """Rows of the composer box on a 30 x 60 screen: the text is 51 cells wide, the box ends on the last row."""

    def composer(self, chat):
        """The box's top border and the text rows inside it, without the borders."""
        top = chat.box()
        rows = chat.rows()
        return (top, [r[2:-1].rstrip() for r in rows[top + 1:-1]]) if top else (None, [])

    def wait_for_rows(self, chat, count):
        chat.wait(lambda: len(self.composer(chat)[1]) == count)

    def test_it_grows_with_the_text_and_shrinks_when_text_is_deleted(self):
        chat = Chat(self, columns=60)
        chat.ready()
        self.assertEqual(self.composer(chat)[1], [' › Write a message…   / commands · Ctrl-P palette'])
        chat.send('x' * 130)
        self.wait_for_rows(chat, 3)
        divider, rows = self.composer(chat)
        self.assertEqual((divider, [r[:3] for r in rows]), (25, [' › ', '   ', '   ']))
        chat.send('\x7f' * 100)
        self.wait_for_rows(chat, 1)
        self.assertEqual(self.composer(chat)[0], 27)

    def test_it_stops_at_half_the_screen_and_scrolls_inside(self):
        chat = Chat(self, columns=60)
        chat.ready()
        chat.send('line one ' + 'y' * 51 * 19 + ' last')  # 21 rows of text for room for 13
        chat.wait(lambda: self.composer(chat)[1][-1:] and self.composer(chat)[1][-1].rstrip().endswith('last'))
        divider, rows = self.composer(chat)
        self.assertEqual((divider, len(rows)), (15, 13))
        self.assertTrue(rows[0].rstrip().endswith('↑'), rows[0])  # the start is scrolled out, the cursor is at the end
        self.assertTrue(rows[-1].rstrip().endswith('last'))
        chat.send('\x1bOA' * 20)  # up to the first row
        chat.wait(lambda: 'line one' in ''.join(self.composer(chat)[1]))
        self.assertTrue(self.composer(chat)[1][-1].rstrip().endswith('↓'))
        self.assertEqual(len(self.composer(chat)[1]), 13)

    def test_ctrl_j_and_backslash_enter_start_a_new_line_and_enter_sends_it(self):
        chat = Chat(self, columns=60)
        chat.ready()
        chat.send('first\nsecond\\\rthird')
        self.wait_for_rows(chat, 3)
        self.assertEqual([r[3:] for r in self.composer(chat)[1]], ['first', 'second', 'third'])
        chat.send('\r')
        chat.wait(lambda: any('You said: first second third' in r.replace('\n', ' ') or 'You said' in r for r in chat.rows()))
        self.wait_for_rows(chat, 1)


class EditingShortcuts(unittest.TestCase):
    def edit(self, *keys):
        """Types the keys on an empty composer and returns its first row once the screen has caught up."""
        chat = Chat(self)
        chat.ready()
        for key in keys:
            chat.send(key)
            time.sleep(.08)  # a lone Escape is only Escape once curses has waited for the rest of a sequence
        chat.send('\x1b[1;5C\x1b[1;5D')  # a marker the screen shows only when every key above was read
        time.sleep(.2)
        rows = [r for r in chat.rows() if r.startswith(' │ › ')]
        return rows[-1][5:-1].rstrip() if rows else ''

    def test_line_and_word_movement(self):
        self.assertEqual(self.edit('hello world', '\x01', 'X'), 'Xhello world')       # Ctrl-A
        self.assertEqual(self.edit('hello world', '\x01', '\x05', 'X'), 'hello worldX')  # Ctrl-E
        self.assertEqual(self.edit('one two', '\x1bb', 'X'), 'one Xtwo')              # Alt-b
        self.assertEqual(self.edit('one two', '\x1b[1;3D', 'X'), 'one Xtwo')          # Alt-Left
        self.assertEqual(self.edit('one two', '\x1b[1;5D\x1b[1;5D', '\x1b[1;5C', 'X'), 'oneX two')  # Ctrl-Left/Right
        self.assertEqual(self.edit('one two', '\x01', '\x1bf', 'X'), 'oneX two')     # Alt-f
        self.assertEqual(self.edit('one two', '\x1b[1;9D', 'X'), 'Xone two')         # Cmd-Left
        self.assertEqual(self.edit('ab', '\x02', 'X'), 'aXb')                         # Ctrl-B

    def test_kill_yank_and_delete(self):
        self.assertEqual(self.edit('abc def', '\x1bb', '\x15'), 'def')                # Ctrl-U to the line start
        self.assertEqual(self.edit('abc def', '\x01', '\x1bf', '\x0b'), 'abc')       # Ctrl-K to the line end
        self.assertEqual(self.edit('abc def', '\x17'), 'abc')                         # Ctrl-W the word before
        self.assertEqual(self.edit('abc def', '\x1b\x7f'), 'abc')                     # Alt-Backspace
        self.assertEqual(self.edit('abc def', '\x01', '\x1bd'), ' def')              # Alt-d the word after
        self.assertEqual(self.edit('abc def', '\x17', '\x19\x19'), 'abc defdef')     # Ctrl-Y puts it back
        self.assertEqual(self.edit('ab', '\x01', '\x04'), 'b')                       # Ctrl-D deletes a character

    def test_select_all_is_replaced_by_the_next_character_or_removed_by_delete(self):
        self.assertEqual(self.edit('some text', '\x01', '\x01', 'X'), 'X')            # Ctrl-A twice: start, then all
        self.assertEqual(self.edit('some text', '\x01', 'X'), 'Xsome text')            # once: the start of the line
        self.assertEqual(self.edit('some text', '\x1ba', 'X'), 'X')                    # Alt-A
        self.assertEqual(self.edit('some text', '\x1b[97;9u', 'X'), 'X')               # Cmd-A as a CSI u key
        self.assertTrue(self.edit('some text', '\x1ba', '\x7f').startswith('Write a message'))  # emptied
        self.assertEqual(self.edit('some text', '\x1ba', '\x1bOD', 'X'), 'Xsome text')  # Left ends the selection at its start

    def test_escape_ends_a_selection_without_stopping_anything(self):
        self.assertEqual(self.edit('some text', '\x01', '\x01', '\x1b', 'X'), 'Xsome text')
        self.assertEqual(self.edit('some text', '\x01', '\x01', 'X', '\x19'), 'Xsome text')  # Ctrl-Y brings it back

    def test_help_documents_the_keys_that_arrive_and_no_function_keys(self):
        chat = Chat(self, rows=60)
        chat.ready()
        chat.send('\x07')  # Ctrl-G
        chat.shows('Ctrl-A Ctrl-A')
        text = chat.text()
        chat.send('\x1b[6~' * 3)  # the help scrolls: read the rest
        chat.shows('File tools')
        text += chat.text()
        self.assertNotIn('Cmd-A', text)
        self.assertFalse(re.search(r'\bF[1-9]\b', text), text)
        for key in ('Ctrl-P', 'Ctrl-S, /settings', 'Ctrl-G, /help'):
            self.assertIn(key, text)

    def test_alt_enter_starts_a_new_line_and_ctrl_d_quits_only_when_empty(self):
        chat = Chat(self)
        chat.ready()
        chat.send('a')
        chat.send('\x1b\r')
        chat.send('b')
        chat.wait(lambda: any(r.startswith(' │   b') for r in chat.rows()))
        chat.send('\x04')
        time.sleep(.2)
        self.assertIsNone(chat.proc.poll())  # text before the cursor: Ctrl-D deletes nothing and does not quit
        chat.send('\x7f\x7f\x7f\x04')
        chat.wait(lambda: chat.proc.poll() is not None)


class Conveniences(unittest.TestCase):
    def test_up_and_down_recall_sent_prompts_and_bring_back_the_draft(self):
        chat = Chat(self, columns=60)
        chat.ready()
        for prompt in ('first', 'second'):
            chat.send(prompt + '\r')
            chat.shows('You said: ' + prompt)
            chat.idle()
        chat.send('draft')
        chat.send('\x1bOA')
        chat.shows('› second')
        chat.send('\x1bOA')
        chat.shows('› first')
        chat.send('\x1bOA')  # already the oldest
        chat.send('\x1bOB')
        chat.shows('› second')
        chat.send('\x1bOB')
        chat.shows('› draft')

    def test_copy_puts_the_last_answer_on_the_clipboard(self):
        bin_dir = Path(tempfile.mkdtemp(dir=Path(__file__).resolve().parent, prefix='.chat-bin-'))
        self.addCleanup(shutil.rmtree, bin_dir)
        pbcopy = bin_dir / 'pbcopy'
        pbcopy.write_text(f'#!/bin/sh\ncat > "{bin_dir}/clipboard"\n')
        pbcopy.chmod(0o755)
        chat = Chat(self, path=f'{bin_dir}:{os.environ["PATH"]}')
        chat.ready()
        chat.send('/copy\r')
        chat.shows('There is no answer to copy yet.')
        chat.send('hello\r')
        chat.shows('You said: hello')
        chat.idle()
        chat.send('/copy\r')
        chat.shows('Copied the last answer.')
        self.assertEqual((bin_dir / 'clipboard').read_text(), 'You said: hello')
        chat.send('long\r')
        chat.wait(lambda: 'Thinking' in chat.status_line())
        chat.escape()  # a reply stopped before its first word is not the last answer
        chat.shows('Stopped.')
        (bin_dir / 'clipboard').unlink()
        chat.send('/copy\r')
        chat.wait(lambda: chat.text().count('Copied the last answer.') == 2)
        self.assertEqual((bin_dir / 'clipboard').read_text(), 'You said: hello')

    def test_the_status_line_shows_a_spinner_and_the_seconds_while_a_reply_runs(self):
        chat = Chat(self)
        chat.ready()
        chat.send('long\r')
        chat.wait(lambda: re.search(r'^ Mock model  [⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] .*\d+s', chat.status_line()))
        chat.escape()
        chat.idle()


class ToolCalls(unittest.TestCase):
    """Tool calls belong to the answer that made them: one line each, under the turn's gutter."""

    def test_calls_are_drawn_inside_the_answer_and_the_turn_reads_as_one_unit(self):
        chat = Chat(self, rows=40)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write?')
        rows = chat.rows()
        waiting = next(r for r in rows if '? write' in r)
        self.assertRegex(waiting, r'^ │ ▾ \? write  notes\.md +waiting for you$')
        self.assertIn(' │   │ +hello', rows)  # the preview of a call waiting for approval is always open
        chat.send('y')
        chat.wait(lambda: 'Processing prompt' in chat.status_line())  # the model reads the result
        chat.shows('Fixed the typo in notes.md.')
        chat.idle()
        rows = chat.rows()
        start = rows.index(' ╭ ● Mock model')
        end = next(i for i in range(start, len(rows)) if rows[i].startswith(' ╰'))
        turn = rows[start + 1:end]
        self.assertTrue(all(r.startswith(' │ ') for r in turn), turn)  # one gutter from the header to the end
        order = [next(i for i, r in enumerate(turn) if text in r)
                 for text in ('I will look', ' ls  .', ' read  src', ' edit  src', ' write  notes', 'Fixed the typo', 'tok/s')]
        self.assertEqual(order, sorted(order))
        self.assertRegex(turn[order[1]], r'^ │ ▸ ✓ ls  \. +\d+\.\ds$')
        self.assertRegex(turn[order[3]], r'^ │ ▸ ✗ edit  src/main\.c +\d+\.\ds$')
        self.assertNotIn('Tool', [r.strip() for r in rows])  # no separate tool message
        self.assertNotIn('line 1 of src/main.c', chat.text())  # output is folded

    def test_ctrl_o_unfolds_the_output_and_cuts_a_long_one(self):
        chat = Chat(self, rows=50)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write?')
        chat.send('y')
        chat.idle()
        chat.send('\x0f')
        chat.shows('line 11 of src/main.c')
        text = chat.text()
        self.assertIn(' │ ▾ ✓ read', text)
        self.assertIn(' │   │ README.md', text)
        self.assertNotIn('line 12 of src/main.c', text)
        self.assertIn('… 19 more lines', text)
        chat.send('\x0f')
        chat.wait(lambda: 'line 1 of src/main.c' not in chat.text())

    def test_a_question_closes_the_popup_over_it(self):
        chat = Chat(self)
        chat.ready()
        chat.send('tools\r')
        chat.shows('I will look')
        chat.send('\x10')
        chat.shows('Commands and keys')
        chat.shows('Allow write?', absent='Commands and keys')
        chat.send('y')
        chat.shows('Fixed the typo')


class StatusArea(unittest.TestCase):
    def test_the_status_line_shows_state_resources_and_speed(self):
        chat = Chat(self)
        chat.ready()
        line = chat.status_line()
        self.assertRegex(line, r'^ Mock model  ✓ Ready +RAM \d+\.\d/4\.0G  CPU \d+%  (GPU \d+%  )?ctx 0/8192$')
        chat.send('long\r')
        chat.wait(lambda: re.search(r'Responding \d+s · 1\d\.\d tok/s', chat.status_line()))  # live, from STATUS
        chat.idle()
        self.assertIn('Ready · 16.0 tok/s', chat.status_line())  # the last reply

    MACHINE = ['RAM budget', 'Backend RAM', 'System RAM', 'Swap', 'CPU', 'GPU', 'SME', 'Tools']

    def popup(self, chat):
        """The rows of the status popup as {label: value}."""
        rows = [re.fullmatch(r'.*│ (\S.{12}) (\S.*?) *│.*', row) for row in chat.rows()]
        return {row[1].rstrip(): row[2] for row in rows if row}

    def test_the_status_popup_shows_what_is_known(self):
        chat = scripted_chat(self, 'sleep 9')  # a backend that is starting has reported nothing
        chat.shows('Starting session')
        chat.send('/status\r')
        chat.shows('╭─ Status')
        self.assertEqual(list(self.popup(chat)), ['Speed', *self.MACHINE[1:-1]])  # no RAM budget and no Tools
        chat = Chat(self)
        chat.ready()
        chat.send('/status\r')
        chat.shows('╭─ Status')
        shown = self.popup(chat)
        self.assertEqual(list(shown), ['Model', 'Context', 'Speed', *self.MACHINE])
        self.assertEqual(shown['Speed'], 'after a reply')
        self.assertNotRegex(' '.join(shown.values()), r'nan|n/d')
        chat.escape()
        chat.send('long\r')
        chat.wait(lambda: 'Responding' in chat.status_line() and 'tok/s' in chat.status_line())
        chat.send('/status\r')  # a reply that streams has one speed
        chat.wait(lambda: re.fullmatch(r'decode 1\d\.\d tok/s live', self.popup(chat).get('Speed', '')))
        chat.escape()
        chat.idle()
        chat.send('status\r')  # the mock reports every value for this prompt
        chat.idle()
        chat.send('/status\r')
        chat.shows('╭─ Status')
        shown = self.popup(chat)
        self.assertEqual(list(shown), ['Model', 'Context', 'Speed', 'First token', 'KV cache', 'Expert cache', 'SSD wait',
                                       *self.MACHINE])
        self.assertEqual([shown[label] for label in ('Speed', 'First token', 'KV cache', 'Expert cache', 'SSD wait')],
                         ['decode 16.0 tok/s · prefill 128.0 tok/s', 'after 1.2 s · 702 of 811 prompt tokens reused',
                          '1.0 GiB in RAM · 2.3 GiB on the SSD', '87% of expert reads from memory', '420 ms in the last reply'])
        self.assertIn('in use yes', shown['SME'])

    def test_the_status_line_shows_a_kv_cache_on_disk_where_there_is_room(self):
        chat = Chat(self, columns=140)
        chat.ready()
        self.assertNotIn('KV', chat.status_line())
        chat.send('status\r')
        chat.idle()
        self.assertRegex(chat.status_line(), r'RAM .*  KV 70% on SSD  ctx \d+/8192$')
        chat.resize(30, 60)
        chat.wait(lambda: re.search(r'✓ Ready · 16\.0 tok/s +RAM \S+  ctx \d+/8192$', chat.status_line()))

    def test_the_footnote_breaks_between_its_parts(self):
        chat = Chat(self, columns=90)
        chat.ready()
        chat.send('status\r')
        chat.idle()
        rows = chat.rows()
        at = rows.index(' │ Prefill 2 tok · 128.0 tok/s   Decode 3 tok · 16.0 tok/s   Reused 702 tok')
        self.assertEqual(rows[at + 1], ' │ First token 1.2 s')

    def test_leading_spaces_in_stats_do_not_hang(self):
        script = (
            'import sys\n'
            'def send(k, v=""): print(f"{k}\\t{v.encode().hex()}", flush=True)\n'
            'send("READY", "s")\n'
            'send("SETTINGS", "effort none none\\nram 4294967296 16\\ncontext 8192 8192\\noutput 4096")\n'
            'send("CONTEXT", "0 8192")\n'
            'for line in sys.stdin:\n'
            '    if line.startswith("QUIT\\t"): break\n'
            '    send("TEXT", "ok")\n'
            '    send("STATS", "   Prefill 2 tok   Decode 3 tok")\n'
            '    send("DONE")\n'
        )
        chat = scripted_chat(self, script, sys.executable)
        chat.ready()
        chat.send('go\r')
        chat.shows('Prefill 2 tok')
        chat.shows('Decode 3 tok')

    def test_delayed_bracketed_paste_never_approves_a_write(self):
        script = (
            'import sys\n'
            'def send(k, v=""): print(f"{k}\\t{v.encode().hex()}", flush=True)\n'
            'send("READY", "s")\n'
            'send("SETTINGS", "effort none none\\nram 4294967296 16\\ncontext 8192 8192\\noutput 4096")\n'
            'send("CONTEXT", "0 8192")\n'
            'for line in sys.stdin:\n'
            '    if line.startswith("QUIT\\t"): break\n'
            '    if line.startswith("SEND\\t"):\n'
            '        send("TOOL", "write\\ttest")\n'
            '        send("CONFIRM", "nonce-1\\n+hello")\n'
            '    elif line.startswith("YES\\t"):\n'
            '        send("TOOLOUT", "Wrote")\n'
            '        send("TOOLEND", "ok")\n'
            '        send("TEXT", "Saved")\n'
            '        send("DONE")\n'
            '    elif line.startswith("NO\\t"):\n'
            '        send("TOOLOUT", "Declined")\n'
            '        send("TOOLEND", "declined")\n'
            '        send("TEXT", "Declined")\n'
            '        send("DONE")\n'
        )
        chat = scripted_chat(self, script, sys.executable)
        chat.ready()
        chat.send('go\r')
        chat.shows('Allow write?')
        chat.send('\x1b[200~chunk ')
        time.sleep(0.55)
        chat.send('yes\r\x1b[201~')
        chat.shows('Allow write?', absent='Saved')
        chat.send('n')
        chat.shows('Declined', absent='Saved')

    def test_the_wheel_moves_the_popup_in_front(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/')
        chat.shows('Esc close')
        row = next(i for i, line in enumerate(chat.rows()) if '/model ' in line)
        chat.send('\x15\x07')  # empty the prompt, open the help
        chat.shows('╭─ Help')
        self.assertIn('Send the prompt.', chat.text())
        chat.send('\x1b[Ma!!')  # wheel down
        chat.wait(lambda: 'Send the prompt.' not in chat.text())
        chat.send('\x1b[M`!!')
        chat.shows('Send the prompt.')
        click = '\x1b[M{}' + '%' + chr(33 + row)
        chat.send(click.format(' ') + click.format('#'))  # press and release where /model was
        time.sleep(.3)  # longer than a double click
        chat.escape()
        chat.send('/')
        chat.shows('╭─ Commands')
        chat.send('\x1b[Ma!!x')  # the wheel, then a character that shows it was read
        chat.shows('│ › /x')
        self.assertNotIn('╭─ Models', chat.text())  # the click on the help is over


class Popups(unittest.TestCase):
    def test_commands_popup_is_framed_grouped_and_closes_with_escape(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/')
        chat.shows('Esc close')
        rows = chat.rows()
        top = next(i for i, r in enumerate(rows) if r.startswith(' ╭─ Commands'))
        self.assertRegex(rows[top + 1], r'^ │ › /new +New conversation +session [│┃]$')
        bottom = next(i for i in range(top, len(rows)) if rows[i].startswith(' ╰'))
        self.assertIn('Enter run', rows[bottom])
        self.assertEqual(bottom - top - 1, 8)  # at most 8 rows, then it scrolls
        self.assertIn('┃', ''.join(r[-1] for r in rows[top + 1:bottom]))  # the scroll position on the border
        self.assertEqual(rows[bottom + 1].strip(), '')  # a free row between the popup and the status line
        self.assertEqual(chat.box() - 1, bottom + 2)
        chat.send('\x1bOB')
        chat.wait(lambda: re.search(r'› /model ', chat.text()))
        chat.send('\x1bOB' * 9)
        chat.wait(lambda: any(re.search(r'› /settings +Model settings +model', r) for r in chat.rows()))
        chat.escape()
        chat.wait(lambda: 'Commands' not in chat.text())

    def test_the_selection_stays_in_a_list_that_gets_shorter(self):
        chat = scripted_chat(self, SESSION + '''
again = Path(__file__ + '.again')
start('' if again.exists() else 'last\\tThe last entry')
again.touch()
for line in sys.stdin:
    if line.startswith('NEW'):
        start()
        send('DONE')
''', sys.executable)
        chat.ready()
        chat.send('/\x1bOA')  # Up from the first entry: the last one
        chat.wait(lambda: re.search(r'› /last +The last entry', chat.text()))
        chat.send('\x10new\r')  # the next conversation has no such command
        chat.shows('New conversation.')
        chat.wait(lambda: re.search(r'› /new +New conversation', chat.text()))
        chat.send('\t')
        chat.wait(lambda: '│ › /new ' in chat.text())

    def test_help_and_settings_are_popups_over_the_chat(self):
        chat = Chat(self)
        chat.ready()
        chat.send('\x07')
        chat.shows('╭─ Help')
        self.assertIn('C2Si', chat.rows()[0])  # the chat stays behind it
        chat.escape()
        chat.wait(lambda: 'Help' not in chat.text())
        chat.send('\x13')
        chat.shows('╭─ Local model settings')
        self.assertRegex(chat.text(), r'│ › Reasoning effort +low')
        chat.escape()
        chat.wait(lambda: 'Local model settings' not in chat.text())
        chat.send('/interface\r')
        chat.shows("The terminal's own colors, or fixed ones")  # the themes there are


class Sizes(unittest.TestCase):
    def check_rows(self, chat, columns):
        for row in chat.rows():
            self.assertLessEqual(sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in row), columns, row)

    def test_sixty_columns_keep_every_part_usable(self):
        chat = Chat(self, rows=20, columns=60)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write?')
        rows = chat.rows()
        self.assertIn('Mock model', chat.status_line())
        self.assertIn('Esc stop', rows[-1])  # the keys of the question sit in the box's bottom border
        self.assertRegex(chat.status_line(), r'Waiting for you .*ctx')
        self.check_rows(chat, 60)

    def test_resize_to_a_short_screen_keeps_the_box_then_asks_to_resize(self):
        chat = Chat(self)
        chat.ready()
        chat.resize(9, 40)
        chat.wait(lambda: chat.rows()[-2].startswith(' │ › ') and chat.rows()[-1].startswith(' ╰'))
        self.assertIn('ctx', chat.status_line())
        chat.resize(7, 40)
        chat.shows('Resize terminal')
        chat.resize(30, 100)
        chat.wait(lambda: 'Ctrl-P palette' in chat.rows()[-2])


class Colors(unittest.TestCase):
    def test_no_color_draws_with_attributes_only(self):
        chat = Chat(self, env={'NO_COLOR': '1'})
        chat.ready()
        chat.send('/')
        chat.shows('Commands')
        chat.shows('Esc close')
        params = [p for sgr in re.findall(rb'\x1b\[([0-9;]*)m', bytes(chat.screen)) for p in sgr.split(b';')]
        self.assertFalse([p for p in params if p.startswith(b'3') and len(p) == 2], params)  # no foreground color
        self.assertIn(b'7', params)  # the selected row is reversed instead

    def test_the_default_theme_uses_the_terminal_palette_by_index(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/')
        chat.shows('Esc close')
        screen = bytes(chat.screen)
        self.assertNotIn(b'38;5;', screen)  # no fixed RGB: the terminal's own colors
        self.assertIn(b'\x1b[36m', screen)  # the accent is the palette's cyan
        self.assertIn(b'\x1b[90m', screen)  # muted text is bright black
        self.assertNotIn(b'\x1b[34m', screen)  # and nothing is blue

    def test_eight_color_terminals_drop_the_bright_colors(self):
        chat = Chat(self, env={'TERM': 'xterm'})
        chat.ready()
        self.assertNotIn(b'38;5;', bytes(chat.screen))
        self.assertNotIn(b'\x1b[90m', bytes(chat.screen))
        self.assertIn(b'\x1b[36m', bytes(chat.screen))

    def test_a_named_theme_uses_fixed_colors(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/theme dark\r')
        chat.mark()
        chat.send('/')
        chat.shows('Esc close')
        self.assertIn(b'38;5;', bytes(chat.screen))


class Palette(unittest.TestCase):
    def test_ctrl_p_finds_commands_and_keys_by_fuzzy_search(self):
        chat = Chat(self)
        chat.ready()
        chat.send('draft')
        chat.send('\x10')  # Ctrl-P
        chat.shows('Commands and keys')
        text = chat.text()
        self.assertRegex(text, r'Show or hide reasoning +/think +Ctrl-T')  # every entry names its shortcut
        chat.send('thm')  # letters in order, not next to each other
        chat.wait(lambda: re.search(r'› Theme: terminal, dark, light', chat.text()))
        chat.send('\r')
        chat.shows('╭─ Theme')  # /theme opens the theme choices
        chat.escape()
        chat.escape()
        chat.wait(lambda: '╭─ ' not in chat.text())  # no popup title left
        self.assertIn('│ › draft', chat.text())  # the palette leaves the prompt as it was
        chat.send('\x10')
        chat.shows('Commands and keys')
        chat.send('select')  # actions that are only keys are there too
        chat.wait(lambda: re.search(r'Select the whole prompt +Ctrl-A Ctrl-A', chat.text()))
        chat.send('\x15zzzz')
        chat.shows('Nothing matches')
        chat.escape()
        chat.wait(lambda: 'Commands and keys' not in chat.text())

    def test_the_palette_runs_an_action_and_closes(self):
        chat = Chat(self)
        chat.ready()
        chat.send('\x10help\r')
        chat.shows('╭─ Help')


class Cards(unittest.TestCase):
    def test_the_model_card_marks_the_model_in_use_without_words(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/model\r')
        chat.shows('╭─ Models')
        row = next(r for r in chat.rows() if 'Mock model ●' in r)
        self.assertNotIn('open', row)
        left, right = row.index('│'), row.rindex('│')
        self.assertLessEqual(abs(left - (99 - right)), 1, row)  # centered
        chat.escape()
        chat.wait(lambda: 'Models' not in chat.text())

    def test_a_tall_popup_keeps_its_maximum_height_and_scrolls(self):
        chat = Chat(self, rows=16, columns=80)
        chat.ready()
        chat.send('\x07')
        chat.shows('╭─ Help')
        rows = chat.rows()
        self.assertTrue(rows[1].startswith(' ╭─ Help') and rows[-2].startswith(' ╰'), rows)  # one row free above and below
        self.assertIn('┃', ''.join(rows))  # the scroll position
        chat.send('\x1b[6~' * 20)
        chat.shows('File tools')


class Markdown(unittest.TestCase):
    def test_answers_are_drawn_as_markdown_with_theme_colors(self):
        chat = Chat(self, rows=40)
        chat.ready()
        chat.send('markdown\r')
        chat.shows('beta')
        chat.idle()
        rows = [r[3:] for r in chat.rows()]
        self.assertIn('Report', rows)                      # a heading, without its marks
        self.assertIn('Some bold, italic, code and a link (https://example.com).', rows)
        self.assertIn('• first item', rows)
        self.assertIn('  • nested item', rows)
        self.assertIn(' ' * 16 + '• deep item', rows)      # as far as an indent goes
        self.assertIn('1. numbered', rows)
        self.assertIn('▏ a quoted line', rows)
        self.assertIn('  python', rows)                    # the language labels the block
        self.assertIn('      return 42', rows)
        self.assertIn('name  │ value', rows)               # a table in columns
        self.assertIn('alpha │ 1', rows)
        self.assertIn('All tests passed and one failure, {bogus}not a color{/}.', rows)
        self.assertIn(b'\x1b[32mAll tests passed', bytes(chat.screen))  # success: the palette's green
        self.assertIn(b'\x1b[33myellow', bytes(chat.screen))  # a palette name
        self.assertIn('Palette names: yellow and cyan.', rows)

    def test_control_characters_from_the_model_never_reach_the_terminal(self):
        chat = Chat(self, rows=40)
        chat.ready()
        chat.send('markdown\r')
        chat.shows('done.')
        screen = bytes(chat.screen)
        for raw in (b'\x1b[31mRED', b'\x1b[0m C1', b'\xc2\x9b', b'\x07', b'\xe2\x80\xae', b'evil\r'):
            self.assertNotIn(raw, screen)
        self.assertIn('Escape: �[31mRED�[0m C1: �2J bell: � bidi: �evil� done.', chat.text())


class LazyScroll(unittest.TestCase):
    def cpu_seconds(self, pid):
        out = subprocess.run(['ps', '-o', 'cputime=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
        minutes, seconds = out.split(':')
        return int(minutes) * 60 + float(seconds)

    def test_thousands_of_lines_scroll_with_pages_wheel_home_and_end(self):
        chat = Chat(self, rows=30)
        chat.ready()
        for _ in range(3):  # 9000 lines
            chat.send('many\r')
            chat.idle()
        chat.shows('line 3000 of many')
        before = self.cpu_seconds(chat.proc.pid)
        chat.mark()
        chat.send('\x1b[5~')  # PgUp: the view stays where the user put it, with a way back
        chat.shows('Latest  End')
        chat.send('\x1b[M`!!')  # wheel up, as xterm reports it
        chat.send('\x1b[5~' * 40)
        chat.send('\x1b[Ma!!' * 2)  # wheel down
        chat.send('/think\r')  # a toggle lays every message out again
        chat.send('\x1bOH')  # Home on an empty prompt: the top
        chat.shows('╭ You')
        self.assertIn('│ many', chat.text())
        chat.send('\x1bOF')  # End: the latest message, following again
        chat.wait(lambda: 'line 3000 of many' in chat.text() and 'Latest' not in chat.text())
        self.assertLess(self.cpu_seconds(chat.proc.pid) - before, 1.5)  # cached heights: no full relayout per key

    def test_new_text_does_not_pull_the_view_down_while_scrolled_up(self):
        chat = Chat(self, rows=20)
        chat.ready()
        chat.send('many\r')
        chat.idle()
        chat.send('long\r')
        chat.wait(lambda: '⠋' in chat.status_line() or 'Responding' in chat.status_line())
        chat.send('\x1b[5~\x1b[5~')
        chat.shows('Latest')
        top = chat.rows()[2]
        time.sleep(1.5)  # the reply keeps streaming below
        self.assertEqual(chat.rows()[2], top)
        chat.escape()


class Compact(unittest.TestCase):
    def test_compact_asks_the_backend_and_reports_the_new_context(self):
        chat = Chat(self)
        chat.ready()
        chat.send('hello there\r')
        chat.idle()
        chat.send('/compact\r')
        chat.shows('Summarized the earlier conversation')
        chat.idle()


class KittyKeyboard(unittest.TestCase):
    """Terminals with the kitty keyboard protocol report Cmd; the interface asks, then turns it on and off."""

    def test_without_the_protocol_nothing_is_pushed_and_hints_name_ctrl(self):
        chat = Chat(self)
        chat.ready()
        self.assertIn(b'\x1b[?u\x1b[c', bytes(chat.screen))  # it asked
        self.assertNotIn(b'\x1b[>1u', bytes(chat.screen))
        chat.shows('Ctrl-P palette')

    def test_with_the_protocol_cmd_keys_work_and_hints_name_them(self):
        chat = Chat(self, kitty=True)
        chat.ready()
        screen = bytes(chat.screen)
        self.assertLess(screen.index(b'\x1b[?1049h'), screen.index(b'\x1b[>1u'))  # pushed on the alternate screen
        chat.shows('Cmd-P palette')
        chat.send('some text\x1b[112;73u')  # Cmd-P, with Caps Lock on
        chat.shows('Commands and keys')
        chat.send('select')
        chat.wait(lambda: re.search(r'Select the whole prompt +Cmd-A', chat.text()))
        chat.send('\x1b[27u')  # Escape, as the protocol reports it: no wait for a sequence
        chat.wait(lambda: 'Commands and keys' not in chat.text())
        chat.send('\x1b[97;9uX')  # Cmd-A, then a key that replaces the selection
        chat.wait(lambda: '│ › X ' in chat.text())
        chat.send('\x1b[97;5u\x1b[107;5u')  # Ctrl-A, Ctrl-K: the control keys still work
        chat.wait(lambda: '│ › Write a message' in chat.text())
        chat.send('a\x1b[13;2ub')  # Shift-Enter: a new line
        chat.wait(lambda: any(r.startswith(' │   b') for r in chat.rows()))
        chat.send('\x1b[127;9u\x7f\x1b[127;9u')  # Cmd-Backspace cuts to the start of the line
        chat.send('\x1b[98;3u')  # Alt-B: still a word move, not a stray character
        chat.send('\x1b[57399u')  # a keypad key the interface does not use: ignored
        chat.resize(30, 101)  # repaint every row: the box shrank
        chat.wait(lambda: '│ › Write a message' in chat.text())
        chat.send('\x1b[103;5u')  # Ctrl-G
        chat.shows('Cmd-P, Ctrl-P')
        chat.escape()
        chat.mark()
        chat.send('\x1b[100;5u')  # Ctrl-D on an empty prompt quits, and the protocol is popped on the way out
        chat.wait(lambda: chat.proc.poll() is not None)  # reading the output, which the exit waits to drain
        chat.pump(.2)
        self.assertIn(b'\x1b[<u', bytes(chat.screen))
        screen = bytes(chat.screen)
        self.assertLess(screen.index(b'\x1b[<u'), screen.index(b'\x1b[?1049l'))  # before leaving the screen

    def test_c2si_kitty_keys_0_does_not_ask(self):
        chat = Chat(self, env={'C2SI_KITTY_KEYS': '0'}, kitty=True)
        chat.ready()
        self.assertNotIn(b'\x1b[?u', bytes(chat.screen))
        chat.shows('Ctrl-P palette')


class PiCommands(unittest.TestCase):
    def test_templates_and_skills_from_the_backend_are_commands(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/rev')
        chat.wait(lambda: re.search(r'/review +Review the staged changes \[focus\] +prompt', chat.text()))
        chat.send('\r')  # Enter waits for the arguments instead of sending
        chat.wait(lambda: '│ › /review ' in chat.text())
        chat.send('API\r')
        chat.shows('You said: /review API')  # sent as typed: the backend expands it
        chat.idle()
        chat.send('\x10pdf')
        chat.wait(lambda: re.search(r'Extract text and tables from PDF files +/skill:pdf-tools', chat.text()))
        chat.send('\r')
        chat.wait(lambda: '│ › /skill:pdf-tools ' in chat.text())


class Paste(unittest.TestCase):
    """Terminals frame pasted text (bracketed paste), so it is text and none of its characters acts as a key."""

    def paste(self, chat, text):
        data = b'\x1b[200~' + text.encode() + b'\x1b[201~'
        end = time.monotonic() + 20
        while data and time.monotonic() < end:  # the terminal's queue is small: write as the interface reads
            if select.select([], [chat.master], [], .05)[1]:
                data = data[os.write(chat.master, data[:256]):]
            chat.pump(0)
        self.assertFalse(data, 'the interface stopped reading')

    def prompt(self, chat):
        """The text rows of the composer."""
        return [row[5:-1].rstrip() for row in chat.rows()[chat.box() + 1:-1]]

    def test_line_ends_stay_in_the_prompt_and_enter_sends_it_whole(self):
        chat = Chat(self)
        chat.ready()
        self.paste(chat, 'first line\rsecond\r\nthird')
        chat.wait(lambda: self.prompt(chat) == ['first line', 'second', 'third'])
        self.assertNotIn('╭ You', chat.text())
        chat.send(' and more\r')
        chat.shows('You said')
        chat.idle()
        self.assertEqual(chat.text().count('╭ You'), 1)
        self.assertIn(' │ third and more', chat.rows())

    def test_controls_and_escape_sequences_are_dropped_and_tabs_become_spaces(self):
        chat = Chat(self)
        chat.ready()
        self.paste(chat, 'if x:\r\treturn\x07 \x1b[31mred\x1b[0m caffè 中')
        chat.wait(lambda: self.prompt(chat) == ['if x:', '    return red caffè 中'])

    def test_it_never_answers_a_question(self):
        chat = Chat(self)
        chat.ready()
        chat.send('confirm\r')
        chat.shows('Allow write?')
        self.paste(chat, 'yes\r')
        chat.pump(.3)
        self.assertIn('Allow write?', chat.text())
        chat.send('n')
        chat.shows('Declined')

    def test_a_popup_takes_it_as_typing(self):
        chat = Chat(self)
        chat.ready()
        chat.send('\x10')
        chat.shows('Commands and keys')
        self.paste(chat, 'thm\r')
        chat.wait(lambda: re.search(r'› thm ', chat.text()) and re.search(r'› Theme: terminal', chat.text()))

    def test_a_paste_longer_than_a_prompt_is_refused_whole(self):
        chat = Chat(self)
        chat.ready()
        chat.send('draft')
        self.paste(chat, 'x' * 70000)
        chat.shows('The pasted text does not fit')
        self.assertEqual(self.prompt(chat), ['draft'])

    def test_the_mode_is_on_only_while_the_interface_runs(self):
        chat = Chat(self)
        chat.ready()
        screen = bytes(chat.screen)
        self.assertLess(screen.index(b'\x1b[?1049h'), screen.index(b'\x1b[?2004h'))
        chat.mark()
        chat.send('\x04')
        chat.wait(lambda: chat.proc.poll() is not None)
        chat.pump(.2)
        screen = bytes(chat.screen)
        self.assertLess(screen.index(b'\x1b[?2004l'), screen.index(b'\x1b[?1049l'))


class ArrowKeys(unittest.TestCase):
    """Up and Down move the selection in every list, whichever form the terminal sends them in."""

    FORMS = {  # name: (up, down)
        'application mode (SS3, what terminfo names)': ('\x1bOA', '\x1bOB'),
        'normal mode, and the kitty protocol (CSI)': ('\x1b[A', '\x1b[B'),
        'with an empty modifier (CSI 1;1)': ('\x1b[1;1A', '\x1b[1;1B'),
        'keypad, kitty protocol (CSI u)': ('\x1b[57419u', '\x1b[57420u'),
        # What Ghostty, and so Rex, sends with Caps Lock or Num Lock on: the lock bits (64, 128) in the modifiers.
        'with Caps Lock (CSI 1;65)': ('\x1b[1;65A', '\x1b[1;65B'),
        'with Num Lock (CSI 1;129)': ('\x1b[1;129A', '\x1b[1;129B'),
        # With event types: a press (1) moves, the release (3) after it does not move again, so one Up undoes it.
        'press and release events (CSI 1;1:1, 1;1:3)': ('\x1bOA', '\x1b[1;1:1B\x1b[1;1:3B'),
    }
    POPUPS = {'palette': ('\x10', 'Commands and keys'), 'commands': ('/', '/model'), 'settings': ('\x13', 'RAM budget')}

    def check(self, chat):
        chat.ready()
        def selected():
            return [row for row in chat.rows() if '›' in row]
        for popup, (opener, sign) in self.POPUPS.items():
            for form, (up, down) in self.FORMS.items():
                with self.subTest(popup=popup, form=form):
                    chat.send(opener)
                    chat.shows(sign)
                    chat.pump(.2)
                    first = selected()
                    chat.send(down)
                    chat.wait(lambda: selected() != first)
                    chat.send(up)
                    chat.wait(lambda: selected() == first)
                    chat.escape()
                    chat.escape()
                    chat.send('\x15')  # Ctrl-U: an empty prompt again
                    chat.wait(lambda: '│ › Write a message' in chat.text())

    def test_with_the_kitty_protocol(self):
        self.check(Chat(self, kitty=True))

    def test_without_it(self):
        self.check(Chat(self, env={'C2SI_KITTY_KEYS': '0'}))

    def test_side_arrows_in_csi_form_still_edit(self):
        chat = Chat(self, kitty=True)
        chat.ready()
        chat.send('one two\x1b[1;3Dx\x1b[1;9Dy\x1b[Cz')  # Alt-Left: a word back; Cmd-Left: line start; Right
        chat.wait(lambda: '│ › yozne xtwo ' in chat.text())


if __name__ == '__main__':
    unittest.main()
