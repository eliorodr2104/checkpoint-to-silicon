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
import tempfile
import termios
import time
import unicodedata
import unittest
import codecs

BUILD = Path(__file__).resolve().parents[1] / 'build'
UI, MOCK = BUILD / 'chat-ui', BUILD / 'debug/mock-session'


class Screen:
    """The part of a terminal that curses uses on xterm-256color: enough to read the rows back as text."""
    CSI = re.compile(rb'\x1b\[([?0-9;]*)([@-~])')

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
        if args.startswith('?') or final in 'mhlnqc':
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

    def __init__(self, test, rows=30, columns=100, path=None, env=None):
        self.test, self.screen = test, bytearray()
        self.display = Screen(rows, columns)
        self.workspace = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.chat-ui-')
        test.addCleanup(self.workspace.cleanup)
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', rows, columns, 0, 0))
        self.proc = subprocess.Popen([UI, MOCK, 'mock', self.workspace.name, 'Mock model', 'mock', 'mock'],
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
        self.wait(lambda: self.status_line().startswith(' ✓ Ready'))

    def status_line(self):
        """The row above the rule over the composer."""
        rows = self.rows()
        rules = [i for i, line in enumerate(rows) if line.startswith(' ───')]
        return rows[rules[-1] - 1] if rules else ''

    def ready(self):
        self.wait(lambda: 'ctx 0/8192' in self.text())  # drawn once the backend reported its settings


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

    def test_stopping_a_confirmation_declines_it_and_ends_the_turn(self):
        chat = Chat(self)
        chat.ready()
        chat.send('confirm\r')
        chat.wait('Allow write_file?')
        chat.escape()
        chat.wait('Stopped.')
        chat.shows('Declined')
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
        header = narrow.rows()[0]
        self.assertIn(Path(narrow.workspace.name).name, header)  # the end of the path survives
        self.assertNotIn('~/', header)  # the start does not


class GrowingComposer(unittest.TestCase):
    """Rows of the composer on a 30 x 60 screen: the text is 55 cells wide, the footer is the last row."""

    def composer(self, chat):
        """The rows from the divider down, without the status bar."""
        rows = chat.rows()
        dividers = [i for i, line in enumerate(rows) if line.startswith(' ───')]
        return (dividers[-1], rows[dividers[-1] + 1:-1]) if dividers else (None, [])

    def wait_for_rows(self, chat, count):
        chat.wait(lambda: len(self.composer(chat)[1]) == count)

    def test_it_grows_with_the_text_and_shrinks_when_text_is_deleted(self):
        chat = Chat(self, columns=60)
        chat.ready()
        self.assertEqual(self.composer(chat)[1], [' › Write a message…  / for commands'])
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
        chat.send('line one ' + 'y' * 55 * 19 + ' last')  # 21 rows of text for room for 15
        chat.wait(lambda: self.composer(chat)[1][-1:] and self.composer(chat)[1][-1].rstrip().endswith('last'))
        divider, rows = self.composer(chat)
        self.assertEqual((divider, len(rows)), (13, 15))
        self.assertTrue(rows[0].rstrip().endswith('↑'), rows[0])  # the start is scrolled out, the cursor is at the end
        self.assertTrue(rows[-1].rstrip().endswith('last'))
        chat.send('\x1bOA' * 20)  # up to the first row
        chat.wait(lambda: 'line one' in ''.join(self.composer(chat)[1]))
        self.assertTrue(self.composer(chat)[1][-1].rstrip().endswith('↓'))
        self.assertEqual(len(self.composer(chat)[1]), 15)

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
        rows = [r for r in chat.rows() if r.startswith(' › ')]
        return rows[-1][3:].rstrip() if rows else ''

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
        self.assertEqual(self.edit('some text', '\x13', 'X'), 'X')                    # Ctrl-S: reaches every terminal
        self.assertEqual(self.edit('some text', '\x1ba', 'X'), 'X')                    # Alt-A
        self.assertEqual(self.edit('some text', '\x1b[97;9u', 'X'), 'X')               # Cmd-A as a CSI u key
        self.assertTrue(self.edit('some text', '\x1ba', '\x7f').startswith('Write a message'))  # emptied
        self.assertEqual(self.edit('some text', '\x1ba', '\x1bOD', 'X'), 'Xsome text')  # Left ends the selection at its start

    def test_escape_ends_a_selection_without_stopping_anything(self):
        self.assertEqual(self.edit('some text', '\x13', '\x1b', 'X'), 'some textX')

    def test_help_documents_ctrl_s_and_does_not_promise_cmd_a(self):
        chat = Chat(self, rows=50)
        chat.ready()
        chat.send('\x1bOP')
        chat.shows('Ctrl-S')
        self.assertNotIn('Cmd-A', chat.text())

    def test_alt_enter_starts_a_new_line_and_ctrl_d_quits_only_when_empty(self):
        chat = Chat(self)
        chat.ready()
        chat.send('a')
        chat.send('\x1b\r')
        chat.send('b')
        chat.wait(lambda: any(r.startswith('   b') for r in chat.rows()))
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

    def test_the_status_line_shows_a_spinner_and_the_seconds_while_a_reply_runs(self):
        chat = Chat(self)
        chat.ready()
        chat.send('long\r')
        chat.wait(lambda: re.search(r'^ [⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] .*\d+s', chat.status_line()))
        chat.escape()
        chat.idle()


class ToolCalls(unittest.TestCase):
    """Tool calls belong to the answer that made them: one line each, under the turn's gutter."""

    def test_calls_are_drawn_inside_the_answer_and_the_turn_reads_as_one_unit(self):
        chat = Chat(self, rows=40)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write_file?')
        rows = chat.rows()
        waiting = next(r for r in rows if 'write_file' in r)
        self.assertRegex(waiting, r'^ │ ▾ \? write_file  notes\.md +waiting for you$')
        self.assertIn(' │   │ +hello', rows)  # the preview of a call waiting for approval is always open
        chat.send('y')
        chat.shows('Fixed the typo in notes.md.')
        chat.idle()
        rows = chat.rows()
        start = rows.index(' ╭ ● Mock model')
        end = next(i for i in range(start, len(rows)) if rows[i].startswith(' ╰'))
        turn = rows[start + 1:end]
        self.assertTrue(all(r.startswith(' │ ') for r in turn), turn)  # one gutter from the header to the end
        order = [next(i for i, r in enumerate(turn) if text in r)
                 for text in ('I will look', 'list_files', 'read_file', 'run_tests', 'write_file', 'Fixed the typo', 'tok/s')]
        self.assertEqual(order, sorted(order))
        self.assertRegex(turn[order[1]], r'^ │ ▸ ✓ list_files  \. +\d+\.\ds$')
        self.assertRegex(turn[order[3]], r'^ │ ▸ ✗ run_tests  make test --quiet +\d+\.\ds$')
        self.assertNotIn('Tool', [r.strip() for r in rows])  # no separate tool message
        self.assertNotIn('line 1 of src/main.c', chat.text())  # output is folded

    def test_ctrl_o_unfolds_the_output_and_cuts_a_long_one(self):
        chat = Chat(self, rows=50)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write_file?')
        chat.send('y')
        chat.idle()
        chat.send('\x0f')
        chat.shows('line 11 of src/main.c')
        text = chat.text()
        self.assertIn(' │ ▾ ✓ read_file', text)
        self.assertIn(' │   │ README.md', text)
        self.assertNotIn('line 12 of src/main.c', text)
        self.assertIn('… 19 more lines', text)
        chat.send('\x0f')
        chat.wait(lambda: 'line 1 of src/main.c' not in chat.text())


class StatusArea(unittest.TestCase):
    def test_the_status_line_shows_state_resources_and_speed(self):
        chat = Chat(self)
        chat.ready()
        line = chat.status_line()
        self.assertRegex(line, r'^ ✓ Ready +RAM \d+\.\d/4\.0G  CPU \d+%  (GPU \d+%  )?ctx 0/8192$')
        chat.send('long\r')
        chat.wait(lambda: re.search(r'Responding \d+s · 1\d\.\d tok/s', chat.status_line()))  # live, from STATUS
        chat.idle()
        self.assertIn('Ready · 16.0 tok/s', chat.status_line())  # the last reply, from STATS

    def test_the_status_popup_marks_what_the_runtime_does_not_report(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/status\r')
        chat.shows('Status')
        text = chat.text()
        for label in ('Model', 'RAM budget', 'Backend RAM', 'System RAM', 'CPU', 'GPU', 'SME', 'Speed', 'SSD wait', 'Context'):
            self.assertIn(label, text)
        self.assertRegex(text, r'SSD wait +n/d ¹')
        self.assertIn('¹ the runtime does not report it yet', text)
        chat.escape()
        chat.wait(lambda: 'SSD wait' not in chat.text())
        chat.send('status\r')  # the mock reports every optional value for this prompt
        chat.idle()
        chat.send('\x1bOS')  # F4
        chat.shows('420 ms this reply')
        text = chat.text()
        self.assertIn('in use yes', text)
        self.assertNotIn('¹ the runtime', text)


class Popups(unittest.TestCase):
    def test_commands_popup_is_framed_grouped_and_closes_with_escape(self):
        chat = Chat(self)
        chat.ready()
        chat.send('/')
        chat.shows('Esc close')
        rows = chat.rows()
        top = next(i for i, r in enumerate(rows) if r.startswith(' ╭─ Commands'))
        self.assertRegex(rows[top + 1], r'^ │ › /models +Choose a model +session │$')
        self.assertTrue(any(re.search(r'/settings .* model │$', r) for r in rows))
        bottom = next(i for i in range(top, len(rows)) if rows[i].startswith(' ╰'))
        self.assertIn('Enter run', rows[bottom])
        self.assertTrue(chat.status_line())  # the popup stops above the status line
        chat.send('\x1bOB')
        chat.wait(lambda: re.search(r'› /reset', chat.text()))
        chat.escape()
        chat.wait(lambda: 'Commands' not in chat.text())

    def test_help_and_settings_are_popups_over_the_chat(self):
        chat = Chat(self)
        chat.ready()
        chat.send('\x1bOP')
        chat.shows('╭─ Help')
        self.assertIn('C2Si', chat.rows()[0])  # the chat stays behind it
        chat.escape()
        chat.wait(lambda: 'Help' not in chat.text())
        chat.send('\x1bOR')
        chat.shows('╭─ Local model settings')
        self.assertRegex(chat.text(), r'│ › Reasoning effort +low')
        chat.escape()
        chat.wait(lambda: 'Local model settings' not in chat.text())


class Sizes(unittest.TestCase):
    def check_rows(self, chat, columns):
        for row in chat.rows():
            self.assertLessEqual(sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in row), columns, row)

    def test_sixty_columns_keep_every_part_usable(self):
        chat = Chat(self, rows=20, columns=60)
        chat.ready()
        chat.send('tools\r')
        chat.shows('Allow write_file?')
        rows = chat.rows()
        self.assertIn('▾ Mock model', rows[0])
        self.assertIn('Esc stop', rows[-1])
        self.assertRegex(chat.status_line(), r'Waiting for you .*ctx')
        self.check_rows(chat, 60)

    def test_resize_to_a_short_screen_drops_the_footer_then_asks_to_resize(self):
        chat = Chat(self)
        chat.ready()
        chat.resize(11, 40)
        chat.wait(lambda: chat.rows()[-1].startswith(' › '))  # the composer is the last row: no footer
        self.assertIn('ctx', chat.status_line())
        chat.resize(7, 40)
        chat.shows('Resize terminal')
        chat.resize(30, 100)
        chat.wait(lambda: 'F1 help' in chat.rows()[-1])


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

    def test_eight_color_terminals_get_the_basic_palette(self):
        chat = Chat(self, env={'TERM': 'xterm'})
        chat.ready()
        self.assertNotIn(b'38;5;', bytes(chat.screen))
        self.assertIn(b'\x1b[34m', bytes(chat.screen))  # the accent falls back to blue


if __name__ == '__main__':
    unittest.main()
