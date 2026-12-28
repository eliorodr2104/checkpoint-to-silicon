"""Checkpoint-free tests for the chat workspace tools."""

import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend.chat.workspace_tools import MAX_OUTPUT_BYTES, MAX_READ_BYTES, WorkspaceTools


class WorkspaceToolsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.workspace-tools-test-')
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.tools = WorkspaceTools(self.root)
        self.approve = Mock(return_value=True)

    def run_tool(self, name, **args):
        return self.tools.execute(name, args, self.approve)

    def test_schemas_and_unknown_arguments(self):
        schemas = {tool['function']['name']: tool['function']['parameters'] for tool in self.tools.schemas}
        self.assertEqual(set(schemas), {'ls', 'read', 'edit', 'write'})
        self.assertTrue(all(not schema['additionalProperties'] for schema in schemas.values()))
        self.assertTrue(self.run_tool('execute', command='pwd').startswith('Error:'))
        self.assertTrue(self.run_tool('ls', extra=1).startswith('Error:'))
        self.assertTrue(self.run_tool('ls', limit=True).startswith('Error:'))
        self.assertTrue(self.tools.execute('read', [], self.approve).startswith('Error:'))
        self.approve.assert_not_called()

    def test_list_direct_children_and_skip_link_and_git(self):
        (self.root / 'b').mkdir()
        (self.root / 'b' / 'nested').touch()
        (self.root / 'a.txt').write_text('one')
        (self.root / '.git').mkdir()
        (self.root / 'link.txt').symlink_to(self.root / 'a.txt')
        os.mkfifo(self.root / 'pipe')
        self.assertEqual(self.run_tool('ls'), 'a.txt\nb/')
        self.assertEqual(self.run_tool('ls', path='b'), 'nested')
        self.assertEqual(self.run_tool('ls', limit=1), 'a.txt\n[Listing truncated.]')

    def test_read_range_and_bounds(self):
        file = self.root / 'a.txt'
        file.write_text('a\nb\nc\nd')
        self.assertEqual(self.run_tool('read', path='a.txt', offset=2, limit=2),
                         'b\nc\n\n[Showing lines 2-3 of 4. Use offset=4 to continue.]')
        self.assertEqual(self.run_tool('read', path='a.txt', offset=4), 'd')
        self.assertIn('past the end', self.run_tool('read', path='a.txt', offset=5))
        self.assertTrue(self.run_tool('read', path='a.txt', offset=False).startswith('Error:'))
        self.assertTrue(self.run_tool('read', path='a.txt', limit=201).startswith('Error:'))
        file.write_text('á' * MAX_OUTPUT_BYTES)
        clipped = self.run_tool('read', path='a.txt')
        self.assertIn('Output truncated', clipped)
        self.assertLessEqual(len(clipped.encode()), MAX_OUTPUT_BYTES)
        with file.open('wb') as stream:
            stream.truncate(MAX_READ_BYTES + 1)
        self.assertIn('byte limit', self.run_tool('read', path='a.txt'))

    def test_reject_binary_or_escape_terminal_controls(self):
        file = self.root / 'a.txt'
        for raw in (b'a\0b', b'\xf1'):
            file.write_bytes(raw)
            self.assertTrue(self.run_tool('read', path='a.txt').startswith('Error:'))
            self.assertTrue(self.run_tool('write', path='a.txt', content='valid').startswith('Error:'))
        self.approve.assert_not_called()
        file.write_bytes(b'\x1b[2J\n')
        self.assertNotIn('\x1b', self.run_tool('read', path='a.txt'))
        self.assertIn('\\u{1b}', self.run_tool('read', path='a.txt'))

    def test_a_small_output_limit_ends_between_lines_and_says_where_to_go_on(self):
        lines = [f'line {i} of the file\n' for i in range(1, 91)]
        (self.root / 'a.txt').write_text(''.join(lines))
        seen, offset = '', 1
        for _ in range(20):
            part = self.tools.execute('read', {'path': 'a.txt', 'offset': offset}, self.approve, 600)
            self.assertLessEqual(len(part.encode()), 600)
            text, hint, rest = part.partition('\n[Showing lines ')
            seen += text
            if not hint:
                break
            offset = int(rest.rsplit('offset=', 1)[1].split()[0])
        self.assertEqual(seen, ''.join(lines))
        listing = self.tools.execute('ls', {}, self.approve, -1)  # no room left: still a short, valid answer
        self.assertEqual(listing, 'a.txt')

    def test_text_that_read_shows_can_be_edited(self):
        file = self.root / 'a.txt'
        for original, old, new, expected in (
                ('prix\u202f: 10\u00a0€\n', 'prix\u202f: 10\u00a0€', 'prix : 12 €', 'prix : 12 €\n'),
                ('👩\u200d💻 dev\n', '👩\u200d💻 dev', '👩\u200d💻 ops', '👩\u200d💻 ops\n'),
                ('one\r\ntwo\r\nend\r\n', 'one\ntwo\n', 'one\n2\n', 'one\r\n2\r\nend\r\n'),
                ('one\r\nend\r\n', 'one', '1\n2', '1\r\n2\r\nend\r\n'),
                ('one\ntwo\r\nend\n', 'one\ntwo\n', '', 'end\n'),
                ('cc \\\n  a.c\n', 'cc \\\n  a.c', 'cc a.c', 'cc a.c\n')):
            with self.subTest(original=original):
                file.write_bytes(original.encode())
                self.assertIn(old, self.run_tool('read', path='a.txt'))
                self.assertEqual(self.run_tool('edit', path='a.txt', oldText=old, newText=new), 'Replaced 1 block in a.txt.')
                self.assertEqual(file.read_bytes(), expected.encode())
        # What the user approves still spells out every character that cannot be seen.
        self.run_tool('write', path='b.txt', content='a\u200db\u00a0c\u202ed')
        self.assertIn('+a\\u{200d}b\\u{a0}c\\u{202e}d', self.approve.call_args.args[0])

    def test_outcome_comes_from_the_call_and_not_from_its_text(self):
        for content, name in (('Error: disk full\n', 'log.txt'), ('The offer was declined.', 'mail.txt')):
            (self.root / name).write_text(content)
            self.assertEqual(self.run_tool('read', path=name), content)
            self.assertEqual(self.tools.outcome, 'ok')
        self.run_tool('read', path='missing.txt')
        self.assertEqual(self.tools.outcome, 'error')
        self.approve.return_value = False
        for name, args in (('write', {'content': 'x'}), ('edit', {'oldText': 'disk', 'newText': 'tape'})):
            self.run_tool(name, path='log.txt', **args)
            self.assertEqual(self.tools.outcome, 'declined')

    def test_refuse_traversal_symlinks_hardlinks_git_and_special_files(self):
        outside = self.base / 'outside'
        outside.mkdir()
        secret = outside / 'secret.txt'
        secret.write_text('keep')
        (self.root / 'escape').symlink_to(outside, target_is_directory=True)
        (self.root / 'file-link').symlink_to(secret)
        (self.root / '.git').write_text('gitdir: ../outside\n')
        os.link(secret, self.root / 'hard-link')
        os.mkfifo(self.root / 'pipe')
        for path in ('../outside/secret.txt', str(secret), 'escape/secret.txt', 'file-link', 'hard-link',
                     '.git', './.GIT/config', 'nested/../file', 'pipe', 'a\0b', 'a\\b'):
            with self.subTest(path=path):
                self.assertTrue(self.run_tool('read', path=path).startswith('Error:'))
                self.assertTrue(self.run_tool('write', path=path, content='changed').startswith('Error:'))
        self.assertTrue(self.run_tool('ls', path='escape').startswith('Error:'))
        self.assertNotIn('hard-link', self.run_tool('ls'))
        self.assertEqual(secret.read_text(), 'keep')
        self.approve.assert_not_called()

    def test_write_only_after_explicit_confirmation(self):
        file = self.root / 'new.txt'
        for rejected in (False, 'yes', None):
            self.approve.return_value = rejected
            self.assertEqual(self.run_tool('write', path='new.txt', content='hello\n'), 'Write declined.')
            self.assertFalse(file.exists())
        self.approve.return_value = True
        self.assertEqual(self.run_tool('write', path='new.txt', content='hello\n'), 'Wrote new.txt (6 bytes).')
        preview = self.approve.call_args.args[0]
        self.assertIn('--- /dev/null\n+++ b/new.txt\n', preview)
        self.assertIn('+hello\n', preview)
        self.assertEqual(file.read_bytes(), b'hello\n')
        self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
        self.assertEqual(list(self.root.iterdir()), [file])

    def test_replaces_text_and_preserves_mode(self):
        file = self.root / 'script'
        file.write_bytes(b'old\n')
        file.chmod(0o751)
        self.assertTrue(self.run_tool('write', path='script', content='new').startswith('Wrote'))
        preview = self.approve.call_args.args[0]
        self.assertIn('-old\n+new\n\\ No newline at end of file', preview)
        self.assertEqual(file.read_bytes(), b'new')
        self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o751)
        self.approve.reset_mock()
        self.assertTrue(self.run_tool('write', path='script', content='new').startswith('No changes'))
        self.approve.assert_not_called()

    def test_edit_replaces_one_exact_unique_block_after_approval(self):
        file = self.root / 'a.py'
        file.write_text('x = 1\ny = 1\n')
        self.assertIn('not found', self.run_tool('edit', path='a.py', oldText='z = 1', newText='z = 2'))
        self.assertIn('occurs 2 times', self.run_tool('edit', path='a.py', oldText=' = 1', newText=' = 2'))
        self.assertIn('empty', self.run_tool('edit', path='a.py', oldText='', newText='x'))
        self.assertIn('the same', self.run_tool('edit', path='a.py', oldText='x', newText='x'))
        self.assertIn('Error:', self.run_tool('edit', path='missing.py', oldText='x', newText='y'))
        self.approve.assert_not_called()
        self.approve.return_value = False
        self.assertEqual(self.run_tool('edit', path='a.py', oldText='y = 1', newText='y = 2'), 'Edit declined.')
        self.assertEqual(file.read_text(), 'x = 1\ny = 1\n')
        self.approve.return_value = True
        self.assertEqual(self.run_tool('edit', path='a.py', oldText='y = 1', newText='y = 2'), 'Replaced 1 block in a.py.')
        self.assertIn('-y = 1\n+y = 2\n', self.approve.call_args.args[0])
        self.assertEqual(file.read_text(), 'x = 1\ny = 2\n')

    def test_reject_oversized_diff_and_missing_parent(self):
        self.assertIn('preview limit', self.run_tool('write', path='large.txt', content='x' * MAX_OUTPUT_BYTES))
        self.assertTrue(self.run_tool('write', path='missing/new.txt', content='x').startswith('Error:'))
        self.approve.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_change_during_approval_for_existing_and_new(self):
        file = self.root / 'a.txt'
        for initial in (None, 'before'):
            with self.subTest(initial=initial):
                if initial is not None:
                    file.write_text(initial)
                self.approve.side_effect = lambda _: file.write_text('racing') > 0
                self.assertIn('changed after the preview', self.run_tool('write', path='a.txt', content='mine'))
                self.assertEqual(file.read_text(), 'racing')
                self.assertEqual(list(self.root.iterdir()), [file])
                file.unlink()

    def test_reject_parent_replacement_during_approval(self):
        folder = self.root / 'src'
        folder.mkdir()
        file = folder / 'a.txt'
        file.write_text('original')
        moved = self.base / 'moved'

        def swap(_):
            folder.rename(moved)
            folder.symlink_to(moved, target_is_directory=True)
            return True

        self.approve.side_effect = swap
        self.assertTrue(self.run_tool('write', path='src/a.txt', content='new').startswith('Error:'))
        self.assertEqual((moved / 'a.txt').read_text(), 'original')
        self.assertEqual(list(moved.iterdir()), [moved / 'a.txt'])

    def test_two_confirmations_cannot_lose_an_update(self):
        file = self.root / 'a.txt'
        file.write_text('first')
        confirm = threading.Barrier(2, timeout=5)
        outcomes = []

        def update(text):
            def answer(_):
                confirm.wait()
                return True
            outcomes.append(self.tools.execute('write', {'path': 'a.txt', 'content': text}, answer))

        threads = [threading.Thread(target=update, args=(value,)) for value in ('second', 'third')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(6)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sum(outcome.startswith('Wrote') for outcome in outcomes), 1)
        self.assertEqual(sum('changed after the preview' in outcome for outcome in outcomes), 1)
        self.assertIn(file.read_text(), ('second', 'third'))


if __name__ == '__main__':
    unittest.main()
