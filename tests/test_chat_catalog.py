import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend.chat import app
from frontend.chat.app import check_model, clean_path, discover


class ChatCatalog(unittest.TestCase):
    def metadata(self, folder, prefix=''):
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in [('config.json', {}), ('tokenizer.json', {}),
                            ('tokenizer_config.json', {'chat_template': 'fixture'})]:
            (folder / (prefix + name)).write_text(json.dumps(value))

    def test_discovers_compatible_bundles_without_running_them(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            saved = root / 'inkling'
            self.metadata(saved / 'chat-metadata')
            # Executing any discovered file would create this marker, even for info.
            marker = root / 'executed'
            def executable(path):
                path.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
                path.chmod(0o700)
            executable(saved / 'bin')
            current = root / 'current'
            self.metadata(current, 'my.decoder.')
            executable(current / 'my.decoder')
            (current / 'my.decoder.json').write_text('{"sha256":{"ple":"hash"}}')
            orphan = root / 'orphan'
            self.metadata(orphan)
            binary = orphan / 'model'
            binary.touch()
            self.assertEqual([x[0] for x in discover([root])], ['inkling'])
            (current / 'my.decoder.ple').touch()
            bundle = discover([root, saved])
            self.assertEqual([x[0] for x in bundle], ['current/my.decoder', 'inkling'])
            self.assertEqual(bundle[1][2], saved / 'chat-metadata')
            self.assertFalse(marker.exists())

    def test_display_labels_follow_bundles_and_validate_alias_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            library = root / 'library'
            first = library / 'first'
            self.metadata(first / 'chat-metadata')
            second = library / 'second'
            self.metadata(second / 'chat-metadata')
            target = root / 'outside-model'
            target.touch(mode=0o700)
            target.with_name('outside-model.chat-label').write_text('Qwen4 Q4 QSA\n')
            (first / 'bin').symlink_to(target)
            (second / 'bin').touch(mode=0o700)
            label = first / 'bin.chat-label'
            other = second / 'bin.chat-label'
            for bad in (b'invalid\tlabel\n', b'row 1\nrow 2\n', b'x' * 65, b'\xff'):
                label.write_bytes(bad)
                self.assertEqual([x[0] for x in discover([library])], ['Qwen4 Q4 QSA', 'second'])
            label.write_text('Inkling AOT\n')
            other.write_text('Qwen4 Q4\n')
            self.assertEqual([x[0] for x in discover([library])], ['Inkling AOT', 'Qwen4 Q4'])
            other.write_text('INKLING AOT\n')
            self.assertEqual([x[0] for x in discover([library])], [str(first / 'bin'), str(second / 'bin')])

    def test_legacy_named_output_finds_source_from_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            self.metadata(root / 'source')
            binary = root / 'chosen-name'
            binary.touch(mode=0o700)
            (root / 'chosen-name.tokenizer.json').touch()
            (root / 'chosen-name.json').write_text(json.dumps({'model': str(root / 'source')}))
            self.assertEqual(discover([root]), [('chosen-name', binary, root / 'source')])
            (root / 'chosen-name.json').write_text('bad')
            self.assertEqual(discover([root]), [])


class ModelPath(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = self.root / 'config/c2si.json'
        patch = mock.patch.dict(os.environ, {'C2SI_CONFIG': str(self.config)})
        patch.start()
        self.addCleanup(patch.stop)

    def bundle(self, name='My Models (v2)'):
        """A compiler export: decoder, sidecars, report and prefixed codec."""
        folder = self.root / name
        folder.mkdir()
        for suffix, value in [('config.json', {}), ('tokenizer.json', {}), ('tokenizer_config.json', {'chat_template': 'x'}),
                              ('json', {'sha256': {'experts': 'h', 'ple': 'h'}})]:
            (folder / ('model.' + suffix)).write_text(json.dumps(value))
        for side in ('experts', 'ple'):
            (folder / ('model.' + side)).touch()
        (folder / 'model').touch(mode=0o700)
        return folder

    def run_app(self, *argv, answers=None, tty=False, default_root=None):
        out, err = io.StringIO(), io.StringIO()
        out.isatty = lambda: tty
        stdin = mock.Mock(isatty=lambda: tty)
        with mock.patch.object(app, 'ROOT', default_root or self.root / 'no-checkout'), \
                mock.patch.object(sys, 'argv', ['app.py', *argv]), mock.patch.object(sys, 'stdin', stdin), \
                mock.patch('builtins.input', side_effect=answers or EOFError), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                app.main()
                code = 0
            except SystemExit as error:
                code = error.code
        return code, out.getvalue(), err.getvalue()

    def test_dragged_paths(self):
        folder = self.bundle()
        escaped = str(folder).replace(' ', '\\ ').replace('(', '\\(').replace(')', '\\)')
        for text in (str(folder), escaped + ' ', f"'{folder}'\n", f'"{folder}"'):
            self.assertEqual(clean_path(text), folder, text)
        with mock.patch.dict(os.environ, {'HOME': str(self.root)}):
            self.assertEqual(clean_path('~/My\\ Models\\ \\(v2\\)'), folder)
            self.assertEqual(clean_path("'~/My Models (v2)'"), folder)

    def test_model_folder_or_binary_and_what_is_wrong(self):
        folder = self.bundle()
        binary = folder / 'model'
        self.assertEqual(check_model(folder), binary)
        self.assertEqual(check_model(binary), binary)
        for name in ('model.experts', 'model.ple', 'model.json', 'model.config.json', 'model.tokenizer_config.json'):
            (folder / name).rename(folder / 'away')
            with self.assertRaisesRegex(ValueError, 'missing: ' + name.replace('.', r'\.')):
                check_model(folder)
            (folder / 'away').rename(folder / name)
        (folder / 'model.tokenizer.json').rename(folder / 'away')
        with self.assertRaisesRegex(ValueError, 'not a complete chat model'):
            check_model(folder)
        (folder / 'away').rename(folder / 'model.tokenizer.json')
        binary.chmod(0o600)
        with self.assertRaisesRegex(ValueError, 'chmod \\+x'):
            check_model(folder)
        binary.chmod(0o700)
        subprocess.run(['/usr/bin/xattr', '-w', 'com.apple.quarantine', '0081;0;test;', binary], check=True)
        with self.assertRaisesRegex(ValueError, 'xattr -d com.apple.quarantine'):
            check_model(folder)
        with self.assertRaisesRegex(ValueError, 'no such file'):
            check_model(self.root / 'nowhere')
        with self.assertRaisesRegex(ValueError, 'no `model` file'):
            check_model(self.root)

    def test_model_is_saved_only_on_request_and_then_found(self):
        folder = self.bundle()
        code, out, _ = self.run_app('--model', str(folder), '--list')
        self.assertEqual((code, out), (0, f'{folder.name}\t{folder / "model"}\n'))
        self.assertFalse(self.config.exists())
        self.assertEqual(self.run_app('--list')[0], 1)
        for _ in range(2):
            self.assertEqual(self.run_app('--model', str(folder), '--save', '--list')[0], 0)
        self.assertEqual(json.loads(self.config.read_text()), {'models': [str(folder / 'model')]})
        code, out, _ = self.run_app('--list')
        self.assertEqual((code, out), (0, f'{folder.name}\t{folder / "model"}\n'))
        (folder / 'model.ple').unlink()
        code, _, err = self.run_app('--list')
        self.assertEqual(code, 1)
        self.assertIn('saved model skipped', err)
        self.assertIn('model.ple', err)

    def test_models_dir_is_saved_and_bad_input_is_refused(self):
        folder = self.bundle()
        self.assertEqual(self.run_app('--models-dir', str(self.root), '--save', '--list')[0], 0)
        self.assertEqual(json.loads(self.config.read_text()), {'models': [str(self.root)]})
        self.assertIn(folder.name, self.run_app('--list')[1])
        self.assertIn('--save needs', self.run_app('--save')[2])
        self.assertIn('no such file', self.run_app('--model', str(self.root / 'nowhere'))[2])
        self.config.write_text('not json')
        self.assertIn('Fix or delete it', self.run_app('--list')[2])

    def test_first_run_asks_until_a_model_is_given_and_remembers_it(self):
        folder = self.bundle()
        code, out, err = self.run_app(answers=['/nowhere', str(folder).replace(' ', '\\ ')], tty=True)
        self.assertIn('no such file', out)
        self.assertEqual(json.loads(self.config.read_text()), {'models': [str(folder / 'model')]})
        self.assertIn('make chat-ui', err)  # the mock checkout has no interface to open
        self.config.unlink()
        self.assertEqual(self.run_app(answers=[''], tty=True)[0], 1)
        self.assertEqual(self.run_app(tty=False)[0], 1)
        self.assertEqual(self.run_app('--list', answers=[str(folder)], tty=True)[0], 1)
        self.assertFalse(self.config.exists())
        subprocess.run(['/usr/bin/xattr', '-w', 'com.apple.quarantine', '0081;0;test;', folder / 'model'], check=True)
        code, out, _ = self.run_app(answers=[str(folder), ''], tty=True)
        self.assertIn('quarantine', out)
        self.assertEqual(code, 1)
        self.assertFalse(self.config.exists())
        # A folder of bundles is accepted as a whole.
        self.run_app(answers=[str(self.root)], tty=True)
        self.assertEqual(json.loads(self.config.read_text()), {'models': [str(self.root)]})


if __name__ == '__main__':
    unittest.main()
