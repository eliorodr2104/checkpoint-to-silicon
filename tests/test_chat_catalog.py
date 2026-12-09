import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend.chat.app import discover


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


if __name__ == '__main__':
    unittest.main()
