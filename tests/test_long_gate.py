"""Drive the long-panel quality gate with paired native-protocol fixture output."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import long_panels


class LongGate(unittest.TestCase):
    def score(self, loss, applied=1, omit=False):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            directory = Path(scratch)
            panel = directory / 'needle.jsonl'
            panel.write_text(json.dumps(dict(prefix='prefix', target='answer', panel='needle', kind='key', length=64)))
            binary = directory / 'native'
            binary.write_text(f'#!{sys.executable}\nimport sys\n'
                              'assert sys.stdin.read() == "2 1 4 4\\n"\nprint("ROW dense 1 1 1")\n'
                              + ('' if omit else f'print("ROW selected {loss} 1 1")\n'
                                                f'print("score: page selection applied to {applied}/1 target positions")\n'))
            binary.chmod(0o700)
            args = SimpleNamespace(modelc=None, model=None, panels=[panel], binary=binary, variants='dense,selected',
                                   skip=0, rows=0, step=True, gate=True)
            with (patch.object(long_panels.Tokenizer, 'ids', return_value=[4]),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                long_panels.score(args)

    def test_quality_and_effective_variant(self):
        self.score(1.005)
        for loss, applied, message in [(1.02, 1, 'quality gate failed'), (1, 0, 'did not run')]:
            with self.assertRaisesRegex(SystemExit, message):
                self.score(loss, applied)
        with self.assertRaisesRegex(SystemExit, 'fewer paired rows'):
            self.score(1, omit=True)


if __name__ == '__main__':
    unittest.main()
