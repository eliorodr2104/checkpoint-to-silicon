"""Validate replay rows and native metadata without inference or timing."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import replay
from tools.model_spec import TextSpec, native_context


class ReplayRows(unittest.TestCase):
    def setUp(self):
        self.spec = TextSpec(12, None, (2, 4))

    def test_native_bounds_and_secondary_stop(self):
        info = {'context_limit': 8, 'vocab_size': 12, 'stop_ids': [4, 2]}
        limit = native_context(self.spec, info)
        replay.validate_rows([[1, 0]], [[6, 4]], 4, self.spec, limit)
        for key, value in (('vocab_size', 11), ('stop_ids', [2]), ('context_limit', 0)):
            with self.assertRaises(ValueError):
                native_context(self.spec, dict(info, **{key: value}))

    def test_rejects_bad_rows(self):
        for prompts, answers, context in (([[0]], [], 9), ([[12]], [[4]], 8),
                                          ([[1]], [[6]], 8), ([[1]], [[4, 2]], 9),
                                          ([[1]], [[4]], 2), ([[1]], [[]], 9)):
            with self.assertRaises(ValueError):
                replay.validate_rows(prompts, answers, 2, self.spec, context)

    def test_protocol_requires_one_complete_answer_per_request(self):
        reply = subprocess.CompletedProcess([], 0, 'TOKEN 4\nMETRICS {}\n')
        with patch.object(replay.subprocess, 'run', return_value=reply):
            with self.assertRaisesRegex(ValueError, 'complete replies'):
                replay.serve('binary', [([0], 4), ([1], 4)], {})


if __name__ == '__main__':
    unittest.main()
