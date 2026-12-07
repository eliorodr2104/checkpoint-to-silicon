#!/usr/bin/env python3
"""Exercise the chat CLI with tokenizer and native-protocol mocks."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend.chat import run
from tools.model_spec import read_spec, read_text_spec


THINK, TEXT, SECRET, ANSWER, SPACE, STOP, END_MESSAGE = range(2, 9)


class Tokenizer:
    special = {
        THINK: "<|content_thinking|>",
        TEXT: "<|content_text|>",
        STOP: "<|content_model_end_sampling|>",
        END_MESSAGE: "<|end_message|>",
    }

    @classmethod
    def from_file(cls, _):
        return cls()

    def get_added_tokens_decoder(self):
        return {token: SimpleNamespace(content=content, special=True) for token, content in self.special.items()}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = [1, THINK, SPACE] if text.endswith("<|content_thinking|> ") else [1]
        return SimpleNamespace(ids=ids)

    def decode(self, tokens, *, skip_special_tokens):
        visible = {1: "prompt", SECRET: "reasoning", ANSWER: "answer", SPACE: " "}
        pieces = visible if skip_special_tokens else {**visible, **self.special}
        return ''.join(pieces.get(token, '') for token in tokens)


class Terminal(StringIO):
    def isatty(self):
        return True


class ChatTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.binary = self.folder / "native"
        self.binary.touch()
        self.config = {"model_type": "inkling2_loop", "text_config": {"vocab_size": 24, "model_max_length": 64,
                                                                      "eos_token_id": STOP}}
        self.write_config()

    def write_config(self):
        (self.folder / "config.json").write_text(json.dumps(self.config))

    def cli(self, options, replies, stdin='', tty=False, native_info=None):
        requests, messages, stdout = [], [], StringIO()
        stderr = Terminal() if tty else StringIO()
        replies = iter(replies)

        def request(_, ids, budget):
            requests.append((ids, budget))
            return iter([*(f'TOKEN {token}\n' for token in next(replies)), 'METRICS {}\n']), None

        def render(turn):
            messages.append(deepcopy(turn))
            return '<|content_thinking|> ' if turn[-1]['content'] == 'thinking prompt' else 'prompt'

        args = ['run.py', '--binary', str(self.binary), '--model', str(self.folder), *options]
        with (patch.object(sys, 'argv', args), patch.object(sys, 'stdin', StringIO(stdin)),
              patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=Tokenizer)}),
              patch.object(run, 'template', return_value=render), patch.object(run.Engine, 'request', request),
              patch.object(run.subprocess, 'run', return_value=SimpleNamespace(stdout=native_info)) as info,
              redirect_stdout(stdout), redirect_stderr(stderr)):
            try:
                run.main()
                code = 0
            except SystemExit as error:
                code = error.code
        if native_info:
            info.assert_called_once_with([self.binary, 'info'], capture_output=True, text=True, check=True)
        else:
            info.assert_not_called()
        self.assertIsNone(next(replies, None))
        return code, stdout.getvalue(), stderr.getvalue(), requests, messages

    def test_native_vocab_uses_logical_rows_of_a_padded_checkpoint(self):
        self.config = {'model_type': 'inkling2_loop', 'text_config': {'vocab_size': 320, 'unpadded_vocab_size': 300, 'eos_token_id': 2}}
        self.write_config()
        self.assertEqual(read_text_spec(self.folder).vocab, 300)
        self.config['text_config']['unpadded_vocab_size'] = 321
        self.write_config()
        with self.assertRaisesRegex(ValueError, 'unpadded'):
            read_text_spec(self.folder)

    def test_budget_exhausted_during_reasoning(self):
        code, out, err, _, _ = self.cli(['--max-tokens', '32'], [[THINK, *([SECRET] * 31)]], stdin='from stdin')
        self.assertEqual((code, out.strip()), (1, ''))
        self.assertIn('budget di 32 token è esaurito durante il ragionamento', err)
        self.assertNotIn('reasoning', err)

    def test_eos_has_priority_even_at_the_limit(self):
        code, out, err, _, _ = self.cli(['--max-tokens', '2', '--prompt', 'thinking prompt'], [[SECRET, STOP]])
        self.assertEqual((code, out.strip()), (1, ''))
        self.assertIn(f'token di fine {STOP} durante il ragionamento', err)
        self.assertNotIn('budget', err)

    def test_visible_output_and_explicit_or_terminal_reasoning(self):
        row = [THINK, SECRET, END_MESSAGE, TEXT, ANSWER, STOP]
        for options, tty, expected in (([], False, False), ([], True, True), (['--show-reasoning'], False, True)):
            with self.subTest(tty=tty, options=options):
                code, out, err, _, _ = self.cli(['--prompt', 'hello', *options], [row], tty=tty)
                self.assertEqual((code, out), (0, 'answer\n'))
                self.assertEqual('reasoning' in err, expected)

    def test_chat_keeps_only_completed_turns(self):
        rows = [[ANSWER, STOP], [THINK, SECRET, END_MESSAGE, STOP], [ANSWER, STOP], [ANSWER, STOP]]
        code, _, err, _, messages = self.cli(['--chat'], rows, stdin='first\nfailed\nthird\n/reset\nfourth\n\n')
        self.assertEqual(code, 0)
        self.assertIn('senza testo visibile', err)
        self.assertEqual(messages[2], [{'role': 'user', 'content': 'first'},
                                       {'role': 'assistant', 'content': 'answer'},
                                       {'role': 'user', 'content': 'third'}])
        self.assertEqual(messages[3], [{'role': 'user', 'content': 'fourth'}])

    def test_context_limit_from_binary_when_missing_from_checkpoint(self):
        del self.config['text_config']['model_max_length']
        self.write_config()
        code, _, err, requests, _ = self.cli(['--prompt', 'thinking prompt'], [[SECRET, SECRET]],
                                           native_info='{"context_limit": 5}')
        self.assertEqual((code, requests), (1, [([1, THINK, SPACE], 2)]))
        self.assertIn('budget di 2 token', err)

    def test_text_metadata_precedence_and_dense_path(self):
        self.assertEqual(read_text_spec(self.folder).stop_ids, (STOP,))
        self.config.update(eos_token_id=9)
        self.write_config()
        self.assertEqual(read_text_spec(self.folder).stop_ids, (9,))
        metadata = self.folder / 'generation_config.json'
        metadata.write_text(json.dumps({'eos_token_id': [9] * 8 + [STOP]}))
        self.assertEqual(read_text_spec(self.folder).stop_ids, (9,))
        metadata.write_text(json.dumps({'eos_token_id': 10}))
        self.assertEqual(read_text_spec(self.folder).stop_ids, (10,))
        self.config = {'model_type': 'qwen2', 'hidden_size': 16, 'intermediate_size': 16, 'num_attention_heads': 1,
                       'num_key_value_heads': 1, 'num_hidden_layers': 1, 'hidden_act': 'silu', 'rms_norm_eps': 1e-6,
                       'vocab_size': 32, 'max_position_embeddings': 512, 'eos_token_id': 9,
                       'text_config': {'vocab_size': 7, 'model_max_length': 4}}
        self.write_config()
        self.assertEqual(read_spec(self.folder).stop_ids, (10,))
        self.assertEqual(read_text_spec(self.folder).context, 512)
        self.assertEqual(self.cli(['--prompt', 'hello'], [[ANSWER, 10]])[:2], (0, 'answer\n'))


if __name__ == '__main__':
    unittest.main()
