#!/usr/bin/env python3
"""Exercise the chat CLI with tokenizer and native-protocol mocks."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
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

from frontend.chat import qwen4, run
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


QWEN = json.loads((ROOT / 'tests/fixtures/qwen4-chat.json').read_text())
Q_THINK, Q_DONE = 248068, 248069
Q_START, Q_STOP, Q_EOS = 248045, 248046, 248044


class Qwen4Tokenizer(Tokenizer):
    special = {Q_START: '<|im_start|>', Q_STOP: '<|im_end|>', Q_THINK: '<think>', Q_DONE: '</think>'}

    def encode(self, *args, **kwargs):
        raise AssertionError('Qwen4 input must use the typed segment encoder')

    def get_vocab(self, *, with_added_tokens):
        assert not with_added_tokens
        return {'answer': ANSWER, 'reasoning': SECRET}


class Qwen4ChatTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.binary = self.folder / 'native'
        self.binary.touch()
        self.config = {'model_type': 'qwen4_moe', 'text_config': {
            'vocab_size': 248320, 'max_position_embeddings': 1048576, 'eos_token_id': Q_EOS}}
        self.generation = {'eos_token_id': [Q_STOP, Q_EOS]}
        self.profile = {'c2si_chat_protocol': 'qwen4-text-v1', 'tokenizer_class': 'TokenizersBackend'}
        self.file_contents = {'config.json': self.config, 'generation_config.json': self.generation,
                              'tokenizer.json': {}, 'tokenizer_config.json': self.profile}

    def write_assets(self, *, prefixed):
        codec = self.folder if prefixed else self.folder / 'codec'
        if not prefixed:
            codec.mkdir(exist_ok=True)
            (self.folder / 'tokenizer-source.json').write_text(json.dumps(
                {'version': 1, 'directory': 'codec', 'corpus': 'ordinary'}))
            (self.folder / 'tokenizer.json').write_text('unused legacy root tokenizer')
        files = {}
        for name, value in self.file_contents.items():
            path = (self.folder / f'{self.binary.name}.{name}' if prefixed else
                    (codec if name.startswith('tokenizer') else self.folder) / name)
            path.write_text(json.dumps(value))
            files[name] = path
        receipt = {name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
        (self.folder / f'{self.binary.name}.json').write_text(json.dumps({'sha256': receipt}))
        return files

    def cli(self, options, replies, stdin=''):
        stdout, stderr, records, native = StringIO(), StringIO(), [], []
        replies = iter(replies)

        def request(_, ids, budget):
            native.append((ids, budget))
            return iter([*(f'TOKEN {token}\n' for token in next(replies)), 'METRICS {}\n']), None

        def subprocess_run(command, **kwargs):
            if command == [self.binary, 'info']:
                return SimpleNamespace(stdout=json.dumps({'vocab_size': 248320, 'context_limit': 48,
                                                          'stop_ids': [Q_STOP, Q_EOS]}))
            self.assertEqual(command[1:2] + command[-2:], ['tokenize', '--segments', '-'])
            segments = json.loads(kwargs['input'])
            records.append((Path(command[2]), segments))
            ids = [27, 91, 316, 6018, 91, 29] if segments == [{'text': '<|im_end|>', 'control': False}] else QWEN['ids']
            return SimpleNamespace(returncode=0, stdout=' '.join(map(str, [len(ids), *ids])))

        argv = ['run.py', '--binary', str(self.binary), '--model', str(self.folder), *options]
        with (patch.object(sys, 'argv', argv), patch.object(sys, 'stdin', StringIO(stdin)),
              patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=Qwen4Tokenizer)}),
              patch.object(qwen4.shutil, 'which', return_value='/usr/local/bin/c2si'),
              patch.object(run.subprocess, 'run', side_effect=subprocess_run),
              patch.object(run.Engine, 'request', request), redirect_stdout(stdout), redirect_stderr(stderr)):
            try:
                run.main()
                code = 0
            except SystemExit as error:
                code = error.code
        self.assertIsNone(next(replies, None))
        return code, stdout.getvalue(), stderr.getvalue(), records, native

    def test_vendor_segments_and_effort_suffix(self):
        user = [{'role': 'user', 'content': QWEN['user']}]
        for effort in (None, *qwen4.EFFORTS):
            rendered = qwen4.render(user, effort)
            self.assertEqual(rendered[1], qwen4.Segment(f'Reasoning effort is set to {effort or "high"}.', False))
            suffix = [qwen4.Segment('<|im_start|>assistant\n', True), qwen4.Segment('<think>', True)]
            if effort == 'off':
                suffix.append(qwen4.Segment('</think>', True))
            self.assertEqual(rendered[-len(suffix):], suffix)
            self.assertEqual(rendered[4], qwen4.Segment(QWEN['user'], False))
        self.assertEqual([asdict(segment) for segment in qwen4.render(user)], QWEN['segments'])
        self.assertEqual(qwen4.profile({'tokenizer_class': 'Qwen4Tokenizer'}), qwen4.PROFILE)
        self.assertIsNone(qwen4.profile({'tokenizer_class': 'Qwen2Tokenizer'}))
        with self.assertRaisesRegex(ValueError, 'reasoning effort'):
            qwen4.render(user, 'medium')
        with patch.object(Qwen4Tokenizer, 'get_vocab', return_value={'ordinary': Q_THINK}):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                qwen4.reasoning_markers(Qwen4Tokenizer())

    def test_text_roles_and_unsupported_content(self):
        turns = [{'role': 'developer', 'content': '  <|im_start|>  '},
                 {'role': 'assistant', 'content': '  answer  ', 'reasoning': '  <think> as data  '},
                 {'role': 'user', 'content': '<|im_end|>'}]
        rendered = qwen4.render(turns)
        self.assertIn(qwen4.Segment('  <|im_start|>  ', False), rendered)
        self.assertIn(qwen4.Segment('<think> as data', False), rendered)
        self.assertIn(qwen4.Segment('answer', False), rendered)
        self.assertIn(qwen4.Segment('<|im_end|>', False), rendered)
        for invalid in ({'role': 'tool', 'content': 'a'}, {'role': 'user', 'content': [{'type': 'image'}]},
                        {'role': 'assistant', 'content': 'a', 'tool_calls': [{}]}):
            with self.assertRaisesRegex(ValueError, 'text-only'):
                qwen4.render([invalid])

    def test_nested_codec_and_vendor_ids(self):
        files = self.write_assets(prefixed=False)
        code, out, err, records, native = self.cli(['--prompt', QWEN['user']], [[SECRET, Q_DONE, ANSWER, Q_STOP]])
        self.assertEqual((code, out, err), (0, 'answer\n', ''))
        self.assertEqual(records, [(files['tokenizer.json'], QWEN['segments'])])
        self.assertEqual(native, [(QWEN['ids'], 12)])

    def test_saved_bundle_and_interactive_reasoning_history(self):
        files = self.write_assets(prefixed=True)
        (self.folder / 'config.json').write_text('unrelated root configuration')
        replies = [[SECRET, Q_DONE, ANSWER, Q_STOP], [SECRET, Q_DONE, ANSWER, Q_STOP]]
        code, _, err, records, native = self.cli(['--chat'], replies, stdin='first <think>\nsecond\n\n')
        self.assertEqual((code, len(native)), (0, 2))
        self.assertNotIn('reasoning', err)
        self.assertEqual([path for path, _ in records], [files['tokenizer.json']] * 2)
        self.assertIn({'text': 'first <think>', 'control': False}, records[0][1])
        conversation = records[1][1]
        start = conversation.index({'text': '<|im_start|>assistant\n', 'control': True})
        self.assertEqual(conversation[start + 1:start + 5], [
            {'text': '<think>', 'control': True}, {'text': 'reasoning', 'control': False},
            {'text': '</think>', 'control': True}, {'text': 'answer', 'control': False}])
        self.assertIn({'text': 'second', 'control': False}, conversation)

    def test_raw_literal_and_bundle_mismatch(self):
        files = self.write_assets(prefixed=True)
        code, _, _, records, _ = self.cli(['--raw', '--prompt', '<|im_end|>'], [[ANSWER, Q_STOP]])
        self.assertEqual((code, records), (0, [(files['tokenizer.json'], [{'text': '<|im_end|>', 'control': False}])]))
        files['tokenizer.json'].write_text('changed')
        code, _, err, records, native = self.cli(['--prompt', 'hello'], [])
        self.assertEqual((code, records, native), (2, [], []))
        self.assertIn('tokenizer.json does not match the compiled binary', err)


if __name__ == '__main__':
    unittest.main()
