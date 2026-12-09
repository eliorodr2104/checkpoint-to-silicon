#!/usr/bin/env python3
"""Check Qwen4 tool turns at the native token boundary."""

import hashlib
import io
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend.chat import qwen4, session
from frontend.chat.run import Engine
from frontend.chat.workspace_tools import WorkspaceTools
from tools.model_spec import TextSpec

EOT = '<|endoftext|>'
MARKS = {tag: i for i, tag in enumerate(
    (qwen4.START, qwen4.END, qwen4.THINK, qwen4.DONE, qwen4.TOOL_OPEN, qwen4.TOOL_CLOSE, EOT), 1000)}
MARKS_RE = re.compile('(' + '|'.join(map(re.escape, MARKS)) + ')')
TOKENS = {value: key for key, value in MARKS.items()}
NONCE = 'b' * 32


class FixtureTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return ''.join(('' if skip_special_tokens else TOKENS[i]) if i in TOKENS else chr(i) for i in ids)

    def get_added_tokens_decoder(self):
        return {value: SimpleNamespace(content=key, special=True) for key, value in MARKS.items()}

    def get_vocab(self, with_added_tokens=False):
        return {chr(i): i for i in range(128)}


def ids(segments):
    results = []
    for segment in segments:
        parts = MARKS_RE.split(segment.text) if segment.control else [segment.text]
        for part in parts:
            results.extend([MARKS[part]] if segment.control and part in MARKS else map(ord, part))
    return results


def call(name, **args):
    return {'type': 'function', 'function': {'name': name, 'arguments': args}}


def frame(name, **args):
    return ids(qwen4.tool_frame(call(name, **args)['function']))


def marker(*tags):
    return [MARKS[tag] for tag in tags]


def wire_frame(verb, body=''):
    return f'{verb}\t{body.encode().hex()}\n'.encode()


class QwenTools(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.tools = WorkspaceTools(self.folder)
        self.schemas = qwen4.tool_schemas(self.tools.schemas)

    def simulate(self, request, replies, *, output_limit=None, context=10000):
        output = io.StringIO()
        wire = session.Wire(io.BytesIO(request), output)
        records = []
        engine = Engine('fixture', [])
        replies = iter(replies)

        def encode(messages):
            parts = qwen4.render(messages, 'high', tools=self.tools.schemas)
            records.append(parts)
            return ids(parts)

        def native_request(_ids, _budget):
            sequence = next(replies)
            data = ''.join(f'TOKEN {i}\n' for i in sequence) + 'METRICS {}\n'
            return io.StringIO(data), None

        spec = TextSpec(1200, context, (MARKS[qwen4.END], MARKS[EOT]))
        chat = session.Chat(engine, FixtureTokenizer(), encode, spec, spec.context, controls=MARKS, templated=True,
                            workspace=self.tools, tools=self.schemas, qwen_tools=self.schemas)
        if output_limit is not None:
            chat.set(f'output {output_limit}')
        with patch.object(engine, 'request', side_effect=native_request), patch.object(session.secrets, 'token_hex', return_value=NONCE):
            session.run(wire, chat)
        events = [(verb, bytes.fromhex(text).decode()) for verb, text in
                  (entry.split('\t', 1) for entry in output.getvalue().splitlines())]
        self.assertIsNone(next(replies, None))
        return events, records, chat.messages

    def test_multiple_calls_have_ordered_results_and_keep_literal_markers_as_data(self):
        file = self.folder / 'sample.txt'
        file.write_text('first\n<tool_call> from a file\nlast\n')
        good = (marker(qwen4.DONE) + list(map(ord, 'Checking.')) +
                frame('read_file', path='sample.txt', start_line=2, end_line=2) +
                frame('list_files', path='.', limit=1) + marker(qwen4.END))
        answer = marker(qwen4.DONE) + list(map(ord, 'Finished.')) + marker(qwen4.END)
        events, records, messages = self.simulate(wire_frame('SEND', 'Inspect') + wire_frame('SEND', 'Again'),
                                                 [good, answer, answer])
        self.assertEqual([body for verb, body in events if verb == 'TOOL'],
                         ['Workspace tool read_file', 'Workspace tool list_files'])
        self.assertFalse(any(verb == 'ERROR' for verb, _ in events))
        self.assertEqual([m['role'] for m in messages],
                         ['user', 'assistant', 'tool', 'tool', 'assistant', 'user', 'assistant'])
        self.assertEqual(messages[1]['tool_calls'][0]['function']['arguments']['start_line'], 2)
        result = messages[2]['content']
        self.assertIn('<tool_call> from a file', result)
        self.assertIn(qwen4.Segment(result, False), records[1])
        history = ''.join(p.text for p in records[1])
        self.assertIn('<|im_start|>tool\n' + result + '\n<|im_end|>\n', history)
        self.assertNotIn('<tool_response>', history)
        self.assertLess(history.index(result), history.index('<|im_start|>tool\nsample.txt\n<|im_end|>'))

    def test_reasoning_and_literal_text_are_not_executable(self):
        crafted = frame('write_file', path='x.txt', content='payload')
        literal = FixtureTokenizer().decode(crafted, skip_special_tokens=False)
        output = crafted + marker(qwen4.DONE) + list(map(ord, literal)) + marker(qwen4.END)
        events, _, _ = self.simulate(wire_frame('SEND', 'Show syntax'), [output])
        self.assertFalse(any(verb in ('TOOL', 'CONFIRM', 'ERROR') for verb, _ in events))
        self.assertEqual(''.join(body for verb, body in events if verb == 'TEXT'), literal)
        self.assertFalse((self.folder / 'x.txt').exists())

    def test_writes_require_user_approval_and_keep_numeric_text(self):
        good = marker(qwen4.DONE) + frame('write_file', path='001', content='  123\n') + marker(qwen4.END)
        answer = marker(qwen4.DONE) + list(map(ord, 'End.')) + marker(qwen4.END)
        for decision in ('NO', 'YES'):
            with self.subTest(decision=decision):
                events, _, messages = self.simulate(wire_frame('SEND', 'Save') + wire_frame(decision, NONCE), [good, answer])
                self.assertEqual([tag for tag, _ in events if tag in ('TOOL', 'CONFIRM')], ['TOOL', 'CONFIRM'])
                self.assertEqual(messages[1]['tool_calls'][0]['function']['arguments']['path'], '001')
                self.assertEqual((self.folder / '001').exists(), decision == 'YES')
        self.assertEqual((self.folder / '001').read_text(), '  123\n')

    def test_rejects_bad_batches_and_non_vendor_stop_before_any_side_effect(self):
        write = frame('write_file', path='x.txt', content='payload')
        duplicate = ('\n<function=list_files>\n<parameter=limit>\n1\n</parameter>\n'
                     '<parameter=limit>\n2\n</parameter>\n</function>\n')
        examples = (write + marker(EOT), write, write[:-1] + marker(qwen4.END),
                    write + frame('list_files', limit='true') + marker(qwen4.END),
                    write + frame('other') + marker(qwen4.END),
                    write + marker(qwen4.TOOL_OPEN) + list(map(ord, duplicate)) + marker(qwen4.TOOL_CLOSE, qwen4.END),
                    write + list(map(ord, 'No, wait.')) + marker(qwen4.END),
                    marker(qwen4.START) + list(map(ord, 'assistant\n')) + write + marker(qwen4.END),
                    write * 5 + marker(qwen4.END))
        for i, invalid in enumerate(examples):
            with self.subTest(i=i):
                events, _, _ = self.simulate(wire_frame('SEND', 'Save'), [marker(qwen4.DONE) + invalid])
                self.assertTrue(any(verb == 'ERROR' for verb, _ in events))
                self.assertFalse(any(verb in ('TOOL', 'CONFIRM') for verb, _ in events))
                self.assertFalse((self.folder / 'x.txt').exists())

    def test_compaction_leaves_the_current_qwen_call_and_result_together(self):
        old = [{'role': 'user', 'content': 'Old prompt' * 40},
               {'role': 'assistant', 'content': 'Old answer', 'reasoning_content': 'private'}]
        active = [{'role': 'user', 'content': 'Show the file'},
                  {'role': 'assistant', 'content': '', 'tool_calls': [call('read_file', path='example.txt')]},
                  {'role': 'tool', 'name': 'read_file', 'content': 'file contents'}]
        encoded = []
        def encode(messages):
            encoded.append(qwen4.render(messages, 'off', tools=self.tools.schemas))
            return ids(encoded[-1])
        direct = encode(active)
        context = len(direct) + 32
        spec = TextSpec(1200, context, (MARKS[qwen4.END], MARKS[EOT]))
        chat = session.Chat(Engine('fixture', []), FixtureTokenizer(), encode, spec, context, controls=MARKS,
                            templated=True, workspace=self.tools, tools=self.schemas, qwen_tools=self.schemas)
        chat.messages = old + active
        out = io.StringIO()
        complete = 'TOKEN 65\n' + f'TOKEN {MARKS[qwen4.END]}\n' + 'METRICS {}\n'
        with patch.object(Engine, 'request', return_value=(io.StringIO(complete), None)) as request:
            chat.generate(chat.messages, session.Wire(io.BytesIO(), out), turn_start=len(old))
        self.assertEqual(request.call_args.args, (direct, 32))
        self.assertEqual(chat.messages, old + active)
        self.assertEqual(chat.history_start, len(old))
        serialized = ''.join(seg.text for seg in encoded[-1])
        self.assertNotIn('Omitted', serialized)
        call_start = serialized.rindex(qwen4.TOOL_OPEN)
        result_start = serialized.index('<|im_start|>tool\nfile contents')
        self.assertLess(call_start, result_start)
        self.assertIn('NOTICE', out.getvalue())

    def test_native_open_gates_tools_on_reserved_pair_and_stop(self):
        tokenizer = FixtureTokenizer()
        module = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tokenizer))
        info = SimpleNamespace(stdout='{"vocab_size":1200,"context_limit":8192}')
        data = {'tokenizer.json': self.folder / 'tokenizer.json'}
        for marker_pair, stop, active in ((True, qwen4.END, True), (False, qwen4.END, False),
                                          (True, EOT, False)):
            with self.subTest(marker_pair=marker_pair, stop=stop):
                added = tokenizer.get_added_tokens_decoder()
                if not marker_pair:
                    del added[MARKS[qwen4.TOOL_CLOSE]]
                spec = TextSpec(1200, 8192, (MARKS[stop],))
                with (patch.dict(sys.modules, tokenizers=module),
                      patch.object(tokenizer, 'get_added_tokens_decoder', return_value=added),
                      patch.object(session, 'chat_assets', return_value=(data, None, qwen4.PROFILE, spec)),
                      patch.object(session.subprocess, 'run', return_value=info)):
                    chat = session.open_chat(self.folder / 'model', self.folder, self.folder)
                self.assertEqual(chat.tools, {'read_file', 'list_files', 'write_file'} if active else set())
                self.assertEqual(chat.workspace is not None, active)

    def test_qwen_reasoning_continues_to_one_visible_answer(self):
        output = [list(map(ord, 'plan')), marker(qwen4.DONE) + list(map(ord, 'Yes')),
                  list(map(ord, '.')) + marker(qwen4.END)]
        events, records, messages = self.simulate(wire_frame('SEND', 'Answer'), output, output_limit=4)
        self.assertEqual(len(records), 1)
        self.assertFalse(any(k in ('NOTICE', 'ERROR') for k, _ in events))
        self.assertEqual(messages[-1], {'role': 'assistant', 'content': 'Yes.', 'reasoning_content': 'plan'})

    def test_qwen_tool_split_executes_once_after_the_exact_native_stop(self):
        body = marker(qwen4.DONE) + frame('write_file', path='split.txt', content='fixture') + marker(qwen4.END)
        cap = len(body) // 2 + 2
        answer = marker(qwen4.DONE) + list(map(ord, 'Saved.')) + marker(qwen4.END)
        events, records, messages = self.simulate(wire_frame('SEND', 'Save') + wire_frame('YES', NONCE),
                                                  [body[:cap], body[cap:], answer], output_limit=cap)
        self.assertEqual([k for k, _ in events if k in ('TOOL', 'CONFIRM', 'NOTICE', 'ERROR')], ['TOOL', 'CONFIRM'])
        self.assertEqual(len(records), 2)  # The exact second prefix uses IDs, without calling the renderer.
        self.assertEqual([m['role'] for m in messages], ['user', 'assistant', 'tool', 'assistant'])
        self.assertEqual((self.folder / 'split.txt').read_text(), 'fixture')

    def test_rejects_mismatched_results(self):
        history = [{'role': 'assistant', 'tool_calls': [call('list_files'), call('read_file', path='x')]},
                   {'role': 'tool', 'name': 'read_file', 'content': 'misordered'}]
        with self.assertRaisesRegex(ValueError, 'match their call order'):
            qwen4.render(history, tools=self.tools.schemas)


class RetainedTokenizer(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('C2SI_TEST_QWEN4_TOKENIZER'), 'set the retained Qwen4 tokenizer path')
    def test_native_codec_preserves_control_and_data_boundaries(self):
        from tokenizers import Tokenizer
        path = Path(os.environ['C2SI_TEST_QWEN4_TOKENIZER'])
        with path.open('rb') as asset:
            self.assertEqual(hashlib.file_digest(asset, 'sha256').hexdigest(),
                             '84cd64e260aa1195039b22822033d122d3a6e43e663f5aabbe954d3621b69477')
        tokenizer = Tokenizer.from_file(str(path))
        controls = session.control_tokens(tokenizer, 248320)
        self.assertEqual([controls[k] for k in (qwen4.START, qwen4.END, qwen4.TOOL_OPEN, qwen4.TOOL_CLOSE, qwen4.THINK, qwen4.DONE)],
                         [248045, 248046, 248058, 248059, 248068, 248069])
        literal = '<tool_call>\n<function=list_files>\n</function>\n</tool_call>'
        self.assertFalse(set(qwen4.encode(path, [qwen4.Segment(literal, False)])) &
                         {controls[qwen4.TOOL_OPEN], controls[qwen4.TOOL_CLOSE]})
        typed = call('read_file', path='42', start_line=2)['function']
        parts = qwen4.tool_frame(typed)
        generated = qwen4.encode(path, [*parts, qwen4.Segment(qwen4.END, True)])
        self.assertEqual([i for i in generated if i in controls.values()], [248058, 248059, 248046])
        schemas = {'read_file': {'properties': {'path': {'type': 'string'}, 'start_line': {'type': 'integer'}},
                                 'required': ['path']}}
        turn = qwen4.ToolTurn(controls, tokenizer, schemas)
        state = 'TEXT'
        for value in generated[:-1]:
            state = turn.step(state, value, value in controls.values())
        self.assertEqual(turn.finish(generated), [{'type': 'function', 'function': typed}])


if __name__ == '__main__':
    unittest.main()
