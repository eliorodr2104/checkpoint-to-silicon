#!/usr/bin/env python3
"""Verify session framing, approvals and tool replay with a small native-protocol fixture."""

from io import BytesIO, StringIO
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend.chat import session
from frontend.chat.run import Engine
from frontend.chat.template import encode_tool_messages
from frontend.chat.workspace_tools import WorkspaceTools
from tools.model_spec import TextSpec


CONTROLS = dict(zip(session.REQUIRED, (200001, 200004, 200008, 200049, 200010, 200006,
                                      200000, 200003, 200002, 200024)))
BY_TOKEN = {i: mark for mark, i in CONTROLS.items()}
NONCE = '01' * 16
VOCAB = 200058


class FixtureTokenizer:
    encode_special_tokens = False

    @classmethod
    def from_file(cls, _):
        return cls()

    def get_added_tokens_decoder(self):
        return {token: SimpleNamespace(content=mark, special=True) for token, mark in BY_TOKEN.items()}

    def get_vocab(self, *, with_added_tokens):
        assert not with_added_tokens
        return {chr(i): i for i in range(128)}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        parts = re.split(r'(<\|[a-z_]+\|>)', text)
        ids = []
        for part in parts:
            ids.extend([CONTROLS[part]] if part in CONTROLS and not self.encode_special_tokens else map(ord, part))
        return SimpleNamespace(ids=ids)

    def decode(self, ids, *, skip_special_tokens):
        return ''.join(('' if skip_special_tokens else BY_TOKEN[i]) if i in BY_TOKEN else chr(i) for i in ids)


def frame(verb, text=''):
    return f'{verb}\t{text.encode().hex()}\n'.encode()


def events(stream, *, telemetry=False):
    result = []
    for line in stream.getvalue().splitlines():
        event, text = line.split('\t', 1)
        text = bytes.fromhex(text).decode()
        if not telemetry and event in ('THINK', 'CONTEXT'):
            continue
        if event in ('TEXT', 'THINK') and result and result[-1][0] == event and text and result[-1][1]:
            result[-1] = event, result[-1][1] + text
        else:
            result.append((event, text))
    return result


def formatted(messages):
    """Use the same role boundaries as the vendor fixture without a Jinja dependency."""
    out = []
    for message in messages:
        role = message['role'].replace('assistant', 'model')
        name = message.get('name', '')
        if message.get('reasoning_content'):
            out.append(f'<|message_{role}|>{session.THINK}{message["reasoning_content"]}{session.END}')
        if message['content']:
            out.append(f'<|message_{role}|>{name}{session.TEXT}{message["content"]}{session.END}')
        for call in message.get('tool_calls', ()):
            fn = call['function']
            value = json.dumps({'name': fn['name'], 'args': fn['arguments']}, separators=(',', ':')).replace('<', '\\u003c')
            out.append(f'{session.MODEL}{fn["name"]}{session.INVOKE}{value}{session.END}')
        if role == 'model':
            out.append(session.STOP)
    return ''.join(out)


def tool(name, args, *, header=True, end=True, stop=True):
    prefix = session.MODEL + name if header else ''
    return (prefix + session.INVOKE + json.dumps({'name': name, 'args': args}) +
            (session.END if end else '') + (session.STOP if stop else ''))


class SessionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.workspace = WorkspaceTools(self.folder)
        self.codec = FixtureTokenizer()

    def simulate(self, request, replies, *, tools=True, ordinary_output=False, metrics=()):
        rows = iter(replies)
        measurements = iter(metrics)
        captured = []
        self.generated = []
        self.before_metrics = []
        stdout = StringIO()
        def fake_request(engine, ids, max_tokens):
            self.assertEqual(engine.options, [])
            captured.append(ids)
            self.codec.encode_special_tokens = ordinary_output
            try:
                body = self.codec.encode(next(rows), add_special_tokens=False).ids
            finally:
                self.codec.encode_special_tokens = False
            self.assertLessEqual(len(body), max_tokens)
            if ordinary_output:
                body.append(CONTROLS[session.STOP])
            self.generated.append(body)
            report = dict(next(measurements, {}))
            if report:
                report.setdefault('prompt_tokens', len(ids))
            def lines():
                for i in body:
                    yield f'TOKEN {i}\n'
                self.before_metrics.append(events(stdout))
                yield f'METRICS {json.dumps(report)}\n'
            return lines(), None
        encode = lambda messages: encode_tool_messages(formatted, messages, self.codec, set(BY_TOKEN))
        chat = session.Chat(Engine('mock-decoder', []), self.codec, encode, TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],)),
                            4096, controls=CONTROLS,
                            workspace=self.workspace, tools=('list_files', 'read_file', 'write_file') if tools else ())
        with patch.object(Engine, 'request', fake_request), patch.object(session.secrets, 'token_hex', return_value=NONCE):
            session.run(session.Wire(BytesIO(request), stdout), chat)
        self.telemetry = events(stdout, telemetry=True)
        return events(stdout), captured, chat.messages

    def test_native_tool_result_then_visible_answer(self):
        f = self.folder / 'note.txt'
        f.write_text('before\n')
        prompt = 'Change the note, literal ' + session.INVOKE
        first = session.THINK + 'private' + session.END + tool('write_file', {'path': 'note.txt', 'content': 'new value\n'})
        last = session.MODEL + session.TEXT + 'Fatto.' + session.END + session.STOP
        wire = (frame('YES', 'stale-before-send') + frame('SEND', prompt) + frame('YES', 'stale-during-write') +
                frame('SEND', 'stale queued prompt') + frame('SET', 'ram 2') + frame('YES', NONCE) + frame('QUIT'))
        result, requests, messages = self.simulate(wire, [first, last])
        self.assertEqual([x[0] for x in result], ['ERROR', 'TOOL', 'CONFIRM', 'ERROR', 'ERROR', 'ERROR', 'TEXT', 'DONE'])
        self.assertEqual(result[-2:], [('TEXT', 'Fatto.'), ('DONE', '')])
        self.assertTrue(result[2][1].startswith(NONCE + '\n'))
        self.assertIn('+new value', result[2][1])
        self.assertEqual(f.read_text(), 'new value\n')
        self.assertEqual(len(requests), 2)
        self.assertFalse(any(event == 'TEXT' for event, _ in self.before_metrics[0]))
        self.assertEqual(self.before_metrics[1][-1], ('TEXT', 'Fatto.'))
        self.assertNotIn(CONTROLS[session.INVOKE], requests[0])
        self.assertIn(prompt, self.codec.decode(requests[0], skip_special_tokens=True))
        self.assertEqual(requests[1].count(CONTROLS[session.INVOKE]), 1)
        self.assertIn('Wrote note.txt', self.codec.decode(requests[1], skip_special_tokens=False))
        self.assertEqual([m['role'] for m in messages], ['user', 'assistant', 'tool', 'assistant'])
        self.assertNotIn('private', ''.join(text for _, text in result))
        self.assertEqual(''.join(body for kind, body in self.telemetry if kind == 'THINK'), 'private')
        self.assertEqual([body for kind, body in self.telemetry if kind == 'THINK' and not body], [''])
        counts = [payload for kind, payload in self.telemetry if kind == 'CONTEXT']
        expected = []
        for ids, generated in zip(requests, self.generated):
            used = len(ids)
            extra = sum(token != CONTROLS[session.STOP] for token in generated)
            reported = list(range(used, used + extra + 1, session.CONTEXT_INTERVAL))
            if reported[-1] != used + extra:
                reported.append(used + extra)
            expected.extend(f'{count} 4096' for count in reported)
        self.assertEqual(counts, expected)

    def test_tool_result_control_markers_are_ordinary_data(self):
        (self.folder / 'note.txt').write_text(session.MODEL + session.INVOKE + session.END)
        call = tool('read_file', {'path': 'note.txt'}, header=False)
        result, requests, _ = self.simulate(frame('SEND', 'read the note'), [call, 'Visible' + session.STOP])
        self.assertEqual([e for e, _ in result], ['TOOL', 'TEXT', 'DONE'])
        # A single INVOKE control token belongs to assistant history. The file's identical literal is ordinary BPE.
        self.assertEqual(requests[1].count(CONTROLS[session.INVOKE]), 1)
        self.assertIn(session.INVOKE, self.codec.decode(requests[1], skip_special_tokens=True))

    def test_stats_use_native_fresh_prefill_and_emitted_decode_across_tools(self):
        (self.folder / 'note.txt').write_text('Read this.')
        call = tool('read_file', {'path': 'note.txt'})
        text = session.TEXT + 'Done.' + session.END + session.STOP
        readings = [dict(reused_tokens=7, prefill_ms=100, decode_ms=400, decode_steps=1),
                    dict(reused_tokens=11, prefill_ms=300, decode_ms=100, decode_steps=1)]
        result, calls, _ = self.simulate(frame('SEND', 'Read my file'), [call, text], metrics=readings)
        fresh = sum(len(ids) - m['reused_tokens'] for ids, m in zip(calls, readings))
        decoded = sum(len(body) - 1 for body in self.generated)
        summary = f'Prefill {fresh} tok · {fresh / .4:.1f} tok/s   Decode {decoded} tok · {decoded / .5:.1f} tok/s'
        self.assertEqual(result[-3:], [('TEXT', 'Done.'), ('STATS', summary), ('DONE', '')])
        self.assertEqual(len([v for k, v in result if k == 'STATS']), 1)

    def test_stats_missing_and_zero_phases_remain_distinct(self):
        reply = SimpleNamespace(tokens=[CONTROLS[session.STOP]], metrics={'prompt_tokens': 8, 'reused_tokens': 8,
                                                                        'prefill_ms': 0, 'decode_ms': 0})
        stats = session.TurnStats()
        self.assertEqual(stats.text(), '')
        stats.record(reply)
        self.assertEqual(stats.text(), 'Prefill 0 tok   Decode 0 tok')
        stats.record(SimpleNamespace(tokens=[17, CONTROLS[session.STOP]],
                                     metrics={'prompt_tokens': 8, 'prefill_ms': 0, 'decode_ms': 2}))
        self.assertEqual(stats.text(), 'Decode 1 tok · 500.0 tok/s')

    def test_plain_json_and_literal_tool_markers_stay_visible(self):
        text = tool('write_file', {'path': 'no.txt', 'content': 'never'})
        result, _, _ = self.simulate(frame('SEND', 'Explain a tool call'), [text], ordinary_output=True)
        self.assertEqual(result, [('TEXT', text), ('DONE', '')])
        self.assertFalse((self.folder / 'no.txt').exists())

    def test_incomplete_nested_unknown_or_disabled_tool_calls(self):
        args = {'path': 'no.txt', 'content': 'never'}
        for raw, tools in ((tool('write_file', args, end=False), True),
                           (tool('write_file', args, stop=False), True),
                           (session.TEXT + tool('write_file', args, header=False), True),
                           (tool('shell', {'command': 'echo'}), True),
                           (tool('write_file', args), False)):
            with self.subTest(raw=raw, tools=tools):
                result, _, history = self.simulate(frame('SEND', 'prompt'), [raw], tools=tools)
                self.assertEqual([e for e, _ in result], ['ERROR', 'DONE'])
                self.assertEqual(history, [])
                self.assertFalse((self.folder / 'no.txt').exists())

    def test_decline_current_proposal_and_eof_never_authorize(self):
        call = tool('write_file', {'path': 'file.txt', 'content': 'declined'})
        result, requests, _ = self.simulate(frame('SEND', 'write') + frame('NO', NONCE), [call, 'Declined.' + session.STOP])
        self.assertEqual([e for e, _ in result], ['TOOL', 'CONFIRM', 'TEXT', 'DONE'])
        self.assertIn('Write declined.', self.codec.decode(requests[1], skip_special_tokens=False))
        result, requests, _ = self.simulate(frame('SEND', 'write'), [call])
        self.assertEqual([e for e, _ in result], ['TOOL', 'CONFIRM', 'DONE'])
        self.assertEqual(len(requests), 1)
        self.assertFalse((self.folder / 'file.txt').exists())

    def test_tool_budget_resets_at_each_send(self):
        call = tool('list_files', {})
        result, requests, _ = self.simulate(frame('SEND', 'list') + frame('SEND', 'again'),
                                            [*([call] * (session.MAX_CALLS + 2)), 'Done.' + session.STOP])
        self.assertEqual([e for e, _ in result].count('TOOL'), session.MAX_CALLS + 1)
        self.assertEqual([e for e, _ in result].count('ERROR'), 1)
        self.assertEqual([e for e, _ in result].count('DONE'), 2)
        self.assertEqual(len(requests), session.MAX_CALLS + 3)

    def test_text_profile_and_native_context_use_default_or_explicit_cap(self):
        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        model = self.folder / 'config.json'
        model.write_text('{"model_type":"qwen2"}')
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        info = SimpleNamespace(stdout=json.dumps({'vocab_size': spec.vocab, 'stop_ids': spec.stop_ids, 'context_limit': 512}))
        for initial in ({}, {'MODEL_MEMORY': '640M'}):
            with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
                  patch.dict(session.os.environ, initial, clear=True),
                  patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
                  patch.object(session.subprocess, 'run', return_value=info) as inspect):
                chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
            self.assertEqual(chat.engine.options, [])
            self.assertEqual(chat.context, 512)
            self.assertEqual(chat.tools, set())
            expected = initial.get('MODEL_MEMORY', '3G')
            self.assertEqual(chat.engine.environment['env']['MODEL_MEMORY'], expected)
            self.assertEqual(inspect.call_args.kwargs['env']['MODEL_MEMORY'], expected)

    def test_effort_reaches_both_inkling_renderers_and_qwen4_profile(self):
        from frontend.chat import qwen4
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        files['tokenizer_config.json'].write_text('{}')
        inkling = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        qwen = TextSpec(248320, 4096, (248046,))

        class QwenTokenizer(FixtureTokenizer):
            def get_added_tokens_decoder(self):
                return {i: SimpleNamespace(content=mark, special=True) for i, mark in
                        ((248045, qwen4.START), (248046, qwen4.END), (248068, qwen4.THINK), (248069, qwen4.DONE))}

        for requested, expected in ((None, 'none'), ('low', 'low')):
            with self.subTest(inkling_effort=requested):
                info = SimpleNamespace(stdout=json.dumps({'vocab_size': inkling.vocab, 'context_limit': 512}))
                env = {} if requested is None else {'C2SI_CHAT_EFFORT': requested}
                with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer),
                                               'jinja2': SimpleNamespace(TemplateError=RuntimeError)}),
                      patch.dict(session.os.environ, env, clear=True),
                      patch.object(session, 'chat_assets', return_value=(files, False, None, inkling)),
                      patch.object(session.subprocess, 'run', return_value=info),
                      patch.object(session, 'tool_renderer', return_value=(None, ())) as detect,
                      patch.object(session, 'template_files', return_value=formatted) as render):
                    session.open_chat(self.folder / 'native', self.folder, self.folder)
                self.assertEqual(detect.call_args.args[-1], expected)
                self.assertEqual(render.call_args.args[-1], expected)

        info = SimpleNamespace(stdout=json.dumps({'vocab_size': qwen.vocab, 'context_limit': 512}))
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=QwenTokenizer)}),
              patch.object(session, 'chat_assets', return_value=(files, False, qwen4.PROFILE, qwen)),
              patch.object(session.subprocess, 'run', return_value=info)):
            for requested, expected in ((None, 'high'), ('off', 'off'), ('xhigh', 'xhigh'), ('none', None)):
                with self.subTest(qwen_effort=requested):
                    env = {} if requested is None else {'C2SI_CHAT_EFFORT': requested}
                    with patch.dict(session.os.environ, env, clear=True), patch.object(qwen4, 'encode') as encode:
                        if expected is None:
                            with self.assertRaisesRegex(ValueError, 'Qwen4 reasoning effort'):
                                session.open_chat(self.folder / 'native', self.folder, self.folder)
                            continue
                        chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
                        chat.encode([{'role': 'user', 'content': 'Question'}])
                        segments = encode.call_args.args[-1]
                        self.assertIn(f'Reasoning effort is set to {expected}.', [s.text for s in segments])
                        self.assertEqual(segments[-1].text, qwen4.DONE if requested == 'off' else qwen4.THINK)

    def test_text_only_reply_streams_before_native_metrics_once(self):
        source, output = BytesIO(frame('SEND', 'plain') + frame('QUIT')), StringIO()
        wire = session.Wire(source, output)
        tok = self.codec
        tok.get_added_tokens_decoder = lambda: {CONTROLS[session.STOP]: SimpleNamespace(content=session.STOP, special=True)}
        chat = session.Chat(Engine('mock-decoder', []), tok, lambda _: [ord('p')],
                            TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],)), 4096, controls={session.STOP: CONTROLS[session.STOP]})
        def fake_request(*_):
            def lines():
                for char in 'Hello':
                    yield f'TOKEN {ord(char)}\n'
                self.assertEqual(events(output), [('TEXT', 'Hello')])
                yield f'TOKEN {CONTROLS[session.STOP]}\n'
                yield 'METRICS {}\n'
            return lines(), None
        with patch.object(Engine, 'request', fake_request):
            session.run(wire, chat)
        self.assertEqual(events(output), [('TEXT', 'Hello'), ('DONE', '')])
        self.assertEqual([body for kind, body in events(output, telemetry=True) if kind == 'CONTEXT'], ['1 4096', '6 4096'])

    def test_qwen_think_from_prompt_visible_while_decoding_no_stderr(self):
        from frontend.chat import qwen4
        fixture = json.loads((ROOT / 'tests/fixtures/qwen4-chat.json').read_text())
        ids = fixture['ids']
        marks = {qwen4.THINK: 248068, qwen4.DONE: 248069, qwen4.START: 248045, qwen4.END: 248046,
                 session.TOOL_START: 240, session.TOOL_END: 241}
        self.assertEqual(ids[-1], marks[qwen4.THINK])
        by_token = {value: name for name, value in marks.items()}
        self.codec.get_added_tokens_decoder = lambda: {
            i: SimpleNamespace(content=name, special=name.startswith('<|')) for i, name in by_token.items()}
        self.codec.decode = lambda ids, *, skip_special_tokens: ''.join(by_token[i] if i in by_token else chr(i) for i in ids)
        controls = session.control_tokens(self.codec, 248320)
        self.assertEqual(controls, marks)  # Paired non-special added delimiters are recognized, too.
        output, stderr = StringIO(), StringIO()
        chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: ids,
                            TextSpec(248320, 512, (marks[qwen4.END],)), 512, controls=controls, templated=True)
        first, rest = 'Check input first.', ' Then answer.'
        thinking = first + rest
        answer = 'Done.'
        body = [*map(ord, first), marks[session.TOOL_START], *map(ord, '{"private":42}'),
                marks[session.TOOL_END], *map(ord, rest), marks[qwen4.DONE], *map(ord, answer), marks[qwen4.END]]

        def fake_request(*_):
            def lines():
                for token in body:
                    yield f'TOKEN {token}\n'
                before = events(output, telemetry=True)
                self.assertEqual(''.join(v for k, v in before if k == 'THINK'), thinking)
                self.assertEqual([v for k, v in before if k == 'THINK' and not v], [''])
                self.assertEqual(before[:2], [('CONTEXT', f'{len(ids)} 512'), ('THINK', '')])
                self.assertEqual(''.join(v for k, v in before if k == 'TEXT'), answer)
                self.assertTrue(any(k == 'CONTEXT' and int(v.split()[0]) > len(ids) for k, v in before))
                yield 'METRICS {}\n'
            return lines(), None

        with patch.object(Engine, 'request', fake_request), redirect_stderr(stderr):
            session.run(session.Wire(BytesIO(frame('SEND', 'ask')), output), chat)
        self.assertEqual(stderr.getvalue(), '')
        transcript = events(output, telemetry=True)
        self.assertEqual(''.join(v for k, v in transcript if k == 'THINK'), thinking)
        self.assertEqual(events(output), [('TEXT', answer), ('DONE', '')])
        self.assertEqual(transcript[-2], ('CONTEXT', f'{len(ids) + len(body) - 1} 512'))
        self.assertEqual(chat.messages[-1]['reasoning_content'], thinking)

    def test_text_without_reserved_pair_does_not_infer_thinking(self):
        tok = self.codec
        original_vocab = tok.get_vocab
        tok.get_vocab = lambda **kwargs: {**original_vocab(**kwargs), '<think>': 200}
        tok.get_added_tokens_decoder = lambda: {200: SimpleNamespace(content='<think>', special=False),
                                                201: SimpleNamespace(content='thinking_warning', special=True)}
        controls = session.control_tokens(tok, VOCAB)
        self.assertEqual(controls, {'thinking_warning': 201})
        chat = session.Chat(Engine('mock-decoder', []), tok, lambda _: [200], TextSpec(VOCAB, 32, ()),
                            32, controls=controls, templated=True)
        result = StringIO()
        with patch.object(Engine, 'request', return_value=(iter(('TOKEN 65\n', 'METRICS {}\n')), None)):
            session.run(session.Wire(BytesIO(frame('SEND', 'ask')), result), chat)
        self.assertEqual(events(result, telemetry=True),
                         [('CONTEXT', '1 32'), ('TEXT', 'A'), ('CONTEXT', '2 32'), ('DONE', '')])

    def test_full_and_excess_prompt_report_exact_count_without_native_request(self):
        for count in (8, 9):
            with self.subTest(count=count):
                chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: [1] * count,
                                    TextSpec(VOCAB, 8, ()), 8, controls={})
                out = StringIO()
                with patch.object(Engine, 'request') as request:
                    session.run(session.Wire(BytesIO(frame('SEND', 'ask')), out), chat)
                    request.assert_not_called()
                self.assertEqual(events(out, telemetry=True), [('CONTEXT', f'{count} 8'),
                    ('ERROR', 'The prompt needs a matching vocabulary and free context.'), ('DONE', '')])

    def test_decode_protocol_failure_still_reports_last_valid_count(self):
        chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: [24] * 2,
                            TextSpec(VOCAB, 8, ()), 8, controls={})
        out = StringIO()
        with patch.object(Engine, 'request', return_value=(iter(('TOKEN 65\n', f'TOKEN {VOCAB}\n')), None)):
            session.run(session.Wire(BytesIO(frame('SEND', 'ask')), out), chat)
        timeline = events(out, telemetry=True)
        self.assertEqual(timeline[:3], [('CONTEXT', '2 8'), ('TEXT', 'A'), ('CONTEXT', '3 8')])
        self.assertEqual([k for k, _ in timeline[-2:]], ['ERROR', 'DONE'])

    def test_ready_names_the_selected_bundle_and_quit_without_generation(self):
        for filename, label, tools in (('bin', self.folder.name, {'read_file'}), ('custom', 'custom', set())):
            output = StringIO()
            chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: [1], TextSpec(VOCAB, 4096, ()),
                                4096, controls={}, tools=tools)
            chat.ram_max = 16
            args = ['--binary', str(self.folder / filename), '--model', str(self.folder / 'chat-metadata'),
                    '--workspace', str(self.folder)]
            with (patch.object(session, 'open_chat', return_value=chat),
                  patch.object(sys, 'stdin', SimpleNamespace(buffer=BytesIO(frame('QUIT')))), redirect_stdout(output)):
                self.assertEqual(session.main(args), 0)
            mode = 'project tools' if tools else 'text only'
            self.assertEqual(events(output, telemetry=True), [('READY', f'{label} · {mode}'),
                ('SETTINGS', 'effort - -\nram 3221225472 16\ncontext 4096 4096'), ('CONTEXT', '0 4096')])

    def test_effort_and_context_updates_are_atomic_and_keep_history(self):
        def renderer(mode):
            if mode == 'off':
                raise ValueError('incompatible template')
            size = 8 if mode == 'high' else 4
            return (lambda _: [2] * size), ()

        initial, _ = renderer('low')
        chat = session.Chat(Engine('mock-decoder', []), self.codec, initial, TextSpec(VOCAB, 12, ()), 12, controls={},
                            effort='low', effort_options=('low', 'high', 'off'), render_effort=renderer)
        history = [{'role': 'user', 'content': 'Question'}, {'role': 'assistant', 'content': 'Answer'}]
        chat.messages = history.copy()
        chat.ram_max = 16
        out = StringIO()
        commands = [('context', '6'), ('effort', 'high'), ('context', '10'), ('effort', 'high'),
                    ('effort', 'off'), ('context', '24'), ('context', '0')]
        request = b''.join(frame('SET', f'{k} {v}') for k, v in commands)
        with patch.object(Engine, 'request') as native:
            session.run(session.Wire(BytesIO(request), out), chat)
        native.assert_not_called()
        self.assertEqual(chat.messages, history)
        self.assertEqual((chat.effort, chat.context, chat.used), ('high', 10, 8))
        parts = events(out, telemetry=True)
        self.assertEqual([body for kind, body in parts if kind == 'CONTEXT'], ['4 6', '4 10', '8 10'])
        self.assertEqual([kind for kind, _ in parts], ['SETTINGS', 'CONTEXT', 'DONE', 'ERROR', 'SETTINGS', 'DONE',
            'SETTINGS', 'CONTEXT', 'DONE', 'SETTINGS', 'CONTEXT', 'DONE', 'ERROR', 'SETTINGS', 'DONE',
            'ERROR', 'SETTINGS', 'DONE', 'ERROR', 'SETTINGS', 'DONE'])
        self.assertIn(('ERROR', 'The existing conversation uses 8 tokens and needs space for a reply.'), parts)
        self.assertIn(('ERROR', 'incompatible template'), parts)
        self.assertIn(('SETTINGS', 'effort high low,high,off\nram 3221225472 16\ncontext 10 12'), parts)

    def test_incompatible_ram_and_unsupported_effort_do_not_update_engine(self):
        chat = session.Chat(Engine('mock-decoder', [], env={'MODEL_MEMORY': '640M'}), self.codec, lambda _: [1],
                            TextSpec(VOCAB, 64, ()), 64, controls={}, weights_bytes=2 * session.GIB)
        chat.ram_max = 4
        out = StringIO()
        with patch.object(chat.engine, 'close') as close:
            session.run(session.Wire(BytesIO(b''.join(frame('SET', value) for value in
                ('ram 5', 'ram 1', 'ram 0', 'ram 2.5', 'effort high'))), out), chat)
        close.assert_not_called()
        self.assertEqual(chat.engine.environment['env']['MODEL_MEMORY'], '640M')
        self.assertEqual([body for kind, body in events(out) if kind == 'SETTINGS'],
                         ['effort - -\nram 671088640 4\ncontext 64 64'] * 5)

    def test_ram_is_lazy_and_failed_native_start_keeps_transcript(self):
        script = self.folder / 'serve.py'
        log = self.folder / 'budgets'
        script.write_text(
            'import os, sys\n'
            f'with open({str(log)!r}, "a") as out:\n'
            '    print(os.environ["MODEL_MEMORY"], file=out)\n'
            'if os.environ["MODEL_MEMORY"] == "1G":\n'
            '    print("MODEL_MEMORY: decoder workspace needs more", file=sys.stderr)\n'
            '    sys.exit(75)\n'
            'for line in sys.stdin:\n'
            '    assert line.startswith("generate ")\n'
            '    assert sys.stdin.readline().startswith("1 ")\n'
            '    print("TOKEN 65", flush=True)\n'
            '    print("METRICS {}", flush=True)\n')
        popen = subprocess.Popen

        def fixture(args, **kwargs):
            self.assertEqual(args, ['mock-decoder', 'serve'])
            return popen([sys.executable, script], **kwargs)

        engine = session.SessionEngine('mock-decoder', env=dict(os.environ, MODEL_MEMORY='3G'))
        self.addCleanup(engine.close, timeout=3)
        chat = session.Chat(engine, self.codec, lambda _: [1], TextSpec(VOCAB, 64, ()), 64, controls={})
        chat.ram_max = 8
        out = StringIO()
        with patch.object(session.subprocess, 'Popen', side_effect=fixture) as native:
            session.run(session.Wire(BytesIO(frame('SET', 'ram 2')), out), chat)
            native.assert_not_called()
            commands = (('SEND', 'first'), ('SET', 'ram 1'), ('SEND', 'failed'), ('SET', 'ram 4'), ('SEND', 'second'))
            session.run(session.Wire(BytesIO(b''.join(frame(k, v) for k, v in commands)), out), chat)
        self.assertEqual(log.read_text().splitlines(), ['2G', '1G', '4G'])
        self.assertIn(('ERROR', 'MODEL_MEMORY: decoder workspace needs more'), events(out))
        self.assertEqual([m['content'] for m in chat.messages], ['first', 'A', 'second', 'A'])


if __name__ == '__main__':
    unittest.main()
