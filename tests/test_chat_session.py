#!/usr/bin/env python3
"""Verify session framing, approvals and tool replay with a small native-protocol fixture."""

from io import BytesIO, StringIO
from contextlib import redirect_stderr, redirect_stdout
from itertools import count as ticks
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

from frontend.chat import experiments, session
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
        if not telemetry and event in ('THINK', 'CONTEXT', 'STATUS'):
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


# What `model info` of the promoted Qwen4-Mixed-16G bundle says, without its tuning tables.
QWEN4_INFO = {
    'kv': 4, 'kv_formats': 63, 'kv_spill_available': True, 'kv_spill_format': 5, 'kv_spill_default_hot_bytes': 1 << 30,
    'compact_kv_fixed_bytes': 2621440, 'compact_kv_group_bytes': 1341440, 'compact_kv_group_tokens': 128,
    'compact_greedy_q4': True, 'disk5_turn_reuse': True, 'disk5_aligned_replay': True, 'disk5_auto_prefix': True,
    'forward_lookup_available': True, 'forward_lookup_kv_formats': 33, 'forward_lookup_disk5_available': True,
    'legacy_lookup_disk5_available': False, 'ple_prefetch_available': True, 'expert_borrow_available': True,
    'expert_schedule_available': True, 'expert_projection_version': 2, 'qsa_available': False, 'qsa': False, 'dspark': False,
    'weights_bytes': 1789415680, 'expert_file_bytes': 14775812096, 'ple_file_bytes': 9234180576, 'layers': 40,
    'context_limit': 2048, 'vocab_size': 248320, 'stop_ids': [248046, 248044], 'sme': True, 'sme_tokens': 32,
    'gpu_hybrid': True, 'yarn_original': 0}


class SessionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.workspace = WorkspaceTools(self.folder)
        self.codec = FixtureTokenizer()

    def simulate(self, request, replies, *, tools=True, ordinary_output=False, metrics=(), output_limit=None):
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
                            workspace=self.workspace, tools=('ls', 'read', 'write') if tools else ())
        if output_limit is not None:
            chat.set(f'output {output_limit}')
        with patch.object(Engine, 'request', fake_request), patch.object(session.secrets, 'token_hex', return_value=NONCE):
            session.run(session.Wire(BytesIO(request), stdout), chat)
        self.telemetry = events(stdout, telemetry=True)
        return events(stdout), captured, chat.messages

    def test_compact_replaces_the_history_with_the_summary(self):
        request = frame('SEND', 'hello ' * 40) + frame('COMPACT', 'keep the file names')
        result, requests, messages = self.simulate(request, ['Hi there.' + session.STOP,
                                                             '## Goal\nSay hello.' + session.STOP])
        prompt = self.codec.decode(requests[1], skip_special_tokens=False)
        self.assertIn('User: hello', prompt)
        self.assertIn('Assistant: Hi there.', prompt)
        self.assertIn('## Constraints & Preferences', prompt)
        self.assertIn('Also: keep the file names', prompt)
        self.assertEqual(messages[0], {'role': 'user', 'content': 'Summary of the conversation so far:\n\n## Goal\nSay hello.'})
        self.assertEqual(len(messages), 2)
        self.assertIn(('NOTICE', 'Summarized the earlier conversation to free context.'), result)
        self.assertEqual(result[-1], ('DONE', ''))
        result, requests, _ = self.simulate(frame('COMPACT', ''), [])
        self.assertEqual(result, [('ERROR', 'There is nothing to summarize yet.'), ('DONE', '')])

    def test_compact_keeps_a_conversation_that_its_summary_does_not_shorten(self):
        for summary, told in (
                ('## Goal\n' + 'Say hello. ' * 20,
                 ('NOTICE', 'The conversation is already as short as its summary, so it stays as it is.')),
                ('', ('ERROR', 'The model wrote no summary. The conversation is unchanged.'))):
            with self.subTest(told=told[1]):
                result, _, messages = self.simulate(frame('SEND', 'hello') + frame('COMPACT'),
                                                    ['Hi there.' + session.STOP, summary + session.STOP])
                self.assertEqual([m['content'] for m in messages], ['hello', 'Hi there.'])
                self.assertIn(told, result)
                self.assertEqual(result[-1], ('DONE', ''))
                # The counter shows the conversation again, not the request for the summary.
                turn = self.telemetry.index(('DONE', ''))
                before, after = ([text for kind, text in part if kind == 'CONTEXT']
                                 for part in (self.telemetry[:turn], self.telemetry[turn:]))
                self.assertEqual(after[-1], before[-1])
                self.assertNotEqual(after[0], before[-1])

    def test_project_instructions_come_from_agents_or_claude_files_nearest_last(self):
        inner = self.folder / 'inner'
        inner.mkdir()
        (self.folder / 'CLAUDE.md').write_text('outer rule')
        (inner / 'AGENTS.md').write_text('inner rule')
        (inner / 'CLAUDE.md').write_text('ignored: AGENTS.md wins in the same folder')
        prompt = session.system_prompt(inner)
        self.assertIn('Project-specific instructions and guidelines:', prompt)
        self.assertLess(prompt.index('outer rule'), prompt.index('inner rule'))
        self.assertNotIn('ignored', prompt)
        self.assertTrue(prompt.endswith(f'Project folder: {inner}'))
        (inner / 'AGENTS.md').write_text('x' * (2 * session.MAX_CONTEXT_BYTES))
        prompt = session.system_prompt(inner)
        self.assertIn('[Cut to fit the context budget.]', prompt)
        self.assertNotIn('outer rule', prompt)  # the nearest file used the whole budget
        small = session.system_prompt(inner, 2048)  # half a byte per token of a smaller window, about an eighth of it
        self.assertIn('x' * 1024, small)
        self.assertNotIn('x' * 1025, small)

    def stopped_turn(self, wire_for, stop_after_first_token):
        """Run one SEND whose reply is cut off by a STOP after the first token. Returns the events and the chat."""
        stdout = StringIO()
        body = self.codec.encode(session.TEXT + 'partial', add_special_tokens=False).ids
        chat = session.Chat(Engine('mock-decoder', []), self.codec,
                            lambda messages: encode_tool_messages(formatted, messages, self.codec, set(BY_TOKEN)),
                            TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],)), 4096, controls=CONTROLS)
        wire = wire_for(stdout)

        def fake_request(engine, ids, max_tokens):
            def lines():
                for i, token in enumerate(body):
                    yield f'TOKEN {token}\n'
                    if i == 0:
                        stop_after_first_token(wire)
                # A killed decoder ends its output without METRICS.
            return lines(), None
        with patch.object(Engine, 'request', fake_request):
            session.run(wire, chat)
        return events(stdout), chat

    def test_stop_keeps_the_partial_answer_and_ends_the_turn(self):
        got, chat = self.stopped_turn(lambda out: session.Wire(BytesIO(frame('SEND', 'hello') + frame('QUIT')), out),
                                      lambda wire: wire.stop.set())
        self.assertEqual(got, [('TEXT', 'partial'),
                               ('NOTICE', 'Stopped. Send “Continue” to resume from the visible answer.'), ('DONE', '')])
        self.assertEqual([m['content'] for m in chat.messages], ['hello', 'partial'])
        self.assertEqual(chat.partial_turn, 0)

    def test_stop_frame_is_read_while_a_reply_streams_and_is_ignored_at_rest(self):
        # The UI sends STOP on the same pipe. A watching wire sees it before the reply ends, and a stale one is dropped.
        reader, writer = os.pipe()
        source = os.fdopen(reader, 'rb')
        self.addCleanup(source.close)
        self.addCleanup(os.close, writer)
        os.write(writer, frame('STOP') + frame('SEND', 'hello'))
        killed = []

        def make(out):
            wire = session.Wire(source, out)
            wire.watch(lambda: killed.append(True))
            return wire

        def send_stop(wire):
            os.write(writer, frame('STOP') + frame('QUIT'))
            self.assertTrue(wire.stop.wait(5))
        got, chat = self.stopped_turn(make, send_stop)
        self.assertEqual([kind for kind, _ in got], ['TEXT', 'NOTICE', 'DONE'])
        self.assertTrue(killed)

    def test_a_turn_stopped_during_the_prefill_leaves_nothing_behind(self):
        # The prompt ends where the reasoning starts, but the interface hears of it with the first token. A request
        # without an answer takes no space in the conversation.
        from frontend.chat import qwen4
        replies = iter([[ord('a'), 201, ord('A'), 202], []])

        def request(engine, ids, cap):
            tokens = next(replies)

            def lines():
                yield from (f'TOKEN {token}\n' for token in tokens)
                if tokens:
                    yield 'METRICS {}\n'
                else:
                    wire.stop.set()  # the killed decoder has written nothing
            return lines(), None
        chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda messages: [1] * 10 * len(messages) + [200],
                            TextSpec(VOCAB, 64, (202,)), 64, controls={qwen4.THINK: 200, qwen4.DONE: 201}, templated=True)
        out = StringIO()
        wire = session.Wire(BytesIO(frame('SEND', 'one') + frame('SEND', 'two')), out)
        with patch.object(Engine, 'request', request):
            session.run(wire, chat)
        self.assertEqual([event for event in events(out, telemetry=True) if event[0] != 'STATUS'], [
            ('CONTEXT', '11 64'), ('THINK', ''), ('THINK', 'a'), ('TEXT', 'A'), ('CONTEXT', '14 64'), ('DONE', ''),
            ('CONTEXT', '31 64'), ('NOTICE', 'Stopped.'), ('CONTEXT', '14 64'), ('DONE', '')])
        self.assertEqual([m['content'] for m in chat.messages], ['one', 'A'])

    def idle_chat(self, engine=None, encode=lambda _: [1]):
        return session.Chat(engine or Engine('mock-decoder', []), self.codec, encode, TextSpec(VOCAB, 64, ()), 64, controls={})

    def test_a_stop_read_before_the_turn_starts_is_not_lost(self):
        # SEND and STOP can both be waiting before the turn begins: only what comes before SEND is out of date.
        with patch.object(Engine, 'request') as native:
            out = self.answer_live(self.idle_chat(), frame('SEND', 'hello') + frame('STOP'), wait_for_stop=True)
        native.assert_not_called()
        self.assertEqual(events(out), [('NOTICE', 'Stopped.'), ('DONE', '')])

    def answer_live(self, chat, request, replies=None, *, wait_for_stop=False):
        """Runs one turn on a pipe that stays open until DONE. replies: what to write when an event is sent."""
        reader, writer = os.pipe()

        class Output(StringIO):
            def write(self, text):
                verb = text.partition('\t')[0]
                if verb in (replies or {}):
                    os.write(writer, replies[verb])
                if verb == 'DONE':
                    os.close(writer)
                return super().write(text)
        with os.fdopen(reader, 'rb') as source:
            os.write(writer, request)
            wire = session.Wire(source, out := Output())
            wire.watch(chat.engine.abort)
            if wait_for_stop:
                self.assertTrue(wire.stop.wait(5))
            session.run(wire, chat)
        return out

    def test_a_stop_declines_the_other_calls_of_the_reply_without_asking(self):
        body = tool('write', {'path': 'a.txt', 'content': 'a'}, stop=False) + tool('write', {'path': 'b.txt', 'content': 'b'})
        ids = self.codec.encode(body, add_special_tokens=False).ids
        chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: [1], TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],)),
                            4096, controls=CONTROLS, workspace=self.workspace, tools={'write'})
        with patch.object(Engine, 'request', return_value=(iter([*(f'TOKEN {i}\n' for i in ids), 'METRICS {}\n']), None)):
            out = self.answer_live(chat, frame('SEND', 'write both'), {'CONFIRM': frame('STOP')})
        got = [event for event in events(out) if event[0] != 'CONFIRM']
        self.assertEqual(len(events(out)) - len(got), 1)  # one question
        self.assertEqual(got, [('TOOL', 'write\ta.txt'), ('TOOLOUT', 'Write declined.'), ('TOOLEND', 'declined'),
                               ('TOOL', 'write\tb.txt'), ('TOOLOUT', 'Write declined.'), ('TOOLEND', 'declined'),
                               ('NOTICE', 'Stopped.'), ('DONE', '')])
        self.assertEqual([m['role'] for m in chat.messages], ['user', 'assistant', 'tool', 'tool'])
        self.assertFalse(list(self.folder.glob('*.txt')))

    def test_a_stop_while_the_prompt_is_encoded_never_reaches_the_decoder(self):
        for verb in ('SEND', 'COMPACT'):
            out = StringIO()
            wire = session.Wire(BytesIO(frame(verb, 'hello')), out)

            def encode(_):
                wire.stop.set()
                return [1]
            chat = self.idle_chat(encode=encode)
            chat.messages = [{'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'answer'}]
            with self.subTest(verb), patch.object(Engine, 'request') as native:
                session.run(wire, chat)
                native.assert_not_called()
                self.assertEqual(events(out), [('NOTICE', 'Stopped.'), ('DONE', '')])
                self.assertEqual(len(chat.messages), 2)

    def server(self, *body):
        """A SessionEngine whose `serve` runs these Python lines for each request, and the processes it started."""
        script = self.folder / 'serve.py'
        script.write_text('import sys, time\nfor line in sys.stdin:\n    sys.stdin.readline()\n' +
                          ''.join(f'    {line}\n' for line in body))
        popen, started = subprocess.Popen, []

        def fixture(args, **kwargs):
            started.append(popen([sys.executable, script], **kwargs))
            return started[-1]
        patcher = patch.object(session.subprocess, 'Popen', side_effect=fixture)
        patcher.start()
        self.addCleanup(patcher.stop)
        engine = session.SessionEngine('mock-decoder', env=dict(os.environ))
        self.addCleanup(engine.close, timeout=3)
        return engine, started

    def test_a_stop_before_the_decoder_runs_ends_it_at_once(self):
        # abort() finds no process to kill yet, so the request itself has to notice the STOP.
        engine, started = self.server('time.sleep(3)', 'print("TOKEN 65\\nMETRICS {}", flush=True)')
        out = StringIO()
        wire = session.Wire(BytesIO(frame('SEND', 'hello')), out)
        engine.stop = wire.stop
        request = engine.request

        def stop_first(*args):
            wire.stop.set()
            engine.abort()
            return request(*args)
        with patch.object(engine, 'request', side_effect=stop_first):
            session.run(wire, self.idle_chat(engine))
        self.assertEqual(events(out), [('NOTICE', 'Stopped.'), ('DONE', '')])
        self.assertEqual(len(started), 1)

    def test_a_killed_decoder_never_gets_the_next_request(self):
        engine, started = self.server('print("TOKEN 65\\nMETRICS {}", flush=True)')
        chat, out = self.idle_chat(engine), StringIO()
        session.run(session.Wire(BytesIO(frame('SEND', 'one')), out), chat)
        engine.streaming = True  # a STOP that arrives with the last token
        engine.abort()
        engine.streaming = False
        self.assertIsNotNone(started[0].returncode)  # gone, and not only told to go
        session.run(session.Wire(BytesIO(frame('SEND', 'two')), out), chat)
        self.assertEqual(events(out), [('TEXT', 'A'), ('DONE', '')] * 2)
        self.assertEqual(len(started), 2)

    def test_new_forgets_the_conversation_and_keeps_the_decoder_and_the_settings(self):
        engine, started = self.server('print("TOKEN 65\\nMETRICS {}", flush=True)')
        chat, out, opened = self.idle_chat(engine), StringIO(), []
        chat.render_effort = lambda _: (lambda messages: [1, 2], ())  # the project's instructions changed meanwhile
        request = frame('SEND', 'one') + frame('SET', 'output 7') + frame('NEW') + frame('SEND', 'two')
        session.run(session.Wire(BytesIO(request), out), chat, lambda: opened.append(chat.messages) or {})
        self.assertEqual([len(messages) for messages in opened], [0, 0])  # both times it is told everything again
        self.assertEqual([m['content'] for m in chat.messages], ['two', 'A'])
        self.assertEqual((chat.output_limit, chat.used, len(started)), (7, 3, 1))

    def test_an_unexpected_failure_ends_the_turn_and_not_the_session(self):
        def encode(messages):
            if messages[-1]['content'] == 'bad':
                raise RuntimeError('broken template')
            return [1]
        engine, _ = self.server('print("TOKEN 65\\nMETRICS {}", flush=True)')
        chat, out = self.idle_chat(engine, encode), StringIO()
        session.run(session.Wire(BytesIO(frame('SEND', 'bad') + frame('SEND', 'good')), out), chat)
        self.assertEqual(events(out), [('ERROR', 'RuntimeError: broken template'), ('DONE', ''), ('TEXT', 'A'), ('DONE', '')])

    def test_text_reaches_the_interface_without_controls_and_with_its_spaces(self):
        for text, shown in (('10\u00a0€\u202f/\u3000m\u2009²', None), ('👩\u200d💻 \ufeffco\u00adop\u200b', '👩💻 coop'),
                            ('\x1b[31m\u202e\u2028\r', '\\u001b[31m\\u202e\\u2028\\u000d'), ('a\tb\n', None)):
            with self.subTest(text=text):
                out = StringIO()
                session.Wire(BytesIO(), out).send('TEXT', text)
                self.assertEqual(events(out), [('TEXT', text if shown is None else shown)])

    def test_a_reply_without_text_is_reported_in_english(self):
        result, _, _ = self.simulate(frame('SEND', 'ask'), [session.THINK + 'hm' + session.END + session.STOP])
        self.assertEqual(result, [('ERROR', 'The model ended its reply, without visible text. Rephrase the prompt or resend it.'),
                                  ('DONE', '')])

    def test_tool_results_share_what_is_left_of_the_window(self):
        body = tool('ls', {}, stop=False) + tool('read', {'path': 'a.txt'})
        with patch.object(self.workspace, 'execute', return_value='é' * 50) as execute:
            _, prompts, _ = self.simulate(frame('SEND', 'look'), [body, session.TEXT + 'Done.' + session.END + session.STOP])
        free = 4096 - len(prompts[0]) - (len(self.generated[0]) - 1)  # the stop token takes no room
        self.assertEqual([call.args[3] for call in execute.call_args_list], [2 * free, 2 * free - 100])

    def test_the_end_of_a_call_does_not_depend_on_what_a_file_says(self):
        (self.folder / 'log.txt').write_text('Error: disk full')
        done = session.TEXT + 'Done.' + session.END + session.STOP
        result, _, _ = self.simulate(frame('SEND', 'read'), [tool('read', {'path': 'log.txt'}), done])
        self.assertIn(('TOOLEND', 'ok'), result)
        result, _, _ = self.simulate(frame('SEND', 'read'), [tool('read', {'path': 'none.txt'}), done])
        self.assertIn(('TOOLEND', 'error'), result)

    def test_a_decoder_that_cannot_run_says_why(self):
        failed = subprocess.CalledProcessError(1, ['model', 'info'], stderr='note\nthis binary needs FEAT_I8MM (USDOT)\n')
        spec, output = TextSpec(VOCAB, 4096, ()), StringIO()
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
              patch.object(session, 'chat_assets', return_value=({}, False, None, spec)),
              patch.object(session.subprocess, 'run', side_effect=failed),
              patch.object(sys, 'stdin', SimpleNamespace(buffer=BytesIO())), redirect_stdout(output)):
            self.assertEqual(session.main(['--binary', 'model', '--model', '.', '--workspace', str(self.folder)]), 1)
        self.assertEqual(events(output), [('ERROR', 'this binary needs FEAT_I8MM (USDOT)')])

    def test_the_speed_of_a_streaming_reply_is_sent_a_few_times_a_second(self):
        chat, out = self.idle_chat(), StringIO()
        lines = ['TOKEN 65\n'] * 11 + ['METRICS {}\n']
        with (patch.object(Engine, 'request', return_value=(iter(lines), None)),
              patch.object(session.time, 'perf_counter', side_effect=ticks(100, .125))):  # 8 tokens a second
            session.run(session.Wire(BytesIO(frame('SEND', 'ask')), out), chat)
        reports = [text for kind, text in events(out, telemetry=True) if kind == 'STATUS']
        self.assertEqual(reports, ['decode_tps 8.0'] * 5 + ['ttft_ms 125'])

    def test_status_reports_what_explains_the_speed(self):
        def experts(hits, slot_hits, misses, wait):
            return {'hits': hits, 'slot_hits': slot_hits, 'misses': misses, 'wait_ms': wait}
        stats = session.TurnStats()
        self.assertEqual(stats.status(), '')
        metrics = {'prompt_tokens': 812, 'reused_tokens': 640, 'prefill_ms': 1000, 'decode_ms': 1000,
                   'prefill_experts': experts(0, 60, 20, 100.4), 'decode_experts': experts(10, 100, 10, 50),
                   'sme_expert_batches': 3, 'kv_capacity_bytes': 9000, 'kv_spill': {'resident_bytes': 7000, 'file_open': False}}
        stats.record(SimpleNamespace(tokens=[1, 2], metrics=metrics), stats.start + 1.25)
        self.assertEqual(stats.status().splitlines(), [
            'prefill_tps 172.0', 'decode_tps 1.0',
            'prompt_tokens 812', 'reused_tokens 640', 'ttft_ms 1250', 'cache_hit_pct 85.0', 'ssd_wait_ms 150',
            'kv_hot_bytes 7000', 'kv_cold_bytes 0', 'sme on'])
        # A second call adds to the turn. The KV cache is as the last call left it, now partly on the SSD.
        metrics = metrics | {'reused_tokens': 812, 'kv_spill': {'resident_bytes': 7000, 'file_open': True}, 'sme_expert_batches': 0}
        stats.record(SimpleNamespace(tokens=[1, 2], metrics=metrics), stats.start + 9)
        self.assertEqual(stats.status().splitlines(), [
            'prefill_tps 86.0', 'decode_tps 1.0',
            'prompt_tokens 1624', 'reused_tokens 1452', 'ttft_ms 1250', 'cache_hit_pct 85.0', 'ssd_wait_ms 301',
            'kv_hot_bytes 7000', 'kv_cold_bytes 2000', 'sme on'])
        # A dense model with its KV in RAM, and a decoder that says nothing.
        dense = session.TurnStats()
        dense.record(SimpleNamespace(tokens=[1], metrics={'kv_capacity_bytes': 9000, 'kv_spill': None, 'decode_experts': 3}))
        self.assertEqual(dense.status(), 'kv_hot_bytes 9000\nkv_cold_bytes 0')

    def test_native_tool_result_then_visible_answer(self):
        f = self.folder / 'note.txt'
        f.write_text('before\n')
        prompt = 'Change the note, literal ' + session.INVOKE
        first = session.THINK + 'private' + session.END + tool('write', {'path': 'note.txt', 'content': 'new value\n'})
        last = session.MODEL + session.TEXT + 'Fatto.' + session.END + session.STOP
        wire = (frame('YES', 'stale-before-send') + frame('SEND', prompt) + frame('YES', 'stale-during-write') +
                frame('SEND', 'stale queued prompt') + frame('SET', 'ram 2') + frame('YES', NONCE) + frame('QUIT'))
        result, requests, messages = self.simulate(wire, [first, last])
        self.assertEqual([x[0] for x in result], ['ERROR', 'TOOL', 'CONFIRM', 'ERROR', 'ERROR', 'ERROR', 'TOOLOUT', 'TOOLEND', 'TEXT', 'DONE'])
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
        call = tool('read', {'path': 'note.txt'}, header=False)
        result, requests, _ = self.simulate(frame('SEND', 'read the note'), [call, 'Visible' + session.STOP])
        self.assertEqual([e for e, _ in result], ['TOOL', 'TOOLOUT', 'TOOLEND', 'TEXT', 'DONE'])
        # A single INVOKE control token belongs to assistant history. The file's identical literal is ordinary BPE.
        self.assertEqual(requests[1].count(CONTROLS[session.INVOKE]), 1)
        self.assertIn(session.INVOKE, self.codec.decode(requests[1], skip_special_tokens=True))

    def test_stats_use_native_fresh_prefill_and_emitted_decode_across_tools(self):
        (self.folder / 'note.txt').write_text('Read this.')
        call = tool('read', {'path': 'note.txt'})
        text = session.TEXT + 'Done.' + session.END + session.STOP
        readings = [dict(reused_tokens=7, prefill_ms=100, decode_ms=400, decode_steps=1),
                    dict(reused_tokens=11, prefill_ms=300, decode_ms=100, decode_steps=1)]
        with patch.object(session.time, 'perf_counter', side_effect=ticks(100, .5)):
            result, calls, _ = self.simulate(frame('SEND', 'Read my file'), [call, text], metrics=readings)
        fresh = sum(len(ids) - m['reused_tokens'] for ids, m in zip(calls, readings))
        decoded = sum(len(body) - 1 for body in self.generated)
        summary = f'Prefill {fresh} tok · {fresh / .4:.1f} tok/s   Decode {decoded} tok · {decoded / .5:.1f} tok/s'
        summary += '   Reused 18 tok   First token 0.5 s'  # of the first call
        self.assertEqual(result[-3:], [('TEXT', 'Done.'), ('STATS', summary), ('DONE', '')])
        self.assertEqual(len([v for k, v in result if k == 'STATS']), 1)

    def test_stats_missing_and_zero_phases_remain_distinct(self):
        reply = SimpleNamespace(tokens=[CONTROLS[session.STOP]], metrics={'prompt_tokens': 8, 'reused_tokens': 8,
                                                                        'prefill_ms': 0, 'decode_ms': 0})
        stats = session.TurnStats()
        self.assertEqual(stats.text(), '')
        stats.record(reply)
        self.assertEqual(stats.text(), 'Prefill 0 tok   Decode 0 tok   Reused 8 tok')
        stats.record(SimpleNamespace(tokens=[17, CONTROLS[session.STOP]],
                                     metrics={'prompt_tokens': 8, 'prefill_ms': 0, 'decode_ms': 2}))
        self.assertEqual(stats.text(), 'Decode 1 tok · 500.0 tok/s')
        self.assertEqual(stats.status(), 'decode_tps 500.0')

    def test_plain_json_and_literal_tool_markers_stay_visible(self):
        text = tool('write', {'path': 'no.txt', 'content': 'never'})
        result, _, _ = self.simulate(frame('SEND', 'Explain a tool call'), [text], ordinary_output=True)
        self.assertEqual(result, [('TEXT', text), ('DONE', '')])
        self.assertFalse((self.folder / 'no.txt').exists())

    def test_incomplete_nested_unknown_or_disabled_tool_calls(self):
        args = {'path': 'no.txt', 'content': 'never'}
        for raw, tools in ((tool('write', args, end=False), True),
                           (tool('write', args, stop=False), True),
                           (session.TEXT + tool('write', args, header=False), True),
                           (tool('shell', {'command': 'echo'}), True),
                           (tool('write', args), False)):
            with self.subTest(raw=raw, tools=tools):
                result, _, history = self.simulate(frame('SEND', 'prompt'), [raw], tools=tools)
                self.assertEqual([e for e, _ in result], ['ERROR', 'DONE'])
                self.assertEqual(history, [])
                self.assertFalse((self.folder / 'no.txt').exists())

    def test_decline_current_proposal_and_eof_never_authorize(self):
        call = tool('write', {'path': 'file.txt', 'content': 'declined'})
        result, requests, _ = self.simulate(frame('SEND', 'write') + frame('NO', NONCE), [call, 'Declined.' + session.STOP])
        self.assertEqual([e for e, _ in result], ['TOOL', 'CONFIRM', 'TOOLOUT', 'TOOLEND', 'TEXT', 'DONE'])
        self.assertIn('Write declined.', self.codec.decode(requests[1], skip_special_tokens=False))
        self.assertEqual(result[0][1], 'write\tfile.txt')  # the name, a tab, the path
        self.assertEqual(result[2:4], [('TOOLOUT', 'Write declined.'), ('TOOLEND', 'declined')])
        result, requests, _ = self.simulate(frame('SEND', 'write'), [call])
        self.assertEqual([e for e, _ in result], ['TOOL', 'CONFIRM', 'DONE'])
        self.assertEqual(len(requests), 1)
        self.assertFalse((self.folder / 'file.txt').exists())

    def test_a_request_can_make_any_number_of_tool_calls(self):
        call = tool('ls', {})
        result, requests, _ = self.simulate(frame('SEND', 'list'), [*([call] * 20), 'Done.' + session.STOP])
        self.assertEqual([e for e, _ in result].count('TOOL'), 20)
        self.assertEqual([e for e, _ in result].count('ERROR'), 0)
        self.assertEqual([e for e, _ in result].count('DONE'), 1)
        self.assertEqual(len(requests), 21)

    def test_text_profile_and_native_context_use_default_or_explicit_cap(self):
        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        model = self.folder / 'config.json'
        model.write_text('{"model_type":"qwen2"}')
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        info = SimpleNamespace(stdout=json.dumps({'vocab_size': spec.vocab, 'stop_ids': spec.stop_ids, 'context_limit': 512}))
        for initial, host_gib, expected in (
                ({}, 16, '8G'), ({}, 8, '4G'), ({}, 0, '3G'), ({'MODEL_MEMORY': ''}, 16, '8G'),
                ({'MODEL_MEMORY': '640M'}, 16, '640M'), ({'QWEN_MEMORY': '5G'}, 16, '5G'),
                ({'MODEL_MEMORY': '', 'QWEN_MEMORY': '5G'}, 16, '5G')):
            with self.subTest(initial=initial, host_gib=host_gib):
                with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
                      patch.dict(session.os.environ, initial, clear=True),
                      patch.object(session, 'physical_memory_gib', return_value=host_gib),
                      patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
                      patch.object(session.subprocess, 'run', return_value=info)):
                    chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
                self.assertEqual(chat.engine.options, [])
                self.assertEqual(chat.context, 512)
                self.assertEqual(chat.tools, set())
                self.assertEqual(chat.engine.environment['env']['MODEL_MEMORY'], expected)

    def test_default_memory_covers_dense_weights_plus_margin_and_scales_with_ram(self):
        self.assertEqual(session.default_memory_setting({}, 16), '8G')
        self.assertEqual(session.default_memory_setting({}, 32), '16G')
        self.assertEqual(session.default_memory_setting({}, 0), '3G')
        # Dense model exceeding 3 GiB must not default to 3G (would exit 75 in memory_open).
        dense_4g = {'weights_bytes': int(3.5 * session.GIB)}
        self.assertEqual(session.default_memory_setting(dense_4g, 8), '5G')
        self.assertEqual(session.default_memory_setting(dense_4g, 0), '5G')
        self.assertEqual(session.default_memory_setting(dense_4g, 16), '8G')
        dense_9g = {'weights_bytes': int(9.2 * session.GIB)}
        self.assertEqual(session.default_memory_setting(dense_9g, 16), '11G')
        # Never exceed physical RAM when host RAM is known.
        self.assertEqual(session.default_memory_setting({'weights_bytes': 16 * session.GIB}, 16), '16G')

        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        files['config.json'].write_text('{"model_type":"qwen2"}')
        info = SimpleNamespace(stdout=json.dumps({'vocab_size': spec.vocab, 'stop_ids': spec.stop_ids,
                                                  'context_limit': 512, 'weights_bytes': int(3.5 * session.GIB)}))
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
              patch.dict(session.os.environ, {}, clear=True),
              patch.object(session, 'physical_memory_gib', return_value=8),
              patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
              patch.object(session.subprocess, 'run', return_value=info)):
            chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
        self.assertEqual(chat.engine.environment['env']['MODEL_MEMORY'], '5G')
        self.assertEqual(chat.ram, 5 * session.GIB)

    def test_default_memory_gives_a_moe_model_what_the_mac_can_spare(self):
        with patch.object(session, 'memory_in_use', return_value=0):
            budgets = [int(session.default_memory_setting(QWEN4_INFO, gib)[:-1]) for gib in range(129)]
        self.assertEqual([budgets[gib] for gib in (0, 8, 16, 18, 24, 32, 36, 48, 64, 128)],
                         [3, 4, 9, 11, 17, 19, 19, 24, 32, 64])
        self.assertEqual(budgets[1:], sorted(budgets[1:]))  # more RAM never means a smaller budget
        self.assertTrue(all(budget <= gib for gib, budget in enumerate(budgets) if gib))
        # That is all experts, and 3 GiB for workspace and KV.
        self.assertGreater(19 * session.GIB, QWEN4_INFO['weights_bytes'] + QWEN4_INFO['expert_file_bytes'] + 3 * session.GIB)
        # What the Mac already uses, and 1 GiB for files, stays out of it, down to half of the RAM.
        for used, expected in ((6, ['4G', '9G', '17G', '19G']), (6.1, ['4G', '8G', '16G', '19G']),
                               (9, ['4G', '8G', '14G', '19G']), (14, ['4G', '8G', '12G', '17G'])):
            with self.subTest(used=used), patch.object(session, 'memory_in_use', return_value=int(used * session.GIB)):
                self.assertEqual([session.default_memory_setting(QWEN4_INFO, gib) for gib in (8, 16, 24, 32)], expected)
                self.assertEqual(session.default_memory_setting({'weights_bytes': 1 << 30}, 16), '8G')  # dense: no change

    def test_memory_in_use_counts_the_system_the_apps_and_the_compressor(self):
        text = ('Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
                'Pages free:                                    89306.\nPages active:                                 217540.\n'
                'Pages wired down:                             356967.\n"Translation faults":                    12270705565.\n'
                'File-backed pages:                            261058.\nAnonymous pages:                              246942.\n'
                'Pages stored in compressor:                   105561.\nPages occupied by compressor:                  53792.\n')
        for out, expected in ((text, 16384 * (356967 + 246942 + 53792)), ('', None), ('vm_stat: failed', None)):
            with self.subTest(out=out), patch.object(session.subprocess, 'run', return_value=SimpleNamespace(stdout=out)):
                self.assertEqual(session.memory_in_use(), expected)
        for error in (FileNotFoundError(), subprocess.TimeoutExpired('vm_stat', 2)):
            with self.subTest(error=error), patch.object(session.subprocess, 'run', side_effect=error):
                self.assertIsNone(session.memory_in_use())
        if sys.platform == 'darwin':  # the real one: more than nothing, and no more than there is
            self.assertTrue(session.GIB < session.memory_in_use() < session.physical_memory_gib() * session.GIB)

    def qwen4_env(self, env=None, **changes):
        info = QWEN4_INFO | changes
        with patch.object(session, 'memory_in_use', return_value=0):
            budget = {'MODEL_MEMORY': session.default_memory_setting(info, 16)}
        return session.DecoderSettings(self.folder / 'model', self.folder, info, budget | (env or {}),
                                       context=info['context_limit']).environment()

    def test_qwen4_starts_with_the_measured_configuration(self):
        # All of it: no slot, thread, prefetch or lock setting may replace the decoder's own default.
        self.assertEqual(self.qwen4_env(), {
            'MODEL_MEMORY': '9G', 'MODEL_KV': '5', 'MODEL_KV_SPILL': tempfile.gettempdir(), 'MODEL_REUSE': 'aligned',
            'MODEL_ALIGNED_PREFIX': 'auto', 'MODEL_HEAD_GREEDY': '1', 'MODEL_EXPERT_READY': '1', 'MODEL_DECODE': 'cpu',
            'MODEL_SKIP': '0', 'MODEL_DRAFT': '0', 'MODEL_EXPERT_BORROW': '0', 'MODEL_EXPERT_SCHEDULER': '0',
            'MODEL_PLE_PREFETCH': '0'})
        for key, value in (('MODEL_MEMORY', '6G'), ('MODEL_KV', '0'), ('MODEL_REUSE', 'turn'), ('MODEL_REUSE', '0'),
                           ('MODEL_SLOTS', '900'), ('MODEL_THREADS', '4'), ('MODEL_PREFETCH', '2'), ('MODEL_LOCK', '0'),
                           ('MODEL_KV_SPILL', '/spill'), ('MODEL_KV_SPILL_RAM', '64M'), ('QWEN_KV_SPILL_RAM', '64M')):
            with self.subTest(key=key, value=value):
                self.assertEqual(self.qwen4_env({key: value}).get(key), value)

    def test_hot_kv_follows_the_context_and_what_the_budget_leaves(self):
        def hot(env=None, **changes):
            return self.qwen4_env(env, **changes).get('MODEL_KV_SPILL_RAM')
        dense = {'expert_file_bytes': 0, 'context_limit': 1 << 18}  # 2.6 GiB of KV
        self.assertIsNone(hot(context_limit=65536))  # 0.6 GiB always fits
        self.assertEqual(hot(context_limit=1 << 18), '4672M')  # 9 GiB less weights, workspace and 1 GiB of experts
        self.assertEqual(hot({'MODEL_MEMORY': '4G'}, context_limit=1 << 18), '832M')  # less than the decoder's 1 GiB
        self.assertEqual(hot({'MODEL_MEMORY': '3G'}, context_limit=1 << 18), '256M')
        self.assertEqual(hot({'MODEL_MEMORY': '3G'}, **dense), '832M')
        self.assertEqual(hot({'MODEL_KV_SPILL_RAM': '100M'}, context_limit=1 << 18), '100M')
        for budget in range(3, 65):  # weights, workspace and hot KV stay inside the budget
            limit = hot({'MODEL_MEMORY': f'{budget}G'}, **dense)
            self.assertLess(QWEN4_INFO['weights_bytes'] + session.memory_bytes(limit) + (256 << 20), budget * session.GIB)
        # /ram sizes it again.
        settings = session.DecoderSettings(self.folder / 'model', self.folder, QWEN4_INFO, {'MODEL_MEMORY': '9G'}, context=1 << 18)
        self.assertEqual(settings.environment(memory='4G')['MODEL_KV_SPILL_RAM'], '832M')

    def test_a_decoder_that_does_not_say_its_kv_size_keeps_it_in_ram(self):
        info = {key: value for key, value in QWEN4_INFO.items() if not key.startswith('compact_kv')} | {'disk5_turn_reuse': False}
        env = session.DecoderSettings(self.folder / 'model', self.folder, info, {'MODEL_MEMORY': '1G'}).environment()
        self.assertEqual((env['MODEL_KV'], env.get('MODEL_KV_SPILL')), ('5', None))

    def test_disk_context_uses_the_selected_decoders_capability(self):
        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        files['config.json'].write_text('{}')
        for capable, fmt, enabled in ((True, 5, True), (False, None, False), (True, 0, False)):
            with self.subTest(capable=capable, fmt=fmt):
                info = {'context_limit': 512, 'kv_spill_available': capable, 'kv_spill_format': fmt}
                with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
                      patch.dict(session.os.environ, {'C2SI_CHAT_KV_SPILL': str(self.folder)}, clear=True),
                      patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
                      patch.object(session.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(info)))):
                    chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
                    self.assertEqual(chat.engine.environment['env'].get('MODEL_KV_SPILL'), str(self.folder) if enabled else None)

    def test_qsa_and_kv_are_independent_and_restart_only_between_turns(self):
        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        info = {'context_limit': 512, 'qsa_available': True, 'qsa': False, 'kv': 5,
                'kv_formats': 49, 'kv_spill_available': True, 'kv_spill_format': 5}
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
              patch.dict(session.os.environ, {'MODEL_KV': '0'}, clear=True),
              patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
              patch.object(session.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(info)))):
            chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
        self.assertEqual(chat.decoder.modes, {'qsa': ('off', ('off', 'on')), 'kv': ('kv0', ('kv0', 'kv4', 'kv5', 'disk5'))})
        chat.messages.append({'role': 'user', 'content': 'Question'})
        chat.decoder.spill_dir = str(self.folder)
        with patch.object(chat.engine, 'close') as close:
            chat.set('qsa on')
            chat.set('kv disk5')
            env = chat.engine.environment['env']
            self.assertEqual((env['MODEL_QSA'], env['MODEL_KV'], env['MODEL_KV_SPILL']), ('1', '5', str(self.folder)))
            chat.set('qsa off')
            self.assertEqual(chat.engine.environment['env']['MODEL_KV_SPILL'], str(self.folder))
            chat.set('kv kv5')
            self.assertNotIn('MODEL_KV_SPILL', chat.engine.environment['env'])
            self.assertEqual(chat.engine.environment['env']['MODEL_KV'], '5')
            with self.assertRaises(ValueError):
                chat.set('kv kv1')
            chat.set('kv kv5')
            self.assertEqual(close.call_count, 4)
            self.assertEqual(chat.messages[0]['content'], 'Question')

    def test_experiments_reach_serve_and_incompatible_changes_leave_the_session_intact(self):
        spec = TextSpec(VOCAB, 4096, (CONTROLS[session.STOP],))
        files = {name: self.folder / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}
        info = {'context_limit': 512, 'qsa_available': True, 'kv': 0, 'kv_formats': 33,
                'kv_spill_available': True, 'kv_spill_format': 5, 'forward_lookup_available': True,
                'forward_lookup_kv_formats': 33, 'forward_lookup_disk5_available': True,
                'expert_borrow_available': True, 'expert_schedule_available': True, 'ple_prefetch_available': True}
        initial = {'MODEL_PREFILL': 'gpu', 'MODEL_LOCK': '1', 'MODEL_PREFETCH': '0'}
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=FixtureTokenizer)}),
              patch.dict(session.os.environ, initial, clear=True),
              patch.object(session, 'chat_assets', return_value=(files, False, None, spec)),
              patch.object(session.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(info)))):
            chat = session.open_chat(self.folder / 'native', self.folder, self.folder)
        chat.messages.append({'role': 'user', 'content': 'Question'})
        output = StringIO()
        chat.settings(session.Wire(BytesIO(), output))
        state = events(output)[0][1]
        for line in ('borrow off off,on', 'scheduler off off,on', 'ple off off,on', 'draft off off,lookup2'):
            self.assertIn(line, state.splitlines())
        chat.ram_max = 16
        chat.set('ram 4')
        chat.set('borrow on')
        chat.set('scheduler on')
        chat.set('kv disk5')
        chat.set('draft lookup2')
        env = chat.engine.environment['env']
        expected = {'MODEL_MEMORY': '4G', 'MODEL_KV': '5', 'MODEL_DRAFT': '2', 'MODEL_LOCK': '0',
                    'MODEL_PREFILL': 'neon', 'MODEL_DECODE': 'cpu', 'MODEL_REUSE': '0', 'MODEL_SKIP': '0',
                    'MODEL_EXPERT_BORROW': '1', 'MODEL_EXPERT_SCHEDULER': '1', 'MODEL_PREFETCH': '1'}
        self.assertEqual({key: env.get(key) for key in expected}, expected)
        self.assertIn('MODEL_KV_SPILL', env)
        self.assertNotIn('MODEL_MTP_DIR', env)
        fake = self.folder / 'serve.py'
        keys = sorted(expected.keys() | {'MODEL_KV_SPILL'})
        fake.write_text(
            'import json, os, sys\n'
            'assert sys.stdin.readline().startswith("generate ")\n'
            'assert sys.stdin.readline().strip() == "1 1"\n'
            f'print(json.dumps({{key: os.environ[key] for key in {keys!r}}}), flush=True)\n')
        popen = subprocess.Popen

        def fixture(args, **kwargs):
            self.assertEqual(args, [self.folder / 'native', 'serve'])
            return popen([sys.executable, fake], **kwargs)

        self.addCleanup(chat.engine.close, timeout=3)
        with patch.object(session.subprocess, 'Popen', side_effect=fixture):
            response, _ = chat.engine.request([1], 1)
            self.assertEqual(json.loads(response.readline()), expected | {'MODEL_KV_SPILL': env['MODEL_KV_SPILL']})
        chat.engine.close(timeout=3)
        self.assertRaisesRegex(ValueError, 'Turn off PLE', chat.set, 'ple on')
        self.assertIs(chat.engine.environment['env'], env)
        self.assertEqual(chat.decoder.modes['ple'][0], 'off')
        chat.decoder.lookup_on_disk = False
        chat.set('kv kv0')
        self.assertRaisesRegex(ValueError, 'cannot use disk5. Choose kv0, kv5', chat.set, 'kv disk5')
        self.assertEqual(chat.decoder.modes['kv'][0], 'kv0')
        self.assertEqual(chat.messages[0]['content'], 'Question')
        chat.set('draft off')
        chat.set('ple on')
        chat.set('borrow off')
        chat.set('scheduler off')
        env = chat.engine.environment['env']
        self.assertEqual((env['MODEL_PREFILL'], env['MODEL_LOCK'], env['MODEL_PREFETCH']), ('gpu', '1', '0'))
        self.assertEqual((env['MODEL_DRAFT'], env['MODEL_PLE_PREFETCH']), ('0', '1'))
        self.assertNotIn('MODEL_KV_SPILL', env)

    def test_legacy_inkling_can_borrow_and_uses_dspark_only_with_staged_assets(self):
        info = {'dspark': True, 'expert_schedule_available': True, 'expert_file_bytes': 123,
                'kv_formats': 33, 'kv': 0}
        bundle = self.folder / 'chat-metadata'
        bundle.mkdir()
        decoder = session.DecoderSettings(self.folder / 'bin', bundle, info, {'MODEL_MEMORY': '3G'})
        self.assertIn('borrow', decoder.modes)
        self.assertNotIn('dspark2', decoder.modes['draft'][1])
        draft = self.folder / 'dspark'
        draft.mkdir()
        for name in ('config.json', 'mtp.safetensors', 'model.safetensors'):
            (draft / name).write_bytes(b'fixture')
        decoder = session.DecoderSettings(self.folder / 'bin', bundle, info, {'MODEL_MEMORY': '3G'})
        modes = decoder.select('draft', 'dspark2')
        self.assertEqual(decoder.environment(modes)['MODEL_MTP_DIR'], str(draft.resolve()))
        decoder.modes = modes
        self.assertRaisesRegex(ValueError, 'DSpark needs KV0', decoder.environment, decoder.select('kv', 'kv5'))
        modern = session.DecoderSettings(self.folder / 'bin', bundle, info | {
            'expert_borrow_available': False, 'kv_spill_available': True, 'kv_spill_format': 5,
            'legacy_lookup_disk5_available': True, 'yarn_original': 256,
        }, {})
        self.assertNotIn('borrow', modern.modes)
        modern.modes = modern.select('kv', 'disk5')
        modes = modern.select('draft', 'lookup2')
        modern.check_context(512, modes)
        env = modern.environment(modes)
        self.assertEqual((env['MODEL_DRAFT'], env['MODEL_KV'], env['MODEL_GENERATED_Q4']), ('2', '5', '0'))
        self.assertNotIn('MODEL_YARN', env)
        self.assertNotIn('MODEL_DELTANET_DIRECT_TOKENS', env)

    def test_disk5_embedded_dflash_replay(self):
        info = dict(kv=5, kv_formats=33, kv_spill_available=True, kv_spill_format=5,
                    forward_lookup_available=True, forward_lookup_disk5_available=True,
                    disk5_turn_reuse=True, disk5_aligned_replay=True, dflash=True,
                    ple_prefetch_available=True, yarn_original=256, qsa_available=True)
        binary = self.folder / 'bin'
        old = session.DecoderSettings(binary, self.folder, info, {})
        self.assertNotIn('dflash2', old.modes['draft'][1])
        self.assertNotIn('MODEL_HEAD_GREEDY', old.environment())
        info.update(disk5_dflash_replay=True, expert_projection_version=2,
                    compact_greedy_q4=True, draft_shortlist=True)
        decoder = session.DecoderSettings(binary, self.folder, info, {})
        self.assertEqual(decoder.modes['draft'][0], 'dflash2')
        self.assertEqual(decoder.environment()['MODEL_HEAD_GREEDY'], '1')
        self.assertNotIn('MODEL_DFLASH_ROWS', decoder.environment(decoder.select('draft', 'off')))
        self.assertEqual(session.DecoderSettings(binary, self.folder, info, {'MODEL_DRAFT': '0'}).modes['draft'][0], 'off')
        self.assertEqual(session.DecoderSettings(binary, self.folder, info, {'MODEL_DFLASH': '0'}).modes['draft'][0], 'off')
        self.assertEqual(session.DecoderSettings(binary, self.folder, info, {'MODEL_KV': '0'}).modes['draft'][0], 'off')
        self.assertEqual(
            session.DecoderSettings(binary, self.folder, info, {}, context=512).modes['draft'][0], 'off')
        self.assertEqual(
            session.DecoderSettings(binary, self.folder, info | {'dflash': False}, {}).modes['draft'][0], 'off')
        decoder.modes = decoder.select('kv', 'disk5')
        decoder.modes = decoder.select('draft', 'dflash2')
        env = decoder.environment()
        self.assertEqual((env['MODEL_KV'], env['MODEL_REUSE'], env['MODEL_ALIGNED_PREFIX']), ('5', 'aligned', 'auto'))
        self.assertEqual((env['MODEL_DRAFT'], env['MODEL_DFLASH'], env['MODEL_YARN']), ('7', '1', '0'))
        self.assertEqual((env['MODEL_DRAFT_ADAPT'], env['MODEL_DFLASH_CONF']), ('1', '1'))
        self.assertNotIn('MODEL_DELTANET_DIRECT_TOKENS', env)  # an indexed binary scans every width directly
        self.assertEqual(env['MODEL_VERIFY_FIXED'], 'auto')
        self.assertEqual((env['MODEL_DFLASH_FUSED'], env['MODEL_DFLASH_ROWS']), ('1', '16384'))
        for flag in ('DFLASH_FAST', 'DFLASH_KV16', 'DRAFT_REPAIR', 'VERIFY_SHARE', 'EXPERT_READY'):
            self.assertEqual(env['MODEL_' + flag], '1')
        self.assertRaisesRegex(ValueError, 'disk5', decoder.environment, decoder.select('kv', 'kv0'))
        self.assertRaisesRegex(ValueError, 'PLE', decoder.environment, decoder.select('ple', 'on'))
        self.assertRaisesRegex(ValueError, 'YaRN', decoder.check_context, 512)
        shell = dict(MODEL_DFLASH='1', MODEL_DRAFT='2', MODEL_ALIGNED_PREFIX='128')
        optout = session.DecoderSettings(binary, self.folder, info, shell | dict(
            MODEL_DFLASH_FUSED='0', MODEL_HEAD_GREEDY='0')).environment()
        self.assertEqual(optout['MODEL_HEAD_GREEDY'], '0')
        self.assertNotIn('MODEL_DFLASH_ROWS', optout)
        decoder = session.DecoderSettings(binary, self.folder, info, shell)
        self.assertEqual(decoder.modes['draft'][0], 'dflash2')
        self.assertEqual(decoder.environment()['MODEL_ALIGNED_PREFIX'], '128')
        for choice in ('lookup2', 'off'):
            self.assertNotIn('MODEL_DFLASH', decoder.environment(decoder.select('draft', choice)))
        decoder = session.DecoderSettings(binary, self.folder, info, shell | dict(MODEL_REUSE='0'))
        self.assertEqual(decoder.environment()['MODEL_REUSE'], '0')

    def test_dflash_depth_controllers_and_overrides(self):
        info = dict(kv=5, kv_formats=33, kv_spill_available=True, kv_spill_format=5,
                    forward_lookup_available=True, forward_lookup_disk5_available=True, forward_lookup_kv_formats=33,
                    disk5_turn_reuse=True, disk5_aligned_replay=True, disk5_dflash_replay=True,
                    compact_greedy_q4=True, sme=True, sme_tokens=32)

        def env(shell=None, draft='dflash2', **changes):
            decoder = session.DecoderSettings(self.folder / 'bin', self.folder, info | changes, shell or {})
            return decoder.environment(decoder.select('kv', 'disk5') | decoder.select('draft', draft))

        keys = ('MODEL_DRAFT', 'MODEL_DRAFT_ADAPT', 'MODEL_DFLASH_CONF', 'MODEL_DELTANET_DIRECT_TOKENS')

        def pick(result):
            return tuple(result.get(key) for key in keys)

        self.assertEqual(pick(env()), ('7', '1', '1', '8'))
        self.assertNotIn('MODEL_VERIFY_FIXED', env())  # no routed experts
        # The SME prefill rule is independent of the depth: the runtime cuts the block below the SME threshold.
        for tokens, prefill in ((32, 'cpu'), (4, 'cpu'), (3, 'neon')):
            self.assertEqual(env(sme_tokens=tokens)['MODEL_PREFILL'], prefill)
        self.assertEqual(env({'MODEL_PREFILL': 'neon'})['MODEL_PREFILL'], 'neon')
        # Prompt lookup keeps its depth and gets no controller.
        self.assertEqual(pick(env(draft='lookup2')), ('2', None, None, '3'))
        for shell, expected in (
                ({'MODEL_DRAFT_ADAPT': '0'}, ('7', '0', '1', '8')),
                ({'MODEL_DFLASH_CONF': '0'}, ('7', '1', '0', '8')),
                ({'MODEL_DELTANET_DIRECT_TOKENS': '4'}, ('7', '1', '1', '4')),
                ({'MODEL_DELTANET_DIRECT_TOKENS': '16'}, ('7', '1', '1', '16')),
                ({'MODEL_DFLASH': '1', 'MODEL_DRAFT': '2'}, ('2', '1', '1', '3')),
                ({'MODEL_DFLASH': '1', 'MODEL_DRAFT': '4'}, ('4', '1', '1', '5')),
                ({'MODEL_DRAFT': '2'}, ('7', '1', '1', '8')),  # a depth for prompt lookup
                ({'MODEL_DRAFT': '0'}, ('7', '1', '1', '8')),
                ({'MODEL_DFLASH_AUTO': '0'}, ('7', '1', '1', '8')),
                ({'MODEL_DFLASH_AUTO': '2'}, ('2', None, None, '3'))):  # the runtime refuses two controllers
            with self.subTest(shell=shell):
                self.assertEqual(pick(env(shell)), expected)
        for depth in ('2', '7'):
            decoder = session.DecoderSettings(self.folder / 'bin', self.folder, info,
                                              {'MODEL_DFLASH': '1', 'MODEL_DRAFT': depth})
            self.assertEqual((decoder.modes['draft'][0], decoder.modes['kv'][0]), ('dflash2', 'disk5'))
            self.assertEqual(decoder.environment()['MODEL_DRAFT'], depth)

    def test_kv5_in_ram_is_default_while_context_fits_and_avoids_forced_neon(self):
        info = {'kv': 5, 'kv_formats': 49, 'kv_spill_available': True, 'kv_spill_format': 5,
                'forward_lookup_available': True, 'forward_lookup_kv_formats': 33,
                'forward_lookup_disk5_available': True, 'dspark': True}
        binary = self.folder / 'bin'
        # Default prefers RAM KV5 when context fits, keeping prefix reuse and lookup drafts active without forcing NEON.
        decoder = session.DecoderSettings(binary, self.folder, info, {'MODEL_MEMORY': '8G'})
        self.assertEqual(decoder.modes['kv'], ('kv5', ('kv0', 'kv4', 'kv5', 'disk5')))
        env = decoder.environment()
        self.assertEqual(env['MODEL_KV'], '5')
        self.assertNotIn('MODEL_KV_SPILL', env)
        self.assertNotIn('MODEL_PREFILL', env)
        self.assertNotIn('MODEL_REUSE', env)
        self.assertNotIn('MODEL_THREADS', env)
        self.assertEqual(decoder.modes['draft'][0], 'off')

        # When context exceeds the RAM budget, spill to disk5 automatically unless opted out.
        qwen4_cfg = {
            'model_type': 'qwen4_moe',
            'text_config': {
                'num_attention_heads': 16, 'num_key_value_heads': 2, 'head_dim': 256,
                'layer_types': ['linear_attention'] * 3 + ['full_attention'],
            },
        }
        (self.folder / 'config.json').write_text(json.dumps(qwen4_cfg))
        large_info = dict(info, layers=40, context_limit=262144,
                          weights_bytes=int(2.5 * session.GIB), expert_file_bytes=10 * session.GIB)
        # 10 full-attention layers * ~2.56 GiB > (3G - 2.5G - 1.25G) -> disk5.
        spilled = session.DecoderSettings(binary, self.folder, large_info, {'MODEL_MEMORY': '3G'})
        self.assertEqual(spilled.modes['kv'][0], 'disk5')
        # On 8G budget, 32K context (~346 MiB) fits comfortably in RAM KV5.
        ram_fit = session.DecoderSettings(binary, self.folder, dict(large_info, context_limit=32768), {'MODEL_MEMORY': '8G'})
        self.assertEqual(ram_fit.modes['kv'][0], 'kv5')
        # Explicit opt-out or MODEL_KV stays in RAM even when exceeding budget.
        self.assertEqual(session.DecoderSettings(binary, self.folder, large_info,
                                                 {'MODEL_MEMORY': '3G', 'C2SI_CHAT_NO_KV_SPILL': '1'}).modes['kv'][0], 'kv5')

        # Selecting disk5 explicitly preserves SME (does not force MODEL_PREFILL=neon).
        capable = dict(info, disk5_turn_reuse=True, disk5_aligned_replay=True, sme=True, sme_tokens=32)
        disk_only = session.DecoderSettings(binary, self.folder, capable, {'C2SI_CHAT_KV_SPILL': str(self.folder)})
        self.assertEqual(disk_only.modes['kv'][0], 'disk5')
        self.assertNotIn('MODEL_PREFILL', disk_only.environment())
        # With SME available, forward lookup uses MODEL_PREFILL=cpu + MODEL_SME_DECODE=0 instead of forcing NEON.
        sme_lookup = disk_only.environment(disk_only.select('draft', 'lookup2'))
        self.assertEqual((sme_lookup['MODEL_PREFILL'], sme_lookup['MODEL_SME_DECODE']), ('cpu', '0'))
        # Explicit shell MODEL_PREFILL=neon is still honored.
        neon_override = session.DecoderSettings(binary, self.folder, capable, {'MODEL_PREFILL': 'neon'})
        self.assertEqual(neon_override.environment(neon_override.select('draft', 'lookup2'))['MODEL_PREFILL'], 'neon')

        self.assertNotIn('MODEL_ALIGNED_PREFIX', session.DecoderSettings(
            binary, self.folder, capable, {'C2SI_CHAT_KV_SPILL': str(self.folder)}).environment())
        automatic = dict(capable, disk5_auto_prefix=True, expert_projection_version=2)
        for override, expected in (({}, 'auto'), ({'MODEL_ALIGNED_PREFIX': '0'}, '0'),
                                   ({'MODEL_ALIGNED_PREFIX': '128'}, '128'), ({'MODEL_REUSE': '0'}, None),
                                   ({'MODEL_REUSE': 'turn'}, None)):
            current = session.DecoderSettings(binary, self.folder, automatic,
                                              dict(override, C2SI_CHAT_KV_SPILL=tempfile.gettempdir()))
            self.assertEqual(current.environment().get('MODEL_ALIGNED_PREFIX'), expected)
        # A forward-only decoder resumes a chat only from disk5, so it starts there even when the context fits in RAM.
        chat = session.DecoderSettings(binary, self.folder, dict(automatic, context_limit=32768), {'MODEL_MEMORY': '8G'})
        self.assertEqual(chat.modes['kv'][0], 'disk5')
        current = session.DecoderSettings(binary, self.folder, automatic, {'C2SI_CHAT_KV_SPILL': tempfile.gettempdir()})
        self.assertEqual(current.environment()['MODEL_EXPERT_READY'], '1')
        self.assertEqual(current.environment()['MODEL_DRAFT'], '0')
        self.assertNotIn('MODEL_EXPERT_READY', current.environment(current.select('kv', 'kv0')))
        optout = session.DecoderSettings(binary, self.folder, automatic,
                                         {'C2SI_CHAT_KV_SPILL': tempfile.gettempdir(), 'MODEL_EXPERT_READY': '0'})
        self.assertEqual(optout.environment()['MODEL_EXPERT_READY'], '0')
        self.assertNotIn('MODEL_ALIGNED_PREFIX', current.environment(current.select('draft', 'lookup2')))
        self.assertNotIn('MODEL_ALIGNED_PREFIX', current.environment(current.select('kv', 'kv0')))
        for override, expected in (({}, 'aligned'), ({'MODEL_REUSE': '0'}, '0'), ({'QWEN_REUSE': '0'}, '0')):
            current = session.DecoderSettings(binary, self.folder, capable,
                                              dict(override, C2SI_CHAT_KV_SPILL=tempfile.gettempdir()))
            self.assertEqual(current.environment()['MODEL_REUSE'], expected)
            self.assertEqual(current.environment()['MODEL_KV'], '5')
        for mode in ('turn', 'aligned'):
            request = {'MODEL_REUSE': mode, 'C2SI_CHAT_KV_SPILL': tempfile.gettempdir()}
            old = session.DecoderSettings(binary, self.folder, info, request)
            self.assertEqual(old.environment()['MODEL_REUSE'], '0')
            current = session.DecoderSettings(binary, self.folder, dict(info, disk5_turn_reuse=True), request)
            self.assertEqual(current.environment()['MODEL_REUSE'], mode)
            self.assertEqual(current.environment(current.select('draft', 'lookup2'))['MODEL_REUSE'], '0')
        decoder.modes = decoder.select('draft', 'lookup2')
        self.assertEqual(decoder.environment()['MODEL_DRAFT'], '2')
        decoder.modes = decoder.select('draft', 'off')
        decoder.modes = decoder.select('kv', 'kv4')
        self.assertNotIn('MODEL_KV_SPILL', decoder.environment())
        self.assertRaisesRegex(ValueError, 'cannot use kv4. Choose kv0, kv5, disk5',
                               decoder.environment, decoder.select('draft', 'lookup2'))
        legacy = session.DecoderSettings(binary, self.folder, info | {'kv_formats': 0},
                                         {'C2SI_CHAT_KV_SPILL': tempfile.gettempdir()})
        self.assertEqual(legacy.modes['kv'], ('disk5', ()))
        explicit = session.DecoderSettings(binary, self.folder, info, {'MODEL_DRAFT': '2'}).environment()
        self.assertEqual((explicit['MODEL_KV'], explicit['MODEL_DRAFT']), ('5', '2'))
        self.assertNotIn('MODEL_KV_SPILL', explicit)
        external = session.DecoderSettings(binary, self.folder, info,
                                           {'MODEL_DRAFT': '2', 'MODEL_MTP_DIR': '/d',
                                            'C2SI_CHAT_KV_SPILL': tempfile.gettempdir()})
        self.assertRaisesRegex(ValueError, 'require RAM KV', external.environment)
        for request in ({}, {'C2SI_CHAT_NO_KV_SPILL': '1'}):  # the external head verifies against KV0 only
            ram = session.DecoderSettings(binary, self.folder, info, dict(request, MODEL_DRAFT='2', MODEL_MTP_DIR='/d')).environment()
            self.assertEqual((ram['MODEL_KV'], ram['MODEL_MTP_DIR']), ('0', '/d'))
        # Opt-out, explicit shell choices and decoders without kv5 or spill keep the RAM format.
        for name, env_in, changed in (
                ('opt-out', {'C2SI_CHAT_NO_KV_SPILL': '1', 'C2SI_CHAT_KV_SPILL': '/x'}, {}),
                ('explicit KV', {'MODEL_KV': '4'}, {}),
                ('no spill', {}, {'kv_spill_available': False}),
                ('no kv5', {}, {'kv_formats': 17})):
            with self.subTest(name):
                other = session.DecoderSettings(binary, self.folder, info | changed, env_in)
                self.assertNotEqual(other.modes['kv'][0], 'disk5')
                self.assertNotIn('MODEL_KV_SPILL', other.environment())
        # An explicit directory still wins over the system temp default, and disk5 stays selectable after an opt-out.
        self.assertEqual(session.DecoderSettings(binary, self.folder, info, {'C2SI_CHAT_KV_SPILL': '/d'})
                         .environment()['MODEL_KV_SPILL'], '/d')
        optout = session.DecoderSettings(binary, self.folder, info, {'C2SI_CHAT_NO_KV_SPILL': '1'})
        self.assertIn('disk5', optout.modes['kv'][1])

    def test_compact_kv_bytes_prefers_runtime_info_with_legacy_fallback(self):
        binary = self.folder / 'bin'
        base_info = {
            'kv': 5, 'kv_formats': 49, 'kv_spill_available': True, 'kv_spill_format': 5,
            'forward_lookup_available': True, 'forward_lookup_kv_formats': 33,
            'forward_lookup_disk5_available': True, 'dspark': True,
            'context_limit': 262144, 'weights_bytes': int(2.5 * session.GIB),
            'expert_file_bytes': 10 * session.GIB,
        }
        # Runtime metadata works without config.json for arbitrary user-selected contexts.
        fixed = 10 * 2 * 128 * 2 * 256 * 2
        group = 10 * 2 * (128 * 2 * 256 + (256 + 128) * 4)
        runtime_info = dict(base_info, compact_kv_fixed_bytes=fixed, compact_kv_group_bytes=group,
                            compact_kv_group_tokens=128)
        for bad_ctx in (None, 0, -1, True, '128'):
            self.assertIsNone(experiments.compact_kv_bytes(self.folder, binary, runtime_info, bad_ctx))
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, runtime_info, 1), fixed + group)
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, runtime_info, 128), fixed + group)
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, runtime_info, 129), fixed + 2 * group)
        custom_group_info = dict(runtime_info, compact_kv_group_tokens=64)
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, custom_group_info, 65), fixed + 2 * group)

        # Runtime metadata takes precedence over any stale/conflicting config.json on disk.
        (self.folder / 'config.json').write_text(json.dumps({
            'hidden_size': 128, 'num_attention_heads': 2, 'num_key_value_heads': 1, 'num_hidden_layers': 1,
        }))
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, runtime_info, 32768), fixed + 256 * group)
        self.assertEqual(session.DecoderSettings(binary, self.folder, runtime_info, {'MODEL_MEMORY': '3G'}).modes['kv'][0], 'disk5')
        self.assertEqual(session.DecoderSettings(binary, self.folder, runtime_info, {'MODEL_MEMORY': '8G'},
                                                 context=32768).modes['kv'][0], 'kv5')

        # Qwen4 disk5 + SME remains intact under runtime KV metadata.
        qwen4_sme = dict(runtime_info, sme=True, sme_tokens=32, disk5_turn_reuse=True,
                         disk5_aligned_replay=True, disk5_auto_prefix=True, expert_projection_version=2)
        spilled_sme = session.DecoderSettings(binary, self.folder, qwen4_sme, {'MODEL_MEMORY': '3G'})
        self.assertEqual(spilled_sme.modes['kv'][0], 'disk5')
        self.assertNotIn('MODEL_PREFILL', spilled_sme.environment())
        lookup_env = spilled_sme.environment(spilled_sme.select('draft', 'lookup2'))
        self.assertEqual((lookup_env['MODEL_PREFILL'], lookup_env['MODEL_SME_DECODE']), ('cpu', '0'))

        # External DSpark KV0 remains intact alongside runtime KV metadata.
        draft = self.folder / 'dspark'
        draft.mkdir()
        for name in ('config.json', 'mtp.safetensors', 'model.safetensors'):
            (draft / name).write_bytes(b'fixture')
        dspark_ram = session.DecoderSettings(binary, self.folder, runtime_info,
                                             {'MODEL_MEMORY': '8G', 'MODEL_DRAFT': '2', 'MODEL_MTP_DIR': '/d'},
                                             context=32768).environment()
        self.assertEqual((dspark_ram['MODEL_KV'], dspark_ram['MODEL_MTP_DIR']), ('0', '/d'))
        dspark_select = session.DecoderSettings(binary, self.folder, runtime_info, {'MODEL_MEMORY': '8G'}, context=32768)
        dspark_select.modes = dspark_select.select('kv', 'kv0')
        dspark_select.modes = dspark_select.select('draft', 'dspark2')
        self.assertEqual(dspark_select.environment()['MODEL_MTP_DIR'], str(draft.resolve()))
        self.assertRaisesRegex(ValueError, 'DSpark needs KV0', dspark_select.environment,
                               dspark_select.select('kv', 'disk5'))

        # Legacy binaries without compact_kv_* fields fall back to config.json and return None when missing.
        (self.folder / 'config.json').unlink()
        self.assertIsNone(experiments.compact_kv_bytes(self.folder, binary, base_info, 32768))
        (self.folder / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_moe',
            'text_config': {
                'num_attention_heads': 16, 'num_key_value_heads': 2, 'head_dim': 256,
                'layer_types': ['linear_attention'] * 3 + ['full_attention'],
            },
        }))
        expected_1_layer = 1 * 2 * (2 * 128 * 256 * 2 + 256 * (128 * 2 * 256 + (256 + 128) * 4))
        self.assertEqual(experiments.compact_kv_bytes(self.folder, binary, base_info, 32768), expected_1_layer)
        self.assertEqual(session.DecoderSettings(binary, self.folder, base_info, {'MODEL_MEMORY': '3G'}).modes['kv'][0], 'disk5')

    def test_thread_count_comes_from_the_env_or_a_sidecar_file_only(self):
        info = {'kv': 0, 'kv_formats': 1}
        binary = self.folder / 'bin'
        make = lambda env: session.DecoderSettings(binary, self.folder, info, env).environment().get('MODEL_THREADS')
        self.assertIsNone(make({}))
        self.assertEqual(make({'C2SI_CHAT_THREADS': '6'}), '6')
        self.assertEqual(make({'MODEL_THREADS': '3'}), '3')
        self.assertEqual(make({'C2SI_CHAT_THREADS': '6', 'MODEL_THREADS': '3'}), '6')
        for bad in ('0', 'x', '-2', ''):
            self.assertIsNone(make({'C2SI_CHAT_THREADS': bad}))
        sidecar = self.folder / 'bin.chat-threads'
        sidecar.write_text('5\n')
        self.assertEqual(make({}), '5')
        self.assertEqual(make({'C2SI_CHAT_THREADS': '7'}), '7')

    def test_disk5_prefetch_profile_only_matches_the_measured_budget(self):
        info = {'kv': 5, 'kv_formats': 33, 'kv_spill_available': True, 'kv_spill_format': 5,
                'expert_schedule_available': True, 'forward_lookup_available': True,
                'forward_lookup_kv_formats': 33, 'forward_lookup_disk5_available': True}
        binary = self.folder / 'bin'
        (self.folder / 'bin.chat-no-prefetch').write_text('3G\n')
        def settings(**extra):
            return session.DecoderSettings(binary, self.folder, info,
                                           dict(MODEL_MEMORY='3G', C2SI_CHAT_KV_SPILL=str(self.folder), **extra))
        decoder = settings()
        self.assertEqual(decoder.environment()['MODEL_PREFETCH'], '0')
        self.assertEqual(settings(MODEL_PREFETCH='4').environment()['MODEL_PREFETCH'], '4')
        self.assertNotIn('MODEL_PREFETCH', decoder.environment(memory='6G'))
        self.assertNotIn('MODEL_PREFETCH', decoder.environment(decoder.select('kv', 'kv0')))
        self.assertNotIn('MODEL_PREFETCH', decoder.environment(decoder.select('draft', 'lookup2')))
        self.assertEqual(decoder.environment(decoder.select('scheduler', 'on'))['MODEL_PREFETCH'], '1')

    def test_qwen4_encode_caches_identical_segments_and_invalidates_on_file_change(self):
        from frontend.chat import qwen4
        qwen4._encode_cache.clear()
        tok = self.folder / 'tokenizer.json'
        tok.write_text('v1')
        segments = [qwen4.Segment('<|im_start|>user\n', True), qwen4.Segment('hi', False)]
        with patch.object(qwen4, '_encode_segments', side_effect=[[10, 20], [10, 21]]) as raw:
            first = qwen4.encode(tok, segments)
            first.append(999)
            second = qwen4.encode(tok, segments)
            self.assertEqual(second, [10, 20])
            self.assertEqual(raw.call_count, 1)
            tok.write_text('v1-updated')
            third = qwen4.encode(tok, segments)
            self.assertEqual(third, [10, 21])
            self.assertEqual(raw.call_count, 2)

    def test_lookup_lists_compatible_cache_formats_and_preserves_yarn_context(self):
        info = {'kv': 4, 'kv_formats': 49, 'kv_spill_available': True, 'kv_spill_format': 5,
                'forward_lookup_available': True, 'forward_lookup_kv_formats': 33,
                'forward_lookup_disk5_available': True, 'yarn_original': 256}
        decoder = session.DecoderSettings(self.folder / 'bin', self.folder, info, {'MODEL_KV': '4'})
        self.assertRaisesRegex(ValueError, 'cannot use kv4. Choose kv0, kv5, disk5',
                               decoder.environment, decoder.select('draft', 'lookup2'))
        decoder.modes = decoder.select('kv', 'disk5')
        self.assertNotIn('MODEL_YARN', decoder.environment())
        modes = decoder.select('draft', 'lookup2')
        self.assertRaisesRegex(ValueError, 'Set /context 256 or turn drafts off', decoder.check_context, 512, modes)
        decoder.check_context(256, modes)
        self.assertEqual(decoder.environment(modes)['MODEL_YARN'], '0')
        self.assertEqual(decoder.environment(modes)['MODEL_DELTANET_DIRECT_TOKENS'], '3')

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
        transcript = [event for event in events(output, telemetry=True) if event[0] != 'STATUS']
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
        self.assertEqual([event for event in events(result, telemetry=True) if event[0] != 'STATUS'],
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
                    ('ERROR', f'The prompt uses {count} tokens of 8 available. At least one token is needed '
                              'for the reply. Shorten and resend this prompt.'), ('CONTEXT', '0 8'), ('DONE', '')])

    def test_compaction_uses_a_bounded_reserve_and_keeps_the_inkling_transcript(self):
        def user(content):
            return {'role': 'user', 'content': content}

        old = [user('Old ' + 'x' * 40), {'role': 'assistant', 'content': 'Old answer'}]
        assistant = {'role': 'assistant', 'content': 'Recent answer', 'reasoning_content': 'private' * 40}
        recent = [user('Recent prompt'), assistant]
        current = user('Latest prompt')
        captured = []

        def encode(messages):
            captured.append(messages)
            return encode_tool_messages(formatted, messages, self.codec, set(BY_TOKEN))

        kept = [recent[0], {'role': 'assistant', 'content': assistant['content']}, current]
        desired = len(encode(kept))
        context = 256
        reserve = min(220, context // 4)
        kept[-1]['content'] += 'y' * (context - reserve - desired)
        chat = session.Chat(Engine('fixture', []), self.codec, encode, TextSpec(VOCAB, context, (CONTROLS[session.STOP],)),
                            context, controls=CONTROLS, templated=True)
        chat.messages = old + recent
        chat.set('output 220')
        # An individually oversized prompt must not commit an omission or make a native request.
        failed = StringIO()
        with patch.object(Engine, 'request') as native:
            session.run(session.Wire(BytesIO(frame('SEND', 'z' * context)), failed), chat)
        native.assert_not_called()
        self.assertEqual(chat.messages, old + recent)
        self.assertEqual((chat.history_start, chat.omit_reasoning), (0, False))
        self.assertNotIn('NOTICE', [tag for tag, _ in events(failed)])
        reply = [CONTROLS[session.MODEL], CONTROLS[session.TEXT], ord('A'), CONTROLS[session.STOP]]
        out = StringIO()
        with patch.object(Engine, 'request', return_value=(iter(
                [f'TOKEN {i}\n' for i in reply] + ['METRICS {}\n']), None)) as native:
            session.run(session.Wire(BytesIO(frame('SEND', current['content'])), out), chat)
        self.assertEqual(native.call_args.args[1], reserve)
        self.assertEqual(captured[-1], kept)
        self.assertEqual(chat.messages[:5], old + recent + [current])
        self.assertEqual((chat.history_start, chat.omit_reasoning), (2, True))
        self.assertIn(('NOTICE', 'Earlier reasoning is excluded from subsequent prompts. '
                       'Omitted 1 older turn from the model prompt. The transcript is still available.'), events(out))
        captured.clear()
        chat.fit_prompt([*chat.messages, user('Next')], len(chat.messages))
        self.assertNotIn(old[0], captured[0])

    def test_output_limit_automatically_extends_one_answer_and_aggregates_stats(self):
        stop = CONTROLS[session.STOP]
        chat = session.Chat(Engine('fixture', []), self.codec, lambda _: [42], TextSpec(VOCAB, 32, (stop,)),
                            32, controls={})
        chat.set('output 4')
        out = StringIO()
        chunks = ['Part', ' two', ' and', ' con', 'tinu', ' ing']
        bodies = iter([list(map(ord, chunk)) for chunk in chunks] + [[ord('!'), stop]])

        def native(ids, cap):
            self.assertEqual(cap, 4)
            metrics = {'prompt_tokens': len(ids), 'reused_tokens': len(ids) - 1, 'prefill_ms': 2, 'decode_ms': 1}
            return iter([f'TOKEN {i}\n' for i in next(bodies)] + [f'METRICS {json.dumps(metrics)}\n']), None

        with (patch.object(Engine, 'request', side_effect=native) as request,
              patch.object(session.time, 'perf_counter', return_value=100)):
            session.run(session.Wire(BytesIO(frame('SEND', 'question')), out), chat)
        answer = ''.join(chunks) + '!'
        self.assertEqual([call.args[0] for call in request.call_args_list],
                         [[42, *map(ord, ''.join(chunks[:i]))] for i in range(len(chunks) + 1)])
        self.assertEqual(events(out), [('TEXT', answer),
                                     ('STATS', 'Prefill 7 tok · 500.0 tok/s   Decode 19 tok · 2714.3 tok/s   '
                                               'Reused 84 tok   First token 0.0 s'), ('DONE', '')])
        self.assertEqual([m['content'] for m in chat.messages], ['question', answer])
        self.assertIsNone(chat.partial_turn)

    def test_auto_compaction_preserves_the_tail_without_a_hidden_transcript_turn(self):
        context = 200
        question, answer = 'Original ' + 'x' * 161, '0123456789uvwxyz'
        rendered = []
        def encode(messages):
            rendered.append('\n'.join(m['content'] for m in messages))
            return list(map(ord, rendered[-1]))
        chat = session.Chat(Engine('fixture', []), self.codec, encode, TextSpec(VOCAB, context, ()),
                            context, controls={})
        chat.set('output 16')
        out = StringIO()
        rows = [iter([f'TOKEN {ord(c)}\n' for c in chunk] + ['METRICS {}\n']) for chunk in [answer, '!']]
        with patch.object(Engine, 'request', side_effect=[(row, None) for row in rows]) as request:
            session.run(session.Wire(BytesIO(frame('SEND', question)), out), chat)
        self.assertEqual(request.call_count, 2)
        self.assertIn('Earlier question (excerpt): Original', rendered[-1])
        self.assertIn('wxyz', rendered[-1])
        self.assertEqual([m['content'] for m in chat.messages], [question, answer + '!'])
        self.assertEqual([k for k, _ in events(out)], ['TEXT', 'NOTICE', 'DONE'])

    def test_auto_continuation_stops_after_repetition_error_or_closed_wire(self):
        for stop in ('repeat', 'error', 'closed'):
            with self.subTest(stop=stop):
                chat = session.Chat(Engine('fixture', []), self.codec, lambda _: [42], TextSpec(VOCAB, 64, ()),
                                    64, controls={})
                chat.set('output 4')
                out = StringIO()
                wire = session.Wire(BytesIO(frame('SEND', 'question')), out)
                calls = []
                chunk = 'Part'

                def native(ids, cap):
                    calls.append(ids)
                    if len(calls) == 1 and stop == 'closed':
                        wire.closed = True
                    if len(calls) == 2 and stop == 'error':
                        return iter(('TOKEN 88\n', f'TOKEN {VOCAB}\n')), None
                    return iter([f'TOKEN {ord(c)}\n' for c in chunk] + ['METRICS {}\n']), None

                with patch.object(Engine, 'request', side_effect=native):
                    session.run(wire, chat)
                self.assertEqual(len(calls), 1 if stop == 'closed' else 2)
                self.assertEqual(chat.messages[-1]['content'],
                                 chunk * 2 if stop == 'repeat' else chunk + ('X' if stop == 'error' else ''))
                if stop != 'closed':
                    self.assertIn('invalid token IDs' if stop == 'error' else 'no visible progress',
                                  next(v for k, v in events(out) if k == 'NOTICE'))

    def test_thinking_keeps_exact_ids_until_visible_answer_or_real_limit(self):
        stop, think = CONTROLS[session.STOP], CONTROLS[session.THINK]
        pieces = [[think, ord('a'), ord('b')], [ord('c'), CONTROLS[session.END], CONTROLS[session.MODEL]],
                  [CONTROLS[session.TEXT], ord('A'), stop]]
        for deadline, expected in ((None, 3), (session.CONTINUATION_SECONDS, 2)):
            with self.subTest(deadline=deadline):
                ctx = 32
                chat = session.Chat(Engine('fixture', []), self.codec, lambda _: [42],
                                    TextSpec(VOCAB, ctx, (stop,)), ctx, controls=CONTROLS)
                chat.set('output 3')
                out = StringIO()
                rows = [[*piece] for piece in pieces]
                if deadline is not None:
                    rows[1] = list(map(ord, 'cde'))  # Still reasoning at the second cutoff.
                streams = [(iter([f'TOKEN {i}\n' for i in row] + ['METRICS {}\n']), None) for row in rows]
                with (patch.object(Engine, 'request', side_effect=streams) as request,
                      patch.object(session.time, 'monotonic', side_effect=[0, deadline] if deadline is not None else [0])):
                    session.run(session.Wire(BytesIO(frame('SEND', 'question')), out), chat)
                self.assertEqual(request.call_count, expected)
                self.assertEqual(request.call_args_list[1].args[0], [42, *rows[0]])
                if deadline is None:
                    self.assertEqual(events(out), [('TEXT', 'A'), ('DONE', '')])
                    self.assertEqual(chat.messages[-1]['reasoning_content'], 'abc')
                else:
                    self.assertIn('timed out', next(v for k, v in events(out) if k == 'NOTICE'))
                    self.assertFalse(chat.messages)

    def test_complete_inkling_tool_crosses_an_exact_chunk_boundary_once(self):
        request = tool('write', {'path': 'cross-chunk.txt', 'content': 'fixture'})
        ids = self.codec.encode(request, add_special_tokens=False).ids
        cap = len(ids) // 2 + 2
        pieces = [self.codec.decode(ids[:cap], skip_special_tokens=False), self.codec.decode(ids[cap:], skip_special_tokens=False)]
        out, prompts, messages = self.simulate(frame('SEND', 'save') + frame('YES', NONCE),
                                               [*pieces, 'Saved.' + session.STOP], output_limit=cap)
        self.assertEqual([k for k, _ in out], ['TOOL', 'CONFIRM', 'TOOLOUT', 'TOOLEND', 'TEXT', 'DONE'])
        self.assertEqual(prompts[1], prompts[0] + ids[:cap])
        self.assertEqual([m['role'] for m in messages], ['user', 'assistant', 'tool', 'assistant'])
        self.assertEqual((self.folder / 'cross-chunk.txt').read_text(), 'fixture')

    def test_continua_pins_or_extracts_the_previous_visible_answer(self):
        def encode(messages):
            return list(map(ord, '\n'.join(m['content'] for m in messages)))

        for context, excerpts in ((512, False), (170, True), (24, None)):
            with self.subTest(context=context):
                original = 'Original question ' + 'x' * 140
                partial = 'Long answer ' + 'y' * 150 + ' last visible words'
                chat = session.Chat(Engine('fixture', []), self.codec, encode, TextSpec(VOCAB, context, ()),
                                    context, controls={})
                history = [{'role': 'user', 'content': original}, {'role': 'assistant', 'content': partial}]
                chat.messages = history.copy()
                chat.partial_turn = 0
                out = StringIO()
                with patch.object(Engine, 'request', return_value=(iter(('TOKEN 65\n', 'METRICS {}\n')), None)) as native:
                    session.run(session.Wire(BytesIO(frame('SEND', 'continua')), out), chat)
                if excerpts is None:
                    native.assert_not_called()
                    self.assertIn('excerpts', next(v for k, v in events(out) if k == 'ERROR'))
                else:
                    native.assert_called_once()
                    prompt = ''.join(map(chr, native.call_args.args[0]))
                    self.assertIn('last visible words', prompt)
                    self.assertTrue(prompt.endswith('continua'))
                    self.assertEqual(original in prompt, not excerpts)
                    self.assertEqual(partial in prompt, not excerpts)
                    self.assertNotIn('transcript', prompt)
                    self.assertEqual(any(k == 'NOTICE' for k, _ in events(out)), excerpts)
                self.assertEqual(chat.messages[:2], history)

    def test_thinking_or_truncated_call_does_not_create_a_fake_answer(self):
        for body in ([CONTROLS[session.THINK], ord('A'), ord('B')],
                     [CONTROLS[session.MODEL], CONTROLS[session.INVOKE], ord('{')]):
            with self.subTest(body=body):
                chat = session.Chat(Engine('fixture', []), self.codec, lambda _: [42],
                                    TextSpec(VOCAB, 4, (CONTROLS[session.STOP],)), 4, controls=CONTROLS,
                                    workspace=self.workspace, tools=('write',), effort_options=('low',))
                chat.set('output 3')
                out = StringIO()
                with patch.object(Engine, 'request', return_value=(iter(
                        [f'TOKEN {i}\n' for i in body] + ['METRICS {}\n']), None)) as native:
                    session.run(session.Wire(BytesIO(frame('SEND', 'question')), out), chat)
                native.assert_called_once()
                self.assertEqual(chat.messages, [])
                self.assertFalse(any(tag in ('TEXT', 'TOOL', 'CONFIRM') for tag, _ in events(out)))
                notice = next(v.casefold() for tag, v in events(out) if tag == 'NOTICE')
                self.assertIn('not run' if CONTROLS[session.INVOKE] in body else 'resend', notice)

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
        for filename, label, tools in (('bin', self.folder.name, {'read'}), ('custom', 'custom', set())):
            output = StringIO()
            chat = session.Chat(Engine('mock-decoder', [], env={'MODEL_MEMORY': '3G'}), self.codec, lambda _: [1], TextSpec(VOCAB, 4096, ()),
                                4096, controls={}, tools=tools)
            chat.ram_max = 16
            args = ['--binary', str(self.folder / filename), '--model', str(self.folder / 'chat-metadata'),
                    '--workspace', str(self.folder)]
            with (patch.object(session, 'open_chat', return_value=chat),
                  patch.object(session, 'pi_resources', return_value={}),  # not the skills in this machine's home
                  patch.object(sys, 'stdin', SimpleNamespace(buffer=BytesIO(frame('NEW') + frame('QUIT')))), redirect_stdout(output)):
                self.assertEqual(session.main(args), 0)
            mode = 'file tools' if tools else 'chat only'
            opened = [('READY', f'{label} · {mode}'),
                      ('SETTINGS', 'effort - -\nram 3221225472 16\ncontext 4096 4096\noutput 4096'), ('CONTEXT', '0 4096')]
            self.assertEqual(events(output, telemetry=True), [*opened, *opened, ('DONE', '')])  # NEW opens it again

    def test_effort_and_context_updates_are_atomic_and_keep_history(self):
        def renderer(mode):
            if mode == 'off':
                raise ValueError('incompatible template')
            size = 8 if mode == 'high' else 4
            return (lambda _: [2] * size), ()

        initial, _ = renderer('low')
        chat = session.Chat(Engine('mock-decoder', [], env={'MODEL_MEMORY': '3G'}), self.codec, initial, TextSpec(VOCAB, 12, ()), 12, controls={},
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
        self.assertIn(('SETTINGS', 'effort high low,high,off\nram 3221225472 16\ncontext 10 12\noutput 12'), parts)

    def test_output_budget_honors_free_context_and_settings(self):
        chat = session.Chat(Engine('mock-decoder', []), self.codec, lambda _: [1] * 100,
                            TextSpec(VOCAB, 2048, ()), 2048, controls={})
        wire = session.Wire(BytesIO(), StringIO())
        reply = SimpleNamespace(tokens=[], metrics={})
        with patch.object(chat.engine, 'stream', return_value=reply) as stream:
            for setting, expected in ((None, 1948), ('output 512', 512), ('context 300', 200)):
                if setting:
                    chat.set(setting)
                chat.generate([], wire)
                self.assertEqual(stream.call_args.args[1], expected)
            for invalid in ('output 0', 'output 2049'):
                with self.assertRaises(ValueError):
                    chat.set(invalid)
            self.assertEqual(chat.output_limit, 512)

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
                         ['effort - -\nram 671088640 4\ncontext 64 64\noutput 64'] * 5)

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


class PiResources(unittest.TestCase):
    """pi's skills and prompt templates: Markdown with frontmatter, read from the same folders pi reads."""

    def test_skills_and_templates_are_found_first_name_wins(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            home, repo = root / 'home', root / 'repo'
            (repo / '.git').mkdir(parents=True)
            work = repo / 'app'
            for base, description in ((repo / '.agents/skills/pdf', 'Project PDF tools'),
                                      (home / '.agents/skills/pdf', 'Global PDF tools'),
                                      (home / '.pi/agent/skills/x/bad', 'Bad name')):
                base.mkdir(parents=True)
                name = 'Bad_Name' if 'bad' in str(base) else 'pdf'
                (base / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: >\n  {description}\n---\nUse pdftotext.\n')
            prompts = home / '.pi/agent/prompts'
            prompts.mkdir(parents=True)
            (prompts / 'review.md').write_text('---\ndescription: Review code\nargument-hint: "[focus]"\n---\nReview $1 with care; also ${@:2}.\n')
            (prompts / 'help.md').write_text('Shadowed by the interface.\n')
            (prompts / 'plain.md').write_text('\nFirst line is the description.\n')
            work.mkdir()
            found = session.pi_resources(work, home=home)
            self.assertEqual(sorted(found), ['plain', 'review', 'skill:pdf'])
            self.assertEqual(found['skill:pdf'][1], 'Project PDF tools')  # the nearer folder wins
            self.assertEqual(found['review'][1], 'Review code [focus]')
            self.assertEqual(found['plain'][1], 'First line is the description.')
            self.assertEqual(session.expand_command('/review "the parser" a b', found),
                             'Review the parser with care; also a b.\n')
            skill = session.expand_command('/skill:pdf read report.pdf', found)
            self.assertTrue(skill.startswith('<skill name="pdf" location="'))
            self.assertIn('Use pdftotext.', skill)
            self.assertTrue(skill.endswith('</skill>\n\nread report.pdf'))
            long = {'skill:long': ('skill', '', 'SKILL.md', 'x' * 20000)}
            for context, size in ((8192, session.MAX_SKILL_CHARS), (2048, 3072)):  # about a third of the window
                skill = session.expand_command('/skill:long', long, context)
                self.assertIn('\n' + 'x' * size + '\n[Cut to fit the context window.]', skill)
            self.assertEqual(session.expand_command('/unknown x', found), '/unknown x')
            self.assertEqual(session.expand_command('plain text', found), 'plain text')

    def test_template_arguments_follow_pi(self):
        fill = session.fill_template
        self.assertEqual(fill('$1|$2|$@|$ARGUMENTS', '"a b" c'), 'a b|c|a b c|a b c')
        self.assertEqual(fill('${2:-none}|${@:-all}|${@:2}|${@:1:1}', ''), 'none|all||')
        self.assertEqual(fill('$3', 'unbalanced "quote'), '')


class ReviewFixes(unittest.TestCase):
    def test_stopped_turn_restores_history_view(self):
        seen = []

        def encode(messages):
            seen.append([m['content'] for m in messages])
            return [1] * sum(len(m['content']) for m in messages)

        engine = unittest.mock.Mock()
        engine.stream.side_effect = ValueError('stopped')
        engine.environment = {'env': {}}
        chat = session.Chat(engine, FixtureTokenizer(), encode, TextSpec(VOCAB, 64, ()), 40, controls={})
        chat.messages = [{'role': 'user', 'content': 'name is Ada'}, {'role': 'assistant', 'content': 'ok',
                                                                     'reasoning_content': 'thinking'}]
        chat.used = 15
        wire = session.Wire(BytesIO(frame('SEND', 'x' * 30)), StringIO())
        wire.stop.set()
        session.run(wire, chat)
        self.assertEqual(chat.history_start, 0)
        self.assertFalse(chat.omit_reasoning)
        self.assertEqual(chat.used, 15)
        engine.stream.side_effect = None
        engine.stream.return_value = SimpleNamespace(tokens=[65], metrics={})
        wire2 = session.Wire(BytesIO(frame('SEND', 'who?')), StringIO())
        session.run(wire2, chat)
        self.assertIn('name is Ada', seen[-1])

    def test_unexpected_stream_error_closes_decoder(self):
        engine = unittest.mock.Mock()
        engine.stream.side_effect = RuntimeError('boom')
        engine.environment = {'env': {}}
        chat = session.Chat(engine, FixtureTokenizer(), lambda _: [1], TextSpec(VOCAB, 64, ()), 64, controls={})
        out = StringIO()
        session.run(session.Wire(BytesIO(frame('SEND', 'hi')), out), chat)
        engine.close.assert_called_once_with(timeout=3)
        self.assertIn(('ERROR', 'RuntimeError: boom'), events(out))

    def test_context_resize_rebuilds_project_instructions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / '.git').mkdir()
            (root / 'AGENTS.md').write_text('x' * 10000)
            render = session.with_system(lambda mode: (lambda msgs: [1] * len(msgs[0]['content']), ()), root, 8192)
            chat = session.Chat(unittest.mock.Mock(environment={'env': {}}), FixtureTokenizer(), render('none')[0],
                                TextSpec(VOCAB, 8192, ()), 8192, controls={}, render_effort=render, effort='none')
            before = len(chat.encode([]))
            chat.set('context 2048')
            after = len(chat.encode([]))
            self.assertGreater(before, after)
            self.assertLessEqual(after, 2048)

    def test_partial_vm_stat_uses_conservative_moe_budget(self):
        partial = 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down: 100.\n'
        completed = subprocess.CompletedProcess(['/usr/bin/vm_stat'], 0, partial, '')
        with patch.object(session.subprocess, 'run', return_value=completed):
            self.assertIsNone(session.memory_in_use())
            info = {'weights_bytes': 2 * session.GIB, 'expert_bytes': 14 * session.GIB}
            self.assertEqual(session.default_memory_setting(info, total_gib=16), '8G')


if __name__ == '__main__':
    unittest.main()
