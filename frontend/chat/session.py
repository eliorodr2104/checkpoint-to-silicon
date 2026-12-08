#!/usr/bin/env python3
"""Line-oriented chat backend. SETTINGS and CONTEXT report the active session bounds."""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from threading import Thread

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from frontend.chat import qwen4
from frontend.chat.run import Engine, chat_assets, no_visible_answer, starts_in_reasoning
from frontend.chat.template import encode_tool_messages, template_files
from tools.model_spec import native_context


MODEL = '<|message_model|>'
TEXT = '<|content_text|>'
THINK = '<|content_thinking|>'
INVOKE = '<|content_invoke_tool_json|>'
END = '<|end_message|>'
STOP = '<|content_model_end_sampling|>'
TOOL_START, TOOL_END = '<tool_call>', '</tool_call>'
REQUIRED = (MODEL, TEXT, THINK, INVOKE, END, STOP, '<|message_user|>',
            '<|message_tool|>', '<|message_system|>', '<|content_xml|>')
INKLING_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
MAX_INPUT = 2 * 65536 + 32
MAX_TOKENS = 384
MAX_CALLS = 4
CONTEXT_INTERVAL = 16
GIB = 1 << 30
TOOL_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}')
MEMORY_VALUE = re.compile(r'\s*(\+?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)([kKmMgG](?:i?B)?)?')


class Wire:
    def __init__(self, source, output):
        self.source, self.output, self.closed = source, output, False

    def send(self, verb, payload=''):
        # Show terminal controls literally, including in an edit preview.
        clean = ''.join(c if c.isprintable() or c in '\n\t' else f'\\u{ord(c):04x}' for c in payload)
        print(f'{verb}\t{clean.encode("utf-8").hex()}', file=self.output, flush=True)

    def receive(self):
        while not self.closed:
            line = self.source.readline(MAX_INPUT + 1)
            if not line:
                self.closed = True
                return None
            if len(line) > MAX_INPUT or not line.endswith(b'\n'):
                self.send('ERROR', 'Invalid or oversized protocol line.')
                self.closed = True
                return None
            try:
                verb, raw = line[:-1].split(b'\t', 1)
                if not re.fullmatch(rb'[A-Z]+', verb) or not re.fullmatch(rb'(?:[0-9a-fA-F]{2})*', raw):
                    raise ValueError
                payload = bytes.fromhex(raw.decode('ascii')).decode('utf-8')
            except ValueError:
                self.send('ERROR', 'Expected a verb and a hex-encoded UTF-8 payload.')
                continue
            if verb == b'QUIT' and not payload:
                self.closed = True
                return None
            return verb, payload
        return None

    def approve(self, preview):
        nonce = secrets.token_hex(16)
        self.send('CONFIRM', f'{nonce}\n{preview}')
        while (request := self.receive()) is not None:
            verb, payload = request
            if verb in (b'YES', b'NO') and payload == nonce:
                return verb == b'YES'
            self.send('ERROR', 'Reply to the current write proposal with its confirmation ID.')
        return False


def control_tokens(tokenizer, vocab):
    """Keep only reserved IDs. Qwen delimiters may be registered as non-special added tokens."""
    pairs = ((qwen4.THINK, qwen4.DONE), (TOOL_START, TOOL_END))
    tagged = {mark for pair in pairs for mark in pair}
    added = {token.content: (i, token.special) for i, token in tokenizer.get_added_tokens_decoder().items()
             if 0 <= i < vocab and (token.special or token.content in tagged)}
    ordinary = {i for i, _ in added.values()}.intersection(tokenizer.get_vocab(with_added_tokens=False).values())
    reserved = {content: i for content, (i, _) in added.items() if i not in ordinary}
    controls = {content: i for content, i in reserved.items() if added[content][1]}
    for pair in pairs:
        if all(mark in reserved for mark in pair):
            controls.update((mark, reserved[mark]) for mark in pair)
    return controls


def distinct_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate field in tool call JSON.')
    return result


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Non-finite number in tool call JSON.')
    return number


def tool_frames(tokens, special, tokenizer):
    """Parse closed Inkling messages. The vendor allows an implicit model header at a message boundary."""
    if not tokens or tokens[-1] != special[STOP]:
        raise ValueError('The model did not finish its tool turn.')
    reserved = set(special.values())
    text_markers = {special[name] for name in (TEXT, '<|content_tool_error|>', '<|content_invoke_tool_text|>')
                    if name in special}
    kinds = {special[INVOKE], special[THINK], *text_markers}
    calls, text, thinking, frame = [], [], [], []

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    for token in tokens[:-1]:
        if token != special[END]:
            frame.append(token)
            continue
        if not frame:
            continue
        model_header = frame[0] == special[MODEL]
        start = 1 if model_header else 0
        mark = next((i for i in range(start, len(frame)) if frame[i] in kinds), None)
        if mark is None:
            if reserved.intersection(frame[start:]):
                raise ValueError('Unexpected control token in an Inkling tool turn.')
            text.append(decode(frame[start:]))
            frame = []
            continue
        kind, prefix, payload = frame[mark], frame[start:mark], frame[mark + 1:]
        if (not model_header and prefix) or reserved.intersection(prefix) or reserved.intersection(payload):
            raise ValueError('Malformed Inkling message framing.')
        body = decode(payload)
        if kind == special[INVOKE]:
            try:
                call = json.loads(body, object_pairs_hook=distinct_object, parse_float=finite_number, parse_constant=finite_number)
            except (json.JSONDecodeError, RecursionError) as error:
                raise ValueError('Invalid tool call JSON.') from error
            if (not isinstance(call, dict) or set(call) != {'name', 'args'} or not isinstance(call['name'], str)
                    or not TOOL_NAME.fullmatch(call['name']) or not isinstance(call['args'], dict)
                    or prefix and decode(prefix).strip() != call['name']):
                raise ValueError('Invalid Inkling tool name, arguments, or message header.')
            calls.append({'type': 'function', 'function': {'name': call['name'], 'arguments': call['args']}})
        elif kind == special[THINK]:
            thinking.append(body)
        else:
            text.append(body)
        frame = []
    if frame or not calls:
        raise ValueError('Incomplete tool call. A full Inkling message is required.')
    return ''.join(text), ''.join(thinking), calls


class ResponseStream:
    """Stream visible and deliberative tokens through their native channels."""

    def __init__(self, chat, wire, ids, budget):
        self.chat, self.wire, self.budget = chat, wire, budget
        self.used, self.received, self.stopped = len(ids), 0, False
        self.reported = None
        self.pending, self.chunks = [], {'TEXT': [], 'THINK': []}
        self.has_control = False
        self.state = 'start' if chat.framed else 'TEXT'
        self.before_tool = None
        start = chat.controls.get(THINK if chat.framed else qwen4.THINK) if chat.reasoning else None
        if chat.templated and start is not None and starts_in_reasoning(ids, {start}, chat.tokenizer):
            self.state = 'THINK'
            self.has_control = True
        elif chat.templated and chat.framed and starts_in_reasoning(ids, {chat.controls[TEXT]}, chat.tokenizer):
            self.state = 'TEXT'
            self.has_control = True
        self.context()

    def context(self):
        if self.reported != self.used:
            self.wire.send('CONTEXT', f'{self.used} {self.chat.context}')
            self.chat.used = self.used
            self.reported = self.used

    def write(self, kind, value):
        if value:
            self.chunks[kind].append(value)
            self.wire.send(kind, value)

    def inkling_channel(self, value, control):
        marks = self.chat.controls
        if value == marks[END]:
            return 'start'
        if self.state == 'start' and value == marks[MODEL]:
            return 'header'
        if self.state in ('start', 'header'):
            if value == marks[TEXT]:
                return 'TEXT'
            if value == marks[THINK]:
                return 'THINK'
        if control or self.state == 'start':
            return 'opaque'
        return self.state

    def text_channel(self, value, control):
        marks = self.chat.controls
        if self.state == 'tool':
            return self.before_tool if value == marks.get(TOOL_END) else 'tool'
        if value == marks.get(TOOL_START):
            self.before_tool = self.state
            return 'tool'
        if self.chat.reasoning:
            if value == marks[qwen4.THINK]:
                return 'THINK'
            if value == marks[qwen4.DONE]:
                return 'TEXT'
        return 'opaque' if control and self.state == 'THINK' else self.state

    def token(self, value):
        self.received += 1
        if self.received > self.budget or self.stopped or not 0 <= value < self.chat.spec.vocab:
            raise ValueError('The decoder returned invalid token IDs or exceeded its token budget.')
        if value in self.chat.spec.stop_ids:
            self.stopped = True
            return
        self.used += 1
        if self.used - self.reported >= CONTEXT_INTERVAL:
            self.context()
        control = value in self.chat.control_ids
        self.has_control |= control
        channel = self.inkling_channel(value, control) if self.chat.framed else self.text_channel(value, control)
        if channel == 'THINK' and self.state not in ('THINK', 'tool'):
            self.wire.send('THINK')
        if channel != self.state or control:
            self.pending.clear()
        self.state = channel
        if not control and channel in self.chunks:
            self.pending.append(value)
            text = self.chat.tokenizer.decode(self.pending, skip_special_tokens=True)
            if not text.endswith('\ufffd'):
                self.write(channel, text)
                self.pending.clear()

    def text(self, reply):
        if self.chat.framed and not self.has_control:
            # Some compatible bundles return a bare answer without an Inkling header.
            ids = [t for t in reply.tokens if t not in self.chat.spec.stop_ids]
            self.write('TEXT', self.chat.tokenizer.decode(ids, skip_special_tokens=True))
        return ''.join(self.chunks['TEXT'])


class TurnStats:
    """Aggregate native times and token counts across all calls in one user turn."""

    def __init__(self):
        self.prefill, self.decode = [], []

    def record(self, reply):
        metrics = reply.metrics
        prompt, reused = metrics.get('prompt_tokens'), metrics.get('reused_tokens')
        fresh = (prompt - reused if type(prompt) is int and type(reused) is int
                 and 0 <= reused <= prompt <= sys.maxsize else None)
        # TOKEN includes a generated stop. decode_steps can count fewer forwards with drafts.
        generated = max(0, len(reply.tokens) - 1)
        self.prefill.append((fresh, metrics.get('prefill_ms')))
        self.decode.append((generated, metrics.get('decode_ms')))

    def text(self):
        parts = []
        for label, samples in (('Prefill', self.prefill), ('Decode', self.decode)):
            if not samples or any(n is None or type(ms) not in (int, float) or not 0 <= ms <= sys.maxsize
                                  for n, ms in samples):
                continue
            n = sum(tokens for tokens, _ in samples)
            elapsed = math.fsum(ms for _, ms in samples)
            summary = f'{label} {n} tok'
            if n and elapsed > 0:
                rate = n * 1000 / elapsed
                if math.isfinite(rate):
                    summary += f' · {rate:.1f} tok/s'
            parts.append(summary)
        return '   '.join(parts)


def memory_bytes(value):
    match = MEMORY_VALUE.fullmatch(value)
    if not match:
        raise ValueError('MODEL_MEMORY must be a number in KiB, MiB or GiB. Bare numbers are GiB.')
    amount, suffix = match.groups()
    unit = {'K': 1 << 10, 'M': 1 << 20, 'G': GIB}[suffix[0].upper() if suffix else 'G']
    raw = float(amount) * unit
    if not 1 <= raw < 1 << 64:
        raise ValueError('MODEL_MEMORY is outside the native size range.')
    return int(raw)


def physical_memory_gib():
    try:
        pages, size = os.sysconf('SC_PHYS_PAGES'), os.sysconf('SC_PAGE_SIZE')
        return pages * size // GIB if pages > 0 and size > 0 else 0
    except (OSError, ValueError):
        return 0


class SessionEngine(Engine):
    """Keep the native failure diagnostic available to the chat protocol."""

    def __init__(self, binary, *, env):
        super().__init__(binary, [], env=env)
        self.errors = deque(maxlen=4)
        self.reader = None

    def request(self, ids, max_tokens):
        if self.server is None or self.server.poll() is not None:
            self.close(timeout=3)
            self.errors = captured = deque(maxlen=4)
            self.server = subprocess.Popen([self.binary, 'serve'], text=True, errors='replace', bufsize=1,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           **self.environment)
            diagnostics = self.server.stderr

            def drain():
                with diagnostics:
                    while chunk := diagnostics.read(1024):
                        captured.append(chunk)

            self.reader = Thread(target=drain, daemon=True)
            self.reader.start()
        header = f'{len(ids)} ' + ' '.join(map(str, ids)) + '\n'
        self.server.stdin.write(f'generate {max_tokens}\n' + header)
        self.server.stdin.flush()
        return self.server.stdout, None

    def stream(self, *args, **kwargs):
        try:
            return super().stream(*args, **kwargs)
        except (BrokenPipeError, SystemExit) as error:
            self.close(timeout=3)
            lines = ''.join(self.errors).strip().splitlines()
            raise ValueError(lines[-1] if lines else str(error)) from error

    def close(self, timeout=None):
        server = self.server
        try:
            super().close(timeout=timeout)
        finally:
            if server is not None:
                server.stdout.close()
            if self.reader is not None:
                self.reader.join(timeout=timeout)
                self.reader = None


class Chat:
    def __init__(self, engine, tokenizer, encode, spec, context, *, controls, templated=False, workspace=None,
                 tools=(), effort=None, effort_options=(), render_effort=None, weights_bytes=0):
        self.engine, self.tokenizer, self.encode = engine, tokenizer, encode
        self.spec, self.context, self.templated = spec, context, templated
        self.context_max, self.used = context, 0
        self.ram = memory_bytes(engine.environment.get('env', {}).get('MODEL_MEMORY', '3G'))
        self.ram_max = physical_memory_gib()
        self.weights_bytes = weights_bytes
        self.effort, self.effort_options, self.render_effort = effort, effort_options, render_effort
        self.workspace, self.tools, self.controls = workspace, set(tools), controls
        self.control_ids = set(controls.values())
        self.framed = (all(mark in controls for mark in (MODEL, TEXT, THINK, END, STOP))
                       and controls[STOP] in spec.stop_ids and controls[END] not in spec.stop_ids)
        self.reasoning = self.framed or qwen4.THINK in controls and qwen4.DONE in controls
        self.messages = []

    def settings(self, wire):
        modes = ','.join(self.effort_options) or '-'
        wire.send('SETTINGS', f'effort {self.effort or "-"} {modes}\nram {self.ram} {self.ram_max}\n'
                              f'context {self.context} {self.context_max}')

    def set(self, request):
        match = re.fullmatch(r'(effort|ram|context) ([a-z0-9]+)', request)
        if not match:
            raise ValueError('Expected effort NAME, ram GIB or context TOKENS.')
        name, value = match.groups()
        if name == 'effort':
            if not self.effort_options:
                raise ValueError('This model has no configurable reasoning effort.')
            if value not in self.effort_options:
                raise ValueError(f'Choose a supported effort: {", ".join(self.effort_options)}.')
            if value != self.effort:
                encode, tools = self.render_effort(value)
                if set(tools) != self.tools:
                    raise ValueError('This effort would change the available project tools.')
                used = self.history_slots(encode, self.context)
                self.encode, self.effort, self.used = encode, value, used
            return
        if not re.fullmatch(r'[0-9]{1,10}', value):
            raise ValueError(f'{name} requires a whole number.')
        amount = int(value)
        if name == 'context':
            if not 2 <= amount <= self.context_max:
                raise ValueError(f'Context must be between 2 and {self.context_max} tokens.')
            if amount != self.context:
                self.used = self.history_slots(self.encode, amount)
                self.context = amount
            return
        if not 1 <= amount <= self.ram_max:
            if not self.ram_max:
                raise ValueError('The host RAM limit could not be determined.')
            raise ValueError(f'RAM must be between 1 and {self.ram_max} GiB.')
        if amount * GIB < self.weights_bytes:
            raise ValueError(f'The embedded weights alone need {self.weights_bytes} bytes.')
        if amount * GIB != self.ram:
            environment = dict(self.engine.environment.get('env', os.environ), MODEL_MEMORY=f'{amount}G')
            self.engine.close(timeout=3)
            self.engine.environment['env'] = environment
            self.ram = amount * GIB

    def history_slots(self, encode, limit):
        # Render the actual history for admission on an effort or context change. Keep the saved messages intact.
        used = len(encode(self.messages)) if self.messages else 0
        if used >= limit:
            raise ValueError(f'The existing conversation uses {used} tokens and needs space for a reply.')
        return used

    def generate(self, messages, wire):
        ids = self.encode(messages)
        budget = min(MAX_TOKENS, self.context - len(ids))
        output = ResponseStream(self, wire, ids, budget)
        if not ids or budget < 1 or min(ids) < 0 or max(ids) >= self.spec.vocab:
            raise ValueError('The prompt needs a matching vocabulary and free context.')
        if output.state == 'THINK':
            wire.send('THINK')
        try:
            reply = self.engine.stream(ids, budget, self.tokenizer, None, stop_ids=self.spec.stop_ids,
                                       show_reasoning=False, reasoning_markers=(set(), set()),
                                       on_token=output.token)
            if not isinstance(reply.metrics, dict):
                raise ValueError('The decoder returned invalid metrics.')
        except (OSError, OverflowError, ValueError, SystemExit) as error:
            self.engine.close(timeout=3)
            raise ValueError(str(error)) from error
        finally:
            output.context()
        return reply, budget, output

    def send(self, prompt, wire, stats):
        if not prompt.strip():
            raise ValueError('Enter a nonempty prompt.')
        messages = [*self.messages, {'role': 'user', 'content': prompt}]
        remaining = MAX_CALLS
        while True:
            reply, budget, output = self.generate(messages, wire)
            stats.record(reply)
            if self.controls.get(INVOKE) in reply.tokens:
                if not self.tools:
                    raise ValueError('This session has no compatible workspace tools.')
                text, thought, calls = tool_frames(reply.tokens, self.controls, self.tokenizer)
                if len(calls) > remaining:
                    raise ValueError(f'The request reached the limit of {MAX_CALLS} tool calls.')
                if any(c['function']['name'] not in self.tools for c in calls):
                    raise ValueError('The model requested an unadvertised workspace tool.')
                streamed = ''.join(output.chunks['TEXT'])
                if text.startswith(streamed):
                    output.write('TEXT', text[len(streamed):])
                else:
                    text = streamed
                messages.append({'role': 'assistant', 'content': text, 'reasoning_content': thought, 'tool_calls': calls})
                remaining -= len(calls)
                for call in calls:
                    fn = call['function']
                    name = fn['name']
                    wire.send('TOOL', f'Workspace tool {name}')
                    output = self.workspace.execute(name, fn['arguments'], wire.approve)
                    if wire.closed:
                        return
                    if not isinstance(output, str):
                        raise ValueError('The workspace tool returned an invalid result.')
                    messages.append({'role': 'tool', 'name': name, 'content': output})
                # An approved tool may already have changed the workspace even if the answer later runs out of tokens.
                self.messages = messages.copy()
                continue
            answer = output.text(reply)
            if not answer.strip():
                reply.thinking = output.state == 'THINK'
                raise ValueError(no_visible_answer(reply, budget, self.spec.stop_ids))
            thinking = ''.join(output.chunks['THINK'])
            self.messages = [*messages, {'role': 'assistant', 'content': answer, 'reasoning_content': thinking}]
            return


def tool_renderer(path, source, tools, effort):
    """Require the actual vendor framing for declarations, invocations and named results."""
    functions = [schema.get('function', schema) for schema in tools]
    names = {fn['name'] for fn in functions}
    if not names or any(not TOOL_NAME.fullmatch(name) for name in names):
        return None, ()
    name = min(names)
    call = {'type': 'function', 'function': {'name': name, 'arguments': {}}}
    probe = [{'role': 'user', 'content': 'c2si-user'},
             {'role': 'assistant', 'content': '', 'tool_calls': [call]},
             {'role': 'tool', 'name': name, 'content': 'c2si-result'}]
    render = template_files(path, source, effort, tools=tools)
    text = render(probe)
    invocation = json.dumps({'name': name, 'args': {}}, separators=(',', ':'))
    frames = ('<|message_system|>tool_declare<|content_xml|>',
              f'{MODEL}{name}{INVOKE}{invocation}{END}{STOP}',
              f'<|message_tool|>{name}{TEXT}c2si-result{END}')
    return (render, names) if all(frame in text for frame in frames) else (None, ())


def open_chat(binary, folder, workspace):
    from tokenizers import Tokenizer

    files, _, profile, spec = chat_assets(folder, binary)
    env = dict(os.environ)
    env.setdefault('MODEL_MEMORY', '3G')
    process = subprocess.run([binary, 'info'], capture_output=True, text=True, check=True, timeout=15, env=env)
    info = json.loads(process.stdout)
    if not isinstance(info, dict):
        raise ValueError('Native info must contain a JSON object.')
    context = native_context(spec, info)
    if context is None:
        raise ValueError('Cannot determine the native context length.')
    try:
        tokenizer = Tokenizer.from_file(str(files['tokenizer.json']))
    except Exception as error:
        raise ValueError(f'Cannot load the source tokenizer ({error}).') from error
    controls = control_tokens(tokenizer, spec.vocab)
    effort = env.get('C2SI_CHAT_EFFORT')
    target, effort_options = None, ()
    if profile:
        qwen4.reasoning_markers(tokenizer)  # Validate the codec's declared protocol.
        if any(mark not in controls for mark in (qwen4.START, qwen4.END, qwen4.THINK, qwen4.DONE)):
            raise ValueError('Qwen4 chat controls exceed the native vocabulary.')
        if effort is not None and effort not in qwen4.EFFORTS:
            raise ValueError(f'Qwen4 reasoning effort must be one of {", ".join(qwen4.EFFORTS)}.')
        templated = True
        effort_options = qwen4.EFFORTS
        effort = effort or 'high'

        def render_effort(mode):
            def encode(messages):
                return qwen4.encode(files['tokenizer.json'], qwen4.render(messages, mode))
            return encode, ()
    else:
        config, source = files['tokenizer_config.json'], files['chat_template.jinja']
        templated = config.is_file() or source.is_file()
        template_errors = ()
        if templated:
            from jinja2 import TemplateError
            template_errors = (TemplateError,)
        inkling = (all(mark in controls for mark in REQUIRED)
                   and len({controls[mark] for mark in REQUIRED}) == len(REQUIRED)
                   and controls[STOP] in spec.stop_ids and controls[END] not in spec.stop_ids
                   and all(k in info for k in ('vocab_size', 'context_limit'))
                   and hasattr(tokenizer, 'encode_special_tokens'))
        if effort is not None:
            if not (inkling and templated):
                raise ValueError('This chat bundle does not declare a supported reasoning effort.')
            if effort not in INKLING_EFFORTS:
                raise ValueError(f'Inkling reasoning effort must be one of {", ".join(INKLING_EFFORTS)}.')
        if inkling and templated:
            from frontend.chat.workspace_tools import WorkspaceTools
            target = WorkspaceTools(workspace)
            effort_options = INKLING_EFFORTS
            effort = effort or 'none'

        def render_effort(mode):
            render, tool_names = None, ()
            if target:
                try:
                    render, tool_names = tool_renderer(config, source, target.schemas, mode)
                except (ValueError, *template_errors):
                    pass  # The same bundle can still have a text-only template.
            if render is None and templated:
                try:
                    render = template_files(config, source, mode)
                except template_errors as error:
                    raise ValueError(str(error)) from error
            if render is None:
                render = lambda messages: '\n'.join(m['content'] for m in messages)

            def encode(messages):
                literal = any(mark in (m.get(field) or '') for m in messages
                              for field in ('content', 'reasoning_content') for mark in controls)
                try:
                    if inkling or literal:
                        if not hasattr(tokenizer, 'encode_special_tokens'):
                            raise ValueError('This tokenizer cannot safely render a literal control marker in chat.')
                        return encode_tool_messages(render, messages, tokenizer, set(controls.values()))
                    return tokenizer.encode(render(messages), add_special_tokens=False).ids
                except template_errors as error:
                    raise ValueError(str(error)) from error
            return encode, tool_names

    encode, tool_names = render_effort(effort)
    weights = info.get('weights_bytes', 0)
    return Chat(SessionEngine(binary, env=env), tokenizer, encode, spec, context, controls=controls,
                templated=templated, workspace=target, tools=tool_names, effort=effort, effort_options=effort_options,
                render_effort=render_effort, weights_bytes=weights if type(weights) is int and weights > 0 else 0)


def run(wire, chat):
    while (request := wire.receive()) is not None:
        verb, prompt = request
        if verb == b'SET':
            try:
                chat.set(prompt)
            except (OSError, ValueError) as error:
                wire.send('ERROR', str(error))
                chat.settings(wire)
            else:
                chat.settings(wire)
                wire.send('CONTEXT', f'{chat.used} {chat.context}')
            wire.send('DONE')
            continue
        if verb != b'SEND':
            wire.send('ERROR', 'No write proposal is waiting for this command.')
            continue
        stats = TurnStats()
        try:
            chat.send(prompt, wire, stats)
        except (OSError, ValueError) as error:
            wire.send('ERROR', str(error))
        finally:
            if summary := stats.text():
                wire.send('STATS', summary)
            wire.send('DONE')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args(argv)
    wire = Wire(sys.stdin.buffer, sys.stdout)
    chat = None
    try:
        chat = open_chat(args.binary.resolve(), args.model, args.workspace)
        label = args.binary.parent.resolve().name if args.binary.name in ('bin', 'model') else args.binary.name
        mode = 'project tools' if chat.tools else 'text only'
        wire.send('READY', f'{label} · {mode}')
        chat.settings(wire)
        wire.send('CONTEXT', f'0 {chat.context}')
        run(wire, chat)
        return 0
    except BrokenPipeError:
        return 0
    except (ImportError, OSError, subprocess.SubprocessError, ValueError) as error:
        wire.send('ERROR', str(error))
        return 1
    finally:
        if chat:
            chat.engine.close(timeout=3)


if __name__ == '__main__':
    raise SystemExit(main())
