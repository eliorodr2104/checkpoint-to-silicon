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
import shlex
import subprocess
import sys
import time
from queue import SimpleQueue
from threading import Event, Thread
from unicodedata import category

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from frontend.chat import qwen4
from frontend.chat.experiments import DecoderSettings, GIB, MEMORY_VALUE, memory_bytes, model_bytes
from frontend.chat.run import Engine, chat_assets, starts_in_reasoning
from frontend.chat.template import encode_tool_messages, template_files
from tools.model_spec import native_context


MODEL = '<|message_model|>'
TEXT = '<|content_text|>'
THINK = '<|content_thinking|>'
INVOKE = '<|content_invoke_tool_json|>'
END = '<|end_message|>'
STOP = '<|content_model_end_sampling|>'
TOOL_START, TOOL_END = qwen4.TOOL_OPEN, qwen4.TOOL_CLOSE
REQUIRED = (MODEL, TEXT, THINK, INVOKE, END, STOP, '<|message_user|>',
            '<|message_tool|>', '<|message_system|>', '<|content_xml|>')
INKLING_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
MAX_INPUT = 2 * 65536 + 32
DEFAULT_OUTPUT_TOKENS = 4096
CONTINUATION_SECONDS = 120
CONTEXT_INTERVAL = 16
SPEED_SECONDS = .25  # between two STATUS frames of a reply that streams
ZERO_WIDTH = '\u00ad\u200b\u200c\u200d\u2060\ufeff'
TOOL_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}')
CONTEXT_FILES = ('AGENTS.md', 'CLAUDE.md')
MAX_CONTEXT_BYTES = 4096  # of project instructions: an eighth of an 8K-token window, and of a smaller one
SYSTEM_PROMPT = (
    'You are a coding assistant working in the user\'s project folder. Your tools: ls lists a folder, read reads a '
    'file, edit replaces one exact piece of a file, write creates or replaces a whole file. Read a file before you '
    'edit it. The user approves every edit and write. Answer briefly in Markdown. To color a short phrase, write '
    '{success}text{/}, {warning}text{/} or {danger}text{/}.')
COMPACT_PROMPT = (
    'Summarize the conversation above so it can continue from the summary alone. Use these sections: '
    '## Goal, ## Constraints & Preferences, ## Progress (Done, In Progress, Blocked), ## Key Decisions, '
    '## Next Steps, ## Critical Context. Keep file paths, names and numbers exact. Be brief.')
MAX_COMPACT_TOOL_CHARS = 2000


class Wire:
    def __init__(self, source, output):
        self.source, self.output, self.closed = source, output, False
        self.stop, self.frames, self.on_stop = Event(), None, None

    def send(self, verb, payload=''):
        # Show terminal controls literally, including in an edit preview. No-break and wide spaces are text. Joiners and
        # other marks without a width are left out: the interface draws cells.
        clean = ''.join(c if c.isprintable() or c in '\n\t' or category(c) == 'Zs' else
                        '' if c in ZERO_WIDTH else f'\\u{ord(c):04x}' for c in payload)
        print(f'{verb}\t{clean.encode("utf-8").hex()}', file=self.output, flush=True)

    def watch(self, on_stop):
        """Read frames on a thread, so a STOP is seen while a reply is being generated. A STOP sets `stop`, calls
        on_stop() and is also queued, so a wait for an approval ends with a decline. QUIT calls on_stop() too."""
        self.frames, self.on_stop = SimpleQueue(), on_stop

        def pump():
            try:
                while (request := self.read()) is not None:
                    if request[0] == b'STOP':
                        self.stop.set()
                        on_stop()
                    self.frames.put(request)
            finally:
                self.stop.set()
                on_stop()
                self.frames.put(None)

        Thread(target=pump, daemon=True).start()

    def receive(self):
        if self.frames is None:
            return self.read()
        request = self.frames.get()
        if request is None:
            self.frames.put(None)
        return request

    def read(self):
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
            if verb in (b'SEND', b'COMPACT'):
                self.stop.clear()  # as it is read, not as the turn starts: a STOP right behind it counts
            return verb, payload
        return None

    def approve(self, preview):
        if self.stop.is_set():
            return False  # the turn is ending: its other calls are declined without a question
        nonce = secrets.token_hex(16)
        self.send('CONFIRM', f'{nonce}\n{preview}')
        while (request := self.receive()) is not None:
            verb, payload = request
            if verb == b'STOP':
                return False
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

    def __init__(self, chat, wire, ids, budget, resumed=None):
        self.chat, self.wire, self.ids, self.budget = chat, wire, ids, budget
        self.used, self.received, self.stopped = len(ids), 0, False
        self.first = self.told = None  # when the first token came, and the last STATUS went
        self.reported = None
        self.pending, self.chunks = [], {'TEXT': [], 'THINK': []}
        self.has_control = False
        self.state = 'start' if chat.framed else 'TEXT'
        self.before_tool = None
        self.qwen_turn = qwen4.ToolTurn(chat.controls, chat.tokenizer, chat.qwen_tools) if chat.qwen_tools else None
        start = chat.controls.get(THINK if chat.framed else qwen4.THINK) if chat.reasoning else None
        if resumed is not None:
            self.state, self.before_tool = resumed.state, resumed.before_tool
            self.has_control, self.pending = resumed.has_control, resumed.pending.copy()
            self.qwen_turn = resumed.qwen_turn
        elif chat.templated and start is not None and starts_in_reasoning(ids, {start}, chat.tokenizer):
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
        now = time.perf_counter()
        if not self.received:
            self.first = self.told = now
            if self.state == 'THINK':  # the prompt ends where the reasoning starts
                self.wire.send('THINK')
        elif now - self.told >= SPEED_SECONDS:
            self.told = now
            self.wire.send('STATUS', f'decode_tps {self.received / (now - self.first):.1f}')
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
        if self.qwen_turn is not None:
            channel = self.qwen_turn.step(self.state, value, control)
        else:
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


class TurnStopped(ValueError):
    """The user stopped the turn (STOP frame)."""


class ReplyInterrupted(ValueError):
    def __init__(self, message, output):
        super().__init__(message)
        self.output = output


class ReplyStopped(ReplyInterrupted, TurnStopped):
    """STOP arrived while tokens were streaming. The partial reply is kept like any interrupted one."""


def amount(metrics, *path):
    """A number from the decoder's metrics, 0 when it is not there."""
    for key in path:
        metrics = metrics.get(key) if isinstance(metrics, dict) else None
    return metrics if type(metrics) in (int, float) and 0 <= metrics <= sys.maxsize else 0


class TurnStats:
    """Aggregate native times and token counts across all calls in one user turn."""

    def __init__(self):
        self.start, self.first = time.perf_counter(), None
        self.prefill, self.decode, self.counts, self.calls = [], [], [], []

    def record(self, reply, first=None):
        metrics = reply.metrics
        self.calls.append(metrics)
        self.first = first if self.first is None else self.first
        prompt, reused = metrics.get('prompt_tokens'), metrics.get('reused_tokens')
        fresh = (prompt - reused if type(prompt) is int and type(reused) is int
                 and 0 <= reused <= prompt <= sys.maxsize else None)
        self.counts.append((prompt, reused) if fresh is not None else None)
        # TOKEN includes a generated stop. decode_steps can count fewer forwards with drafts.
        generated = max(0, len(reply.tokens) - 1)
        self.prefill.append((fresh, metrics.get('prefill_ms')))
        self.decode.append((generated, metrics.get('decode_ms')))

    def tokens(self):
        """The prompt tokens of the turn and how many of them came from a cache, zeros unless every call says both."""
        return map(sum, zip(*self.counts)) if self.counts and None not in self.counts else (0, 0)

    def speeds(self):
        """(phase, tokens, tokens per second or None) of the phases that every call timed."""
        for phase, samples in (('Prefill', self.prefill), ('Decode', self.decode)):
            if not samples or any(n is None or type(ms) not in (int, float) or not 0 <= ms <= sys.maxsize
                                  for n, ms in samples):
                continue
            n, elapsed = sum(tokens for tokens, _ in samples), math.fsum(ms for _, ms in samples)
            rate = n * 1000 / elapsed if n and elapsed > 0 else math.inf
            yield phase, n, rate if math.isfinite(rate) else None

    def text(self):
        parts = [f'{phase} {n} tok' + (f' · {rate:.1f} tok/s' if rate else '') for phase, n, rate in self.speeds()]
        _, reused = self.tokens()
        if parts and reused:
            parts.append(f'Reused {reused} tok')
        if parts and self.first is not None:
            parts.append(f'First token {self.first - self.start:.1f} s')
        return '   '.join(parts)

    def status(self):
        """STATUS lines: the speed and what explains it (reuse, expert cache, SSD, KV cache). Only what was reported."""
        if not self.calls:
            return ''
        last, phases = self.calls[-1], ('prefill_experts', 'decode_experts')
        prompt, reused = self.tokens()
        lines = [f'{phase.lower()}_tps {rate:.1f}' for phase, _, rate in self.speeds() if rate]
        if prompt:
            lines += [f'prompt_tokens {prompt}', f'reused_tokens {reused}']
        if self.first is not None:
            lines.append(f'ttft_ms {(self.first - self.start) * 1000:.0f}')
        memory, reads = (sum(amount(call, phase, key) for call in self.calls for phase in phases for key in keys)
                         for keys in (('hits', 'slot_hits'), ('misses',)))
        if memory + reads:
            lines.append(f'cache_hit_pct {100 * memory / (memory + reads):.1f}')
            lines.append(f'ssd_wait_ms {sum(amount(call, phase, "wait_ms") for call in self.calls for phase in phases):.0f}')
        if kv := amount(last, 'kv_capacity_bytes'):
            # With disk5 the rest of the cache is on the SSD, once there is a file.
            hot = amount(last, 'kv_spill', 'resident_bytes') or kv
            on_disk = isinstance(last.get('kv_spill'), dict) and last['kv_spill'].get('file_open') is True
            lines += [f'kv_hot_bytes {hot}', f'kv_cold_bytes {max(0, kv - hot) if on_disk else 0}']
        if any(amount(call, 'sme_expert_batches') for call in self.calls):
            lines.append('sme on')
        return '\n'.join(lines)


def memory_in_use():
    """Bytes the system, the apps and the compressor hold, "Memory Used" in Activity Monitor. None when unknown."""
    try:
        text = subprocess.run(['/usr/bin/vm_stat'], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = re.search(r'page size of (\d+) bytes', text)
    pages = re.findall(r'^(?:Pages wired down|Anonymous pages|Pages occupied by compressor): +(\d+)\.$', text, re.MULTILINE)
    return int(page[1]) * sum(map(int, pages)) if page and len(pages) == 3 else None


def physical_memory_gib():
    try:
        pages, size = os.sysconf('SC_PHYS_PAGES'), os.sysconf('SC_PAGE_SIZE')
        return pages * size // GIB if pages > 0 and size > 0 else 0
    except (OSError, ValueError):
        return 0


def default_memory_setting(info=None, total_gib=None):
    """Derive a default MODEL_MEMORY cap from host RAM and the model's weights and experts."""
    if total_gib is None:
        total_gib = physical_memory_gib()
    weights, experts = model_bytes(info if isinstance(info, dict) else {})
    # Leave roughly half of physical RAM as OS headroom (3G fallback if unknown),
    # while always covering embedded weights plus 1 GiB for workspace and KV.
    base = min(total_gib, max(3, total_gib // 2)) if total_gib > 0 else 3
    minimum = (weights + 2 * GIB - 1) // GIB if weights > 0 else 0
    gib = max(base, minimum)
    if experts and total_gib > 0:
        # Each expert that stays in RAM is one less to read from the SSD for every token. Leave 7 GiB (half of a small
        # Mac), or what is in use now and 1 GiB for files when that is more: under memory pressure the decoder gives up
        # half of its experts, then nearly all. Stop where all experts, workspace and KV fit. When usage cannot be
        # read, stay at the conservative base budget instead of guessing 0 bytes in use.
        used = memory_in_use()
        if used is not None:
            spare = max(min(7, total_gib // 2), math.ceil(used / GIB + 1))
            gib = max(gib, min(total_gib - spare, (weights + experts + 4 * GIB - 1) // GIB))
    if total_gib > 0:
        gib = min(total_gib, gib)
    return f'{gib}G'


class SessionEngine(Engine):
    """Keep the native failure diagnostic available to the chat protocol."""

    def __init__(self, binary, *, env):
        super().__init__(binary, [], env=env)
        self.errors = deque(maxlen=4)
        self.reader = None
        self.streaming = False
        self.stop = Event()  # the wire's: set while the turn has to end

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
        if self.stop.is_set():
            self.abort()  # the STOP came while there was no process to end
        return self.server.stdout, None

    def stream(self, *args, **kwargs):
        self.streaming = True
        try:
            return super().stream(*args, **kwargs)
        except (BrokenPipeError, SystemExit) as error:
            self.close(timeout=3)
            lines = ''.join(self.errors).strip().splitlines()
            raise ValueError(lines[-1] if lines else str(error)) from error
        finally:
            self.streaming = False

    def abort(self):
        """Ends the running generation, from the wire thread. The native decoder cannot cancel one, so it is killed
        like in a crash: stream() then fails, the next request starts it again and the prompt is prefilled anew. Waits
        for its end, so no request that is read after the STOP can go to a dying process."""
        server = self.server
        if self.streaming and server is not None and server.poll() is None:
            server.kill()
            server.wait()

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
                 tools=(), effort=None, effort_options=(), render_effort=None, weights_bytes=0, qwen_tools=None,
                 decoder=None):
        self.engine, self.tokenizer, self.encode = engine, tokenizer, encode
        self.spec, self.context, self.templated = spec, context, templated
        self.context_max = context
        self.output_limit = min(DEFAULT_OUTPUT_TOKENS, context)
        env = engine.environment.get('env', {})
        self.ram = memory_bytes(env.get('MODEL_MEMORY') or env.get('QWEN_MEMORY') or default_memory_setting())
        self.ram_max = physical_memory_gib()
        self.weights_bytes = weights_bytes
        self.effort, self.effort_options, self.render_effort = effort, effort_options, render_effort
        self.workspace, self.tools, self.controls = workspace, set(tools), controls
        self.qwen_tools = qwen_tools
        self.control_ids = set(controls.values())
        self.framed = (all(mark in controls for mark in (MODEL, TEXT, THINK, END, STOP))
                       and controls[STOP] in spec.stop_ids and controls[END] not in spec.stop_ids)
        self.reasoning = self.framed or qwen4.THINK in controls and qwen4.DONE in controls
        self.decoder = decoder
        self.begin()

    def begin(self, messages=()):
        """Starts a conversation from these messages. The settings and the loaded model stay."""
        self.messages, self.partial_turn, self.used = list(messages), None, 0
        self.history_start, self.omit_reasoning = 0, False

    def settings(self, wire):
        modes = ','.join(self.effort_options) or '-'
        extra = ''.join(f'\n{key} {current} {",".join(options) or "-"}'
                        for key, (current, options) in self.decoder.modes.items()) if self.decoder else ''
        wire.send('SETTINGS', f'effort {self.effort or "-"} {modes}\nram {self.ram} {self.ram_max}\n'
                              f'context {self.context} {self.context_max}\noutput {self.output_limit}{extra}')

    def _encode_for(self, effort, context):
        if getattr(self.render_effort, 'accepts_context', False):
            return self.render_effort(effort, context)
        return self.render_effort(effort)

    def set(self, request):
        match = re.fullmatch(r'(effort|ram|context|output|qsa|kv|borrow|scheduler|ple|draft) ([a-z0-9]+)', request)
        if not match:
            raise ValueError('Expected a setting and value. See /settings or /experiments for supported values.')
        name, value = match.groups()
        if name in ('qsa', 'kv', 'borrow', 'scheduler', 'ple', 'draft'):
            if self.decoder is None:
                raise ValueError(f'This decoder cannot select {name} {value}.')
            modes = self.decoder.select(name, value)
            if modes is self.decoder.modes:
                return
            self.decoder.check_context(self.context, modes)
            env = self.decoder.environment(modes)
            self.engine.close(timeout=3)
            self.engine.environment['env'] = env
            self.decoder.modes = modes
            return
        if name == 'effort':
            if not self.effort_options:
                raise ValueError('This model has no configurable reasoning effort.')
            if value not in self.effort_options:
                raise ValueError(f'Choose a supported effort: {", ".join(self.effort_options)}.')
            if value != self.effort:
                encode, tools = self._encode_for(value, self.context)
                if set(tools) != self.tools:
                    raise ValueError('This effort would change the available file tools.')
                used = self.history_slots(encode, self.context)
                self.encode, self.effort, self.used = encode, value, used
            return
        if not re.fullmatch(r'[0-9]{1,10}', value):
            raise ValueError(f'{name} requires a whole number.')
        amount = int(value)
        if name == 'output':
            if not 1 <= amount <= self.context_max:
                raise ValueError(f'Output limit must be between 1 and {self.context_max} tokens.')
            self.output_limit = amount
            return
        if name == 'context':
            if not 2 <= amount <= self.context_max:
                raise ValueError(f'Context must be between 2 and {self.context_max} tokens.')
            if amount != self.context:
                if self.decoder:
                    self.decoder.check_context(amount)
                encode = self._encode_for(self.effort, amount)[0] if self.render_effort else self.encode
                self.used = self.history_slots(encode, amount)
                self.encode, self.context = encode, amount
            return
        if not 1 <= amount <= self.ram_max:
            if not self.ram_max:
                raise ValueError('The host RAM limit could not be determined.')
            raise ValueError(f'RAM must be between 1 and {self.ram_max} GiB.')
        if amount * GIB < self.weights_bytes:
            raise ValueError(f'The embedded weights alone need {self.weights_bytes} bytes.')
        if amount * GIB != self.ram:
            environment = (self.decoder.environment(memory=f'{amount}G') if self.decoder else
                           dict(self.engine.environment.get('env', os.environ), MODEL_MEMORY=f'{amount}G'))
            self.engine.close(timeout=3)
            self.engine.environment['env'] = environment
            if self.decoder:
                self.decoder.base_env['MODEL_MEMORY'] = f'{amount}G'
            self.ram = amount * GIB

    def prompt_view(self, messages, start, turn_start, omit_reasoning):
        history = messages[start:turn_start]
        if omit_reasoning:
            history = [{k: v for k, v in msg.items() if k != 'reasoning_content'}
                       if msg.get('reasoning_content') else msg for msg in history]
        return history + messages[turn_start:]

    def history_slots(self, encode, limit):
        # Re-evaluate the retained view on a settings change without rewriting the transcript.
        view = self.prompt_view(self.messages, self.history_start, len(self.messages), self.omit_reasoning)
        used = len(encode(view)) if view else 0
        if used >= limit:
            raise ValueError(f'The existing conversation uses {used} tokens and needs space for a reply.')
        return used

    def fit_prompt(self, messages, turn_start):
        start, omit_reasoning = self.history_start, self.omit_reasoning

        def encode(at):
            return self.encode(self.prompt_view(messages, at, turn_start, omit_reasoning))

        # Reserve at most a quarter of the window, and never more than the chosen output cap.
        target = self.context - min(self.output_limit, max(1, self.context // 4))
        ids = encode(start)
        if len(ids) <= target or start == turn_start:
            return ids, start, omit_reasoning, 0
        if self.templated and self.reasoning and not omit_reasoning and any(
                m.get('reasoning_content') for m in messages[start:turn_start]):
            omit_reasoning = True
            ids = encode(start)
        if len(ids) <= target:
            return ids, start, omit_reasoning, 0

        current = encode(turn_start)
        if len(current) >= self.context:
            # Leave history as it was if even the active turn by itself does not fit.
            if len(ids) < self.context:
                return ids, start, omit_reasoning, 0
            return current, self.history_start, self.omit_reasoning, 0
        # A long current turn may leave less than the usual reserve. Keep the best actual fit.
        target = max(target, len(current))
        if len(ids) <= target:
            return ids, start, omit_reasoning, 0

        # Test whole oldest-turn cut points via binary search instead of re-encoding each suffix.
        cuts = [i for i in range(start, turn_start) if messages[i]['role'] == 'user'] + [turn_start]
        low, high = 1, len(cuts) - 1
        ids = current
        while low < high:
            middle = (low + high) // 2
            candidate = encode(cuts[middle])
            if len(candidate) <= target:
                high, ids = middle, candidate
            else:
                low = middle + 1
        return ids, cuts[high], omit_reasoning, high

    def fit_continuation(self, messages, previous, turn_start, cap):
        target = self.context - min(cap, 32, max(1, self.context // 4))
        fit = self.fit_prompt(messages, previous)
        if len(fit[0]) <= target:
            return fit, False

        older_turns = sum(m['role'] == 'user' for m in messages[self.history_start:previous])
        old_turn = messages[previous:turn_start]
        omit_reasoning = self.omit_reasoning or any(m.get('reasoning_content') for m in old_turn)
        ids = self.encode(self.prompt_view(messages, previous, turn_start, omit_reasoning))
        if len(ids) <= target:
            return (ids, previous, omit_reasoning, older_turns), False

        # Preserve the question and the end of the actual partial reply. Do not copy old tool records into an excerpt.
        question, answer = old_turn[0]['content'], old_turn[-1]['content']
        head, tail = min(len(question), 512), min(len(answer), 2048)
        while True:
            excerpt = [{'role': 'user', 'content': 'Earlier question (excerpt): ' + question[:head]},
                       {'role': 'assistant', 'content': '… ' + answer[-tail:]}]
            ids = self.encode(excerpt + messages[turn_start:])
            if len(ids) <= target:
                return (ids, previous, omit_reasoning, older_turns), True
            if head == tail == 1:
                raise ValueError('The previous answer and this request cannot fit, even as excerpts. '
                                 'Increase /context or quote the passage you want to continue in a shorter request.')
            head, tail = max(1, head // 2), max(1, tail // 2)

    def generate(self, messages, wire, *, turn_start=None, previous=None, resume=None, cap=None, deferred=None):
        cap = self.output_limit if cap is None else cap
        excerpt, resumed = False, None
        if resume is not None:
            ids, resumed = resume
            start, omit_reasoning, omitted = self.history_start, self.omit_reasoning, 0
        elif previous is not None:
            (ids, start, omit_reasoning, omitted), excerpt = self.fit_continuation(messages, previous, turn_start, cap)
        elif turn_start is None:
            ids = self.encode(messages)
            start, omit_reasoning, omitted = self.history_start, self.omit_reasoning, 0
        else:
            ids, start, omit_reasoning, omitted = self.fit_prompt(messages, turn_start)
        if wire.stop.is_set():
            raise TurnStopped('Stopped.')
        budget = min(cap, self.context - len(ids))
        output = ResponseStream(self, wire, ids, budget, resumed)
        if not ids or min(ids) < 0 or max(ids) >= self.spec.vocab:
            raise ValueError('The tokenizer returned no input or an ID outside the decoder vocabulary.')
        if budget < 1:
            if turn_start is not None and turn_start < len(messages) - 1:
                hint = 'This turn includes tool results. Ask again for a narrower action or increase /context if possible.'
            else:
                hint = ('Increase /context or shorten the prompt.' if self.context < self.context_max
                        else 'Shorten and resend this prompt.')
            raise ValueError(f'The prompt uses {len(ids)} tokens of {self.context} available. '
                             f'At least one token is needed for the reply. {hint}')
        notice = []
        if omit_reasoning and not self.omit_reasoning:
            notice.append('Earlier reasoning is excluded from subsequent prompts.')
        if omitted:
            label = 'turn' if omitted == 1 else 'turns'
            notice.append(f'Omitted {omitted} older {label} from the model prompt.')
        if excerpt:
            notice.append('Continuing from the beginning of the previous question and the end of its partial answer. '
                          'Any tool exchanges from that turn are excluded from this prompt.')
        if notice:
            notice.append('The transcript is still available.')
            if deferred is None:
                wire.send('NOTICE', ' '.join(notice))
            else:
                deferred.extend(part for part in notice if part not in deferred)
        self.history_start, self.omit_reasoning = start, omit_reasoning
        try:
            reply = self.engine.stream(ids, budget, self.tokenizer, None, stop_ids=self.spec.stop_ids,
                                       show_reasoning=False, reasoning_markers=(set(), set()),
                                       on_token=output.token)
            if not isinstance(reply.metrics, dict):
                raise ValueError('The decoder returned invalid metrics.')
        except (Exception, SystemExit) as error:
            self.engine.close(timeout=3)
            if wire.stop.is_set():
                raise ReplyStopped('Stopped.', output) from error
            if isinstance(error, (OSError, OverflowError, ValueError, SystemExit)):
                raise ReplyInterrupted(str(error), output) from error
            raise
        finally:
            output.context()
        return reply, budget, output

    def compact(self, instructions, wire, stats):
        """Replace the history with a shorter summary by the model, in pi's sections. The transcript stays in the UI."""
        if not self.messages:
            raise ValueError('There is nothing to summarize yet.')
        parts = []
        for message in self.messages:
            content = message.get('content') or ''
            if message['role'] == 'tool':
                parts.append(f'Tool {message.get("name")} returned: {content[:MAX_COMPACT_TOOL_CHARS]}')
                continue
            calls = ', '.join(call['function']['name'] for call in message.get('tool_calls') or ())
            parts.append(f'{message["role"].capitalize()}: {content}' + (f' [called {calls}]' if calls else ''))
        transcript = '\n\n'.join(parts)
        request = COMPACT_PROMPT + (f' Also: {instructions.strip()}' if instructions.strip() else '')
        reserve = min(self.output_limit, max(1, self.context // 4))
        while True:
            messages = [{'role': 'user', 'content': f'<conversation>\n{transcript}\n</conversation>\n\n{request}'}]
            if len(self.encode(messages)) + reserve <= self.context or len(transcript) < 256:
                break
            transcript = '… ' + transcript[len(transcript) // 4:]  # drop the oldest quarter until it fits
        reply, _, output = self.generate(messages, wire, cap=reserve)
        stats.record(reply, output.first)
        summary = output.text(reply).strip()
        if not summary:
            raise ValueError('The model wrote no summary. The conversation is unchanged.')
        messages = [{'role': 'user', 'content': 'Summary of the conversation so far:\n\n' + summary},
                    {'role': 'assistant', 'content': 'Understood. I will continue from this summary.'}]
        size = len(self.encode(messages))
        if size >= self.history_slots(self.encode, math.inf):
            wire.send('NOTICE', 'The conversation is already as short as its summary, so it stays as it is.')
            return
        self.begin(messages)
        self.used = size
        wire.send('NOTICE', 'Summarized the earlier conversation to free context.')
        wire.send('CONTEXT', f'{self.used} {self.context}')

    def save_reply(self, messages, turn_start, answer, thinking, partial):
        self.messages = [*messages, {'role': 'assistant', 'content': answer, 'reasoning_content': thinking}]
        self.partial_turn = turn_start if partial else None

    def send(self, prompt, wire, stats):
        if not prompt.strip():
            raise ValueError('Enter a nonempty prompt.')
        turn_start = len(self.messages)
        previous = self.partial_turn if prompt.strip().casefold() in ('continue', 'continua', 'continúa') else None
        messages = [*self.messages, {'role': 'user', 'content': prompt}]
        extra = self.context
        thinking_allowance = max(256, min(self.output_limit, DEFAULT_OUTPUT_TOKENS))
        thinking_extra, deadline = 0, None
        answer, thinking, last_text, last_thought = '', '', '', ''
        generated, notices = [], []
        frame_text_start = 0
        resume, projected = None, None
        auto, cap = False, self.output_limit

        while not wire.closed:
            if wire.stop.is_set():
                raise TurnStopped('Stopped.')
            try:
                if projected is None:
                    reply, budget, output = self.generate(messages, wire, turn_start=turn_start, previous=previous,
                                                          resume=resume, cap=cap)
                else:
                    reply, budget, output = self.generate(projected, wire, turn_start=len(projected) - 1,
                                                          previous=turn_start, cap=cap, deferred=notices)
            except ValueError as error:
                if isinstance(error, ReplyInterrupted):
                    answer += ''.join(error.output.chunks['TEXT'])
                    thinking += ''.join(error.output.chunks['THINK'])
                    if answer.strip():
                        self.save_reply(messages, turn_start, answer, thinking, True)
                if isinstance(error, TurnStopped) or not auto or not answer.strip():
                    raise
                notices.append(str(error))
                break

            stats.record(reply, output.first)
            if auto:
                extra -= len(reply.tokens)
            generated.extend(reply.tokens)
            chunk = output.text(reply)
            answer += chunk
            thought = ''.join(output.chunks['THINK'])
            thinking += thought
            limited = len(reply.tokens) == budget and not output.stopped
            qwen_call = output.qwen_turn is not None and output.qwen_turn.started
            inkling_call = output.qwen_turn is None and self.controls.get(INVOKE) in generated
            pending_tool = qwen_call or inkling_call or self.framed and output.state == 'header'

            if limited:
                # A partially emitted tool is resumable only on the exact token prefix.
                if answer.strip():
                    self.save_reply(messages, turn_start, answer, thinking, True)
                prefix = output.ids + reply.tokens
                progress = bool(chunk.strip() and chunk.strip() != last_text)
                reasoning = output.state == 'THINK' and (bool(thought.strip() and thought.strip() != last_thought)
                                                         or not auto and not thought)
                if progress:
                    thinking_extra, deadline = 0, None
                elif auto and not pending_tool:
                    thinking_extra += len(reply.tokens)
                cap = min(self.output_limit, extra)
                if reasoning and not progress and not pending_tool:
                    cap = min(cap, thinking_allowance - thinking_extra)
                floor = min(cap, 32, max(1, self.context // 4))
                exact = len(prefix) + (1 if pending_tool or reasoning and not progress else max(1, floor)) <= self.context
                if pending_tool and not exact:
                    notices.append('The context limit interrupted a tool call. The tool was not run.')
                elif extra <= 0:
                    notices.append('Automatic continuation used the extra token budget set by the context window.')
                elif reasoning and not progress and not exact:
                    notices.append('Automatic continuation reached the context limit during reasoning.')
                elif reasoning and not progress and cap <= 0:
                    notices.append('Automatic continuation reached its reasoning budget without visible progress.')
                elif reasoning and not progress and deadline is not None and time.monotonic() >= deadline:
                    notices.append('Automatic continuation timed out while waiting for visible progress.')
                elif not (pending_tool or progress or reasoning):
                    boundary = 'context' if output.used >= self.context else 'output'
                    if answer.strip():
                        notices.append('Automatic continuation stopped because it made no visible progress.')
                    else:
                        notices.append(f'The reply reached the {boundary} limit without visible text.')
                else:
                    if reasoning and not progress and not pending_tool and deadline is None:
                        deadline = time.monotonic() + CONTINUATION_SECONDS
                    auto, last_text, last_thought = True, chunk.strip(), thought.strip()
                    if exact:
                        resume, projected = (prefix, output), None
                    else:
                        # The instruction is only in the model prompt. History keeps one assistant answer.
                        projected = [*messages, {'role': 'assistant', 'content': answer},
                                     {'role': 'user', 'content': 'Continue the same answer exactly where it stopped. '
                                                              'Avoid repeating the preceding text.'}]
                        resume, generated = None, []
                        frame_text_start = len(answer)
                    continue
                if pending_tool and exact:
                    notices.append('The unfinished tool call was not run.')
                break

            calls = None
            if qwen_call:
                calls = output.qwen_turn.finish(generated)
            elif inkling_call:
                if not self.tools:
                    raise ValueError('This session has no compatible workspace tools.')
                framed_text, framed_thought, calls = tool_frames(generated, self.controls, self.tokenizer)
                streamed = answer[frame_text_start:]
                if framed_text.startswith(streamed):
                    extra_text = framed_text[len(streamed):]
                    output.write('TEXT', extra_text)
                    answer += extra_text
                if not thinking:
                    thinking = framed_thought
            if calls is None:
                if not answer.strip():
                    where = ' while it was reasoning' if output.state == 'THINK' else ''
                    raise ValueError(f'The model ended its reply{where}, without visible text. Rephrase the prompt or resend it.')
                self.save_reply(messages, turn_start, answer, thinking, False)
                break

            if any(c['function']['name'] not in self.tools for c in calls):
                raise ValueError('The model requested an unadvertised workspace tool.')
            messages.append({'role': 'assistant', 'content': answer, 'reasoning_content': thinking, 'tool_calls': calls})
            # Bytes for the results of these calls. At 3 to 4 bytes a token they leave about half of the free window.
            room = 2 * (self.context - self.used)
            for call in calls:
                fn = call['function']
                name = fn['name']
                path = fn['arguments'].get('path', '.') if isinstance(fn['arguments'], dict) else ''
                wire.send('TOOL', f'{name}\t{path}')
                result = self.workspace.execute(name, fn['arguments'], wire.approve, room)
                if wire.closed:
                    return
                if not isinstance(result, str):
                    raise ValueError('The workspace tool returned an invalid result.')
                room -= len(result.encode())
                wire.send('TOOLOUT', result)
                wire.send('TOOLEND', self.workspace.outcome)
                messages.append({'role': 'tool', 'name': name, 'content': result})
            # Carry completed side effects in history. Only newly generated calls can execute.
            self.messages = messages.copy()
            self.partial_turn = None
            answer, thinking, last_text, last_thought = '', '', '', ''
            thinking_extra, deadline, frame_text_start = 0, None, 0
            resume, projected, generated = None, None, []
            auto, cap = False, self.output_limit

        if notices:
            if self.partial_turn == turn_start:
                notices.append('The reply may be incomplete. Send “Continue” to resume from the visible answer.')
            elif not answer.strip() and len(self.messages) == turn_start:
                effort = ' lower /effort,' if self.effort_options else ''
                notices.append(f'Increase /output,{effort} or increase /context if available, then resend the prompt.')
            wire.send('NOTICE', ' '.join(notices))


SKILL_NAME = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')
TEMPLATE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
MAX_RESOURCE_BYTES = 64 * 1024
MAX_SKILL_CHARS = 12000  # of a skill: about a third of an 8K-token window, and of a smaller one
# Typed in the interface these run its own commands, so a template with one of these names would never be reached.
INTERFACE_COMMANDS = {'new', 'clear', 'reset', 'model', 'models', 'compact', 'copy', 'exit', 'quit', 'help', 'status',
                      'think', 'reasoning', 'tools', 'output', 'theme', 'interface', 'settings', 'experiments',
                      'effort', 'ram', 'context', 'qsa', 'kv', 'mouse', 'borrow', 'scheduler', 'ple', 'draft'}


def frontmatter(text):
    """The `key: value` lines between --- fences, and the text after them. Enough of YAML for pi's resources."""
    fields = {}
    if not text.startswith('---\n'):
        return fields, text
    end = text.find('\n---', 3)
    if end < 0:
        return fields, text
    key = None
    for line in text[4:end].splitlines():
        if key and line[:1] in (' ', '\t'):  # a folded or literal block (description: >) continues indented
            fields[key] = f'{fields[key]} {line.strip()}'.strip()
            continue
        name, colon, value = line.partition(':')
        key = None
        if colon and name.strip() and not name.startswith((' ', '\t')):
            value = value.strip()
            key = name.strip() if value in ('', '|', '>', '|-', '>-') else None
            fields[name.strip()] = '' if key else value.strip('"\'')
    return fields, text[text.find('\n', end + 1) + 1:] if text.find('\n', end + 1) >= 0 else ''


def read_resource(path):
    try:
        if not path.is_file():
            return None
        raw = path.read_bytes()[:MAX_RESOURCE_BYTES]
    except OSError:
        return None
    return raw.decode('utf-8', errors='replace')


def pi_resources(workspace, home=None):
    """pi's skills and prompt templates (Markdown with frontmatter): {command: (kind, description, path, body)}.

    Skills: SKILL.md under .pi/skills or .agents/skills in the workspace and the folders above it up to the
    repository root, then ~/.pi/agent/skills and ~/.agents/skills. Prompt templates: the .md files directly in
    .pi/prompts of the workspace, then ~/.pi/agent/prompts. The first of a name wins, as in pi."""
    home = Path.home() if home is None else home
    project = []
    for folder in (workspace, *workspace.parents):
        project.append(folder)
        if (folder / '.git').exists() or folder == home:
            break
    found = {}
    skill_roots = [f / sub for f in project for sub in ('.pi/skills', '.agents/skills')]
    skill_roots += [home / '.pi/agent/skills', home / '.agents/skills']
    for root in skill_roots:
        try:
            paths = sorted(root.rglob('SKILL.md'))[:256] if root.is_dir() else []
        except OSError:
            paths = []
        for path in paths:
            fields, body = frontmatter(read_resource(path) or '')
            name, description = fields.get('name', ''), fields.get('description', '')
            if len(name) <= 64 and SKILL_NAME.fullmatch(name) and description and f'skill:{name}' not in found:
                found[f'skill:{name}'] = ('skill', description[:1024], path, body)
    for root in (workspace / '.pi/prompts', home / '.pi/agent/prompts'):
        try:
            paths = sorted(root.glob('*.md')) if root.is_dir() else []
        except OSError:
            paths = []
        for path in paths:
            name = path.stem
            if not TEMPLATE_NAME.fullmatch(name) or name in INTERFACE_COMMANDS or name in found:
                continue
            fields, body = frontmatter(read_resource(path) or '')
            first = next((line.strip() for line in body.splitlines() if line.strip()), '')
            hint = fields.get('argument-hint', '')
            found[name] = ('prompt', (fields.get('description') or first)[:200] + (f' {hint}' if hint else ''),
                           path, body)
    return found


TEMPLATE_ARGUMENT = re.compile(r'\$\{@:(\d+)(?::(\d+))?\}|\$\{@:-([^}]*)\}|\$\{(\d+):-([^}]*)\}|\$(@|ARGUMENTS)|\$(\d+)')


def fill_template(body, arguments):
    """pi's argument syntax: $1, $@ and $ARGUMENTS, ${1:-default}, ${@:-default}, ${@:N} and ${@:N:L}."""
    try:
        args = shlex.split(arguments)
    except ValueError:
        args = arguments.split()

    def value(match):
        start, length, all_default, index, default, everything, number = match.groups()
        if start:
            first = max(int(start) - 1, 0)
            return ' '.join(args[first:first + int(length)] if length else args[first:])
        if all_default is not None:
            return ' '.join(args) or all_default
        if index:
            return args[int(index) - 1] if 0 < int(index) <= len(args) else default
        if everything:
            return ' '.join(args)
        return args[int(number) - 1] if 0 < int(number) <= len(args) else ''
    return TEMPLATE_ARGUMENT.sub(value, body)


def expand_command(prompt, resources, context=8192):
    """/name args runs a prompt template and /skill:name args loads a skill, as in pi. Anything else is unchanged."""
    if not prompt.startswith('/'):
        return prompt
    name, _, arguments = prompt[1:].partition(' ')
    entry = resources.get(name)
    if entry is None:
        return prompt
    kind, _, path, body = entry
    if kind == 'prompt':
        return fill_template(body, arguments.strip())
    limit = min(MAX_SKILL_CHARS, context * 3 // 2)
    if len(body) > limit:
        body = body[:limit] + '\n[Cut to fit the context window.]'
    request = f'\n\n{arguments.strip()}' if arguments.strip() else ''
    return f'<skill name="{name[6:]}" location="{path}">\n{body.strip()}\n</skill>{request}'


def project_context(workspace, limit):
    """AGENTS.md or CLAUDE.md from the workspace and the folders above it, outermost first, as pi reads them."""
    blocks, size = [], 0
    for folder in reversed((workspace, *workspace.parents)):
        for name in CONTEXT_FILES:
            path = folder / name
            try:
                if not path.is_file():
                    continue
                text = path.read_bytes()[:limit + 1].decode('utf-8', errors='replace')
            except OSError:
                continue
            blocks.append((path, text))
            break  # one file per folder: AGENTS.md wins over CLAUDE.md
    kept = []
    for path, text in reversed(blocks):  # the nearest files matter most: keep them when the budget runs out
        if size + len(text.encode()) > limit:
            text = text.encode()[:max(0, limit - size)].decode('utf-8', errors='ignore')
            text += '\n[Cut to fit the context budget.]'
        size += len(text.encode())
        kept.append(f'<project_instructions path="{path}">\n{text}\n</project_instructions>')
        if size >= limit:
            break
    return list(reversed(kept))


def system_prompt(workspace, context=8192):
    blocks = project_context(workspace, min(MAX_CONTEXT_BYTES, context // 2))
    context = ('\n\n<project_context>\nProject-specific instructions and guidelines:\n\n' + '\n\n'.join(blocks)
               + '\n</project_context>') if blocks else ''
    return f'{SYSTEM_PROMPT}{context}\n\nProject folder: {workspace}'


def with_system(render_effort, workspace, context):
    """Put the system prompt before every view of the history, so token counts include it."""
    def render(mode, window=context):
        encode, names = render_effort(mode)
        prompt = system_prompt(workspace, window)
        return (lambda messages: encode([{'role': 'system', 'content': prompt}, *messages])), names
    render.accepts_context = True
    return render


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
    # Query intrinsic capabilities even if a shell requested QSA on another model.
    info_env = {key: value for key, value in env.items() if key not in ('MODEL_QSA', 'QWEN_QSA')}
    try:
        process = subprocess.run([binary, 'info'], capture_output=True, text=True, check=True, timeout=15, env=info_env)
    except subprocess.CalledProcessError as error:
        raise ValueError((error.stderr or '').strip().rpartition('\n')[2] or str(error)) from error
    info = json.loads(process.stdout)
    if not isinstance(info, dict):
        raise ValueError('Native info must contain a JSON object.')
    env['MODEL_MEMORY'] = env.get('MODEL_MEMORY') or env.get('QWEN_MEMORY') or default_memory_setting(info)
    context = native_context(spec, info)
    if context is None:
        raise ValueError('Cannot determine the native context length.')
    decoder = DecoderSettings(binary, folder, info, env, context=context)
    env = decoder.environment()
    try:
        tokenizer = Tokenizer.from_file(str(files['tokenizer.json']))
    except Exception as error:
        raise ValueError(f'Cannot load the source tokenizer ({error}).') from error
    controls = control_tokens(tokenizer, spec.vocab)
    effort = env.get('C2SI_CHAT_EFFORT')
    target, effort_options = None, ()
    qwen_tools = None
    if profile:
        qwen4.reasoning_markers(tokenizer)  # Validate the codec's declared protocol.
        if any(mark not in controls for mark in (qwen4.START, qwen4.END, qwen4.THINK, qwen4.DONE)):
            raise ValueError('Qwen4 chat controls exceed the native vocabulary.')
        if effort is not None and effort not in qwen4.EFFORTS:
            raise ValueError(f'Qwen4 reasoning effort must be one of {", ".join(qwen4.EFFORTS)}.')
        templated = True
        effort_options = qwen4.EFFORTS
        effort = effort or 'high'
        if TOOL_START in controls and TOOL_END in controls and controls[qwen4.END] in spec.stop_ids:
            from frontend.chat.workspace_tools import WorkspaceTools
            target = WorkspaceTools(workspace)
            qwen_tools = qwen4.tool_schemas(target.schemas)

        def render_effort(mode):
            schemas = target.schemas if target else ()
            def encode(messages):
                return qwen4.encode(files['tokenizer.json'], qwen4.render(messages, mode, tools=schemas))
            return encode, qwen_tools or ()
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

    if target:  # only templates with tools are known to take a system turn
        render_effort = with_system(render_effort, target.root, context)
    encode, tool_names = render_effort(effort)
    weights = info.get('weights_bytes', 0)
    return Chat(SessionEngine(binary, env=env), tokenizer, encode, spec, context, controls=controls,
                templated=templated, workspace=target, tools=tool_names, effort=effort, effort_options=effort_options,
                render_effort=render_effort, weights_bytes=weights if type(weights) is int and weights > 0 else 0,
                qwen_tools=qwen_tools, decoder=decoder)


def greet(wire, chat, label, workspace):
    """Tells the interface what it shows of a new conversation. Returns the skills and templates it offers."""
    wire.send('READY', f'{label} · {"file tools" if chat.tools else "chat only"}')
    for notice in chat.decoder.notices if chat.decoder else ():
        wire.send('NOTICE', notice)
    chat.settings(wire)
    wire.send('CONTEXT', f'0 {chat.context}')
    resources = pi_resources(workspace)
    if resources:
        wire.send('COMMANDS', '\n'.join(f'{name}\t{" ".join(entry[1].split())}' for name, entry in resources.items()))
    return resources


def run(wire, chat, start=dict):
    """Answers requests until the wire closes. start() begins each conversation and returns its commands."""
    resources = start()
    while (request := wire.receive()) is not None:
        verb, prompt = request
        if verb == b'STOP':
            continue  # nothing is running
        if verb == b'NEW':
            chat.begin()
            if chat.render_effort:  # the project's instructions may have changed
                chat.encode, _ = chat._encode_for(chat.effort, chat.context)
            resources = start()
            wire.send('DONE')
            continue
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
        if verb not in (b'SEND', b'COMPACT'):
            wire.send('ERROR', 'No write proposal is waiting for this command.')
            continue
        stats, turn, messages, used = TurnStats(), len(chat.messages), chat.messages, chat.used
        view = chat.history_start, chat.omit_reasoning
        try:
            if verb == b'SEND':
                chat.send(expand_command(prompt, resources, chat.context), wire, stats)
            else:
                chat.compact(prompt, wire, stats)
        except TurnStopped:
            resume = ' Send “Continue” to resume from the visible answer.' if chat.partial_turn == turn else ''
            wire.send('NOTICE', 'Stopped.' + resume)
        except (OSError, ValueError) as error:
            wire.send('ERROR', str(error))
        except Exception as error:  # one bad turn must not end the session
            wire.send('ERROR', f'{type(error).__name__}: {error}')
        finally:
            if chat.messages is messages:  # nothing was kept, so the request takes no space or history drop
                chat.history_start, chat.omit_reasoning = view
                if chat.used != used:
                    chat.used = used
                    wire.send('CONTEXT', f'{used} {chat.context}')
            for kind, report in (('STATS', stats.text()), ('STATUS', stats.status())):
                if report:
                    wire.send(kind, report)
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
        chat.engine.stop = wire.stop
        wire.watch(chat.engine.abort)
        label = args.binary.parent.resolve().name if args.binary.name in ('bin', 'model') else args.binary.name
        run(wire, chat, lambda: greet(wire, chat, label, args.workspace.resolve()))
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
