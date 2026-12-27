"""Qwen4 chat and function frames for the native tokenizer."""

import json
from pathlib import Path
import re
from collections import OrderedDict, deque

from tools.tokenizer_cli import Segment, encode as _encode_segments

_ENCODE_CACHE_MAX = 32
_encode_cache = OrderedDict()


def encode(tokenizer_json, segments):
    """Encode Qwen4 segments via the compiler CLI, caching identical segment sequences."""
    batch = tuple(segments)
    try:
        path = Path(tokenizer_json).resolve()
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, batch)
    except OSError:
        key = None
    if key is not None and key in _encode_cache:
        _encode_cache.move_to_end(key)
        return list(_encode_cache[key])
    ids = _encode_segments(tokenizer_json, batch)
    if key is not None:
        _encode_cache[key] = tuple(ids)
        if len(_encode_cache) > _ENCODE_CACHE_MAX:
            _encode_cache.popitem(last=False)
    return ids

PROFILE = 'qwen4-text-v1'
EFFORTS = ('off', 'low', 'high', 'xhigh')
START, END, THINK, DONE = '<|im_start|>', '<|im_end|>', '<think>', '</think>'
TOOL_OPEN, TOOL_CLOSE = '<tool_call>', '</tool_call>'
NAME = r'[A-Za-z_][A-Za-z0-9_]{0,63}'
FUNCTION = re.compile(rf'\r?\n<function=({NAME})>\r?\n')
PARAMETER = re.compile(rf'<parameter=({NAME})>\r?\n(.*?)\r?\n</parameter>\r?\n', re.DOTALL)
FUNCTION_END = re.compile(r'</function>\r?\n')
MAX_TOOL_BYTES = 128 * 1024


def tool_schemas(tools):
    schemas = {}
    for tool in tools:
        function = tool['function']
        name = function['name']
        parameters = function['parameters']
        if (not re.fullmatch(NAME, name) or name in schemas or parameters['type'] != 'object'
                or not parameters.keys() >= {'properties', 'required'}):
            raise ValueError('Invalid Qwen4 tool schema.')
        schemas[name] = parameters
    return schemas


def tool_frame(call):
    name, args = call['name'], call['arguments']
    if not re.fullmatch(NAME, name) or not isinstance(args, dict):
        raise ValueError('Invalid Qwen4 call history.')
    content = [f'<function={name}>\n']
    for key, value in args.items():
        if not re.fullmatch(NAME, key):
            raise ValueError('Invalid Qwen4 parameter name.')
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, allow_nan=False)
        content.append(f'<parameter={key}>\n{value}\n</parameter>\n')
    content.append('</function>\n')
    # One ordinary body segment preserves the vendor BPE boundaries.
    return [Segment(f'{TOOL_OPEN}\n', True), Segment(''.join(content), False), Segment(TOOL_CLOSE, True)]


def tool_prologue(tools):
    intro = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
             'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
    yield Segment(intro, True)
    for tool in tools:
        yield Segment(json.dumps(tool, ensure_ascii=False), False)
        yield Segment('\n', True)
    yield Segment('</tools>\n\nIf you choose to call a function, use exactly this format:\n', True)
    yield Segment(f'{TOOL_OPEN}\n', True)
    yield Segment('<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n'
                  '</parameter>\n</function>\n', False)
    yield Segment(TOOL_CLOSE, True)


def profile(config):
    value = config.get('c2si_chat_protocol')
    if value is not None:
        if value != PROFILE:
            raise ValueError(f'unsupported chat protocol {value!r}')
        return value
    if config.get('tokenizer_class') == 'Qwen4Tokenizer':
        return PROFILE  # vendor declaration, with no imported tokenizer code
    return None


def render(messages, effort=None, *, tools=()):
    """Render typed history and the generation suffix using the Qwen4 protocol."""
    effort = 'high' if effort is None else effort
    if effort not in EFFORTS:
        raise ValueError('Qwen4 reasoning effort must be off, low, high or xhigh')
    segments = []
    schemas = tool_schemas(tools)
    pending = deque()

    def data(text):
        if text:
            segments.append(Segment(text, False))

    for index, message in enumerate([{'role': 'system', 'content': f'Reasoning effort is set to {effort}.'}, *messages]):
        role = message.get('role')
        if role == 'developer':
            role = 'system'
        calls = message.get('tool_calls') or ()
        if role not in ('system', 'user', 'assistant', 'tool') or not tools and (role == 'tool' or calls):
            raise ValueError('Qwen4 text-only chat supports system, developer, user and assistant text turns')
        if pending and role != 'tool' or calls and role != 'assistant':
            raise ValueError('Qwen4 tool results must follow their assistant calls.')
        if role == 'tool' and (not pending or message.get('name') != pending.popleft()):
            raise ValueError('Qwen4 tool results must match their call order.')
        content = message.get('content')
        if content is None:
            content = ''
        if not isinstance(content, str):
            raise ValueError('Qwen4 text-only chat requires string content')
        segments.append(Segment(f'{START}{role}\n', True))
        if role == 'assistant':
            reasoning = message.get('reasoning_content', message.get('reasoning'))
            if reasoning is None:
                reasoning = ''
            if not isinstance(reasoning, str):
                raise ValueError('Qwen4 text-only chat requires string reasoning content')
            segments.append(Segment(THINK, True))
            data(reasoning.strip())
            segments.append(Segment(DONE, True))
            data(content.strip())
            for entry in calls:
                call = entry['function']
                if call['name'] not in schemas:
                    raise ValueError('Qwen4 tool call history contains an unadvertised tool.')
                segments.extend(tool_frame(call))
                pending.append(call['name'])
            segments.extend((Segment(END, True), Segment('\n', True)))
        else:
            data(content)
            if tools and not index:
                segments.append(Segment('\n\n', True))
                segments.extend(tool_prologue(tools))
            segments.append(Segment(f'\n{END}\n' if role == 'tool' else f'{END}\n', True))
    if pending:
        raise ValueError('Qwen4 tool results are incomplete.')
    segments.extend((Segment(f'{START}assistant\n', True), Segment(THINK, True)))
    if effort == 'off':
        segments.append(Segment(DONE, True))
    return segments


def reasoning_markers(tokenizer):
    controls = {token.content: i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    if any(control not in controls for control in (START, END, THINK, DONE)):
        raise ValueError('Qwen4 codec lacks the declared chat control tokens')
    if set(controls.values()).intersection(tokenizer.get_vocab(with_added_tokens=False).values()):
        raise ValueError('Qwen4 control IDs overlap the ordinary vocabulary')
    return {controls[THINK]}, {controls[DONE]}


def parse_call(text, schemas):
    if len(text.encode('utf-8')) > MAX_TOOL_BYTES:
        raise ValueError('Qwen4 tool call is too large.')
    header = FUNCTION.match(text)
    if not header:
        raise ValueError('Malformed Qwen4 function frame.')
    name = header[1]
    if name not in schemas:
        raise ValueError('The model requested an unadvertised workspace tool.')
    schema = schemas[name]
    args = {}
    at = header.end()
    while (match := PARAMETER.match(text, at)) is not None:
        key, value = match.groups()
        if key in args or key not in schema['properties']:
            raise ValueError('Duplicate or unexpected Qwen4 tool parameter.')
        prop = schema['properties'][key]
        kind = prop['type']
        if kind == 'integer':
            if not re.fullmatch(r'-?(0|[1-9][0-9]{0,15})', value.strip()):
                raise ValueError(f'Qwen4 tool parameter {key} must be an integer.')
            value = int(value)
            if value < prop.get('minimum', value) or value > prop.get('maximum', value):
                raise ValueError(f'Qwen4 tool parameter {key} is out of range.')
        elif kind != 'string':
            raise ValueError(f'Unsupported Qwen4 workspace parameter type {kind}.')
        elif len(value) > prop.get('maxLength', len(value)):
            raise ValueError(f'Qwen4 tool parameter {key} is too long.')
        args[key] = value
        at = match.end()
    if not FUNCTION_END.fullmatch(text, at) or not set(schema['required']) <= args.keys():
        raise ValueError('Incomplete or malformed Qwen4 tool parameters.')
    return {'type': 'function', 'function': {'name': name, 'arguments': args}}


class ToolTurn:
    """Collect body IDs only after thinking. Tool execution waits for the real end-of-turn ID."""

    def __init__(self, controls, tokenizer, schemas):
        self.controls, self.tokenizer, self.schemas = controls, tokenizer, schemas
        self.open, self.close = controls[TOOL_OPEN], controls[TOOL_CLOSE]
        self.body, self.calls, self.gap = None, [], []
        self.invalid = False

    @property
    def started(self):
        return self.body is not None or bool(self.calls)

    def step(self, state, value, control):
        if state == 'THINK':
            return 'TEXT' if value == self.controls[DONE] else 'THINK'
        if state == 'qwen-tool':
            if value == self.close:
                self.calls.append(self.body)
                self.body = None
                return 'qwen-tool-tail'
            if control:
                self.invalid = True
            else:
                self.body.append(value)
            return state
        if value == self.open:
            if self.gap:
                self.invalid |= bool(self.tokenizer.decode(self.gap, skip_special_tokens=False).strip())
                self.gap.clear()
            self.body = []
            return 'qwen-tool'
        if state == 'qwen-tool-tail':
            if control:
                self.invalid = True
            else:
                self.gap.append(value)
            return state
        if value == self.controls[THINK]:
            return 'THINK'
        if control and value != self.controls[DONE]:
            self.invalid = True
        return 'TEXT'

    def finish(self, tokens):
        if (self.invalid or self.body is not None or not self.calls or not tokens
                or tokens[-1] != self.controls[END]
                or self.tokenizer.decode(self.gap, skip_special_tokens=False).strip()):
            raise ValueError('Expected complete Qwen4 tool frames and a native end of turn.')
        return [parse_call(self.tokenizer.decode(body, skip_special_tokens=False), self.schemas) for body in self.calls]
