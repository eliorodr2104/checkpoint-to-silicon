"""Text-only Qwen4 chat segments for the native tokenizer."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess

PROFILE = 'qwen4-text-v1'
EFFORTS = ('off', 'low', 'high', 'xhigh')
START, END, THINK, DONE = '<|im_start|>', '<|im_end|>', '<think>', '</think>'
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Segment:
    text: str
    control: bool


def profile(config):
    value = config.get('c2si_chat_protocol')
    if value is not None:
        if value != PROFILE:
            raise ValueError(f'unsupported chat protocol {value!r}')
        return value
    if config.get('tokenizer_class') == 'Qwen4Tokenizer':
        return PROFILE  # vendor declaration, with no imported tokenizer code
    return None


def render(messages, effort=None):
    """Render text-only history and the generation suffix using the Qwen4 protocol."""
    effort = 'high' if effort is None else effort
    if effort not in EFFORTS:
        raise ValueError('Qwen4 reasoning effort must be off, low, high or xhigh')
    segments = []

    def data(text):
        if text:
            segments.append(Segment(text, False))

    for message in [{'role': 'system', 'content': f'Reasoning effort is set to {effort}.'}, *messages]:
        role = message.get('role')
        if role == 'developer':
            role = 'system'
        if role not in ('system', 'user', 'assistant') or message.get('tool_calls'):
            raise ValueError('Qwen4 text-only chat supports system, developer, user and assistant text turns')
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
            segments.extend((Segment(END, True), Segment('\n', True)))
        else:
            data(content)
            segments.append(Segment(f'{END}\n', True))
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


def encode(tokenizer_json, segments):
    compiler = ROOT / 'build/c2si'
    executable = str(compiler) if compiler.is_file() else shutil.which('c2si')
    if not executable:
        raise ValueError('Qwen4 text chat needs c2si tokenize with segment input')
    request = json.dumps([asdict(segment) for segment in segments], ensure_ascii=False)
    result = subprocess.run([executable, 'tokenize', tokenizer_json, '--segments', '-'],
                            input=request, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or 'Qwen4 segment tokenization failed')
    words = result.stdout.split()
    if not words or any(not word.isascii() or not word.isdecimal() for word in words):
        raise ValueError('c2si tokenize returned malformed token IDs')
    count, *ids = map(int, words)
    if count != len(ids):
        raise ValueError('c2si tokenize returned an invalid token count')
    return ids
