#!/usr/bin/env python3
"""Generate text with a compiled decoder and its source tokenizer, once or as an interactive chat."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from frontend.chat.template import template
from tools.model_spec import hashes, read_text_spec


def sampling(folder, args):
    """Command-line values win; otherwise the checkpoint's generation_config.json; otherwise greedy."""
    path = folder / 'generation_config.json'
    config = json.loads(path.read_text()) if path.is_file() else {}
    temperature = args.temperature if args.temperature is not None else config.get('temperature', 0)
    if args.greedy or not config.get('do_sample', True) and args.temperature is None:
        temperature = 0
    if not temperature:
        return []  # greedy works with every compiled binary, including ones built before sampling
    top_k = args.top_k or config.get('top_k') or 40
    top_p = args.top_p or config.get('top_p') or 1.0
    return [f'{temperature:g}', str(top_k), f'{top_p:g}', str(args.seed)]


def markers(tokenizer):
    """Reasoning and visible-answer markers used by Qwen and Inkling templates."""
    special = {token.content: i for i, token in tokenizer.get_added_tokens_decoder().items()
               if token.special or token.content in ('<think>', '</think>')}
    start = {i for text, i in special.items() if 'think' in text and '/' not in text}
    end = {i for text, i in special.items() if '/think' in text or 'content_text' in text}
    return start, end


def starts_in_reasoning(ids, start, tokenizer):
    if start:
        for token in reversed(ids):
            if token in start:
                return True
            if not tokenizer.decode([token], skip_special_tokens=False).isspace():
                break
    return False


@dataclass
class Reply:
    tokens: list
    answer: list
    metrics: dict
    thinking: bool


def no_visible_answer(reply, budget, stop_ids):
    where = ' durante il ragionamento' if reply.thinking else ''
    if reply.tokens and reply.tokens[-1] in stop_ids:
        return f'Il modello ha emesso il token di fine {reply.tokens[-1]}{where}, senza testo visibile.'
    if len(reply.tokens) == budget:
        return f'Il budget di {budget} token è esaurito{where}, senza testo visibile.'
    return f'Il modello si è fermato{where} senza testo visibile ({len(reply.tokens)} token).'


class Engine:
    """Runs the binary. Greedy requests share one `serve` process (weights mapped once, page cache warm);
    sampled ones start `generate`, since serve is greedy only."""

    def __init__(self, binary, options):
        self.binary, self.options, self.server = binary, options, None

    def request(self, ids, max_tokens):
        header = f'{len(ids)} ' + ' '.join(map(str, ids)) + '\n'
        if self.options:
            process = subprocess.Popen([self.binary, 'generate', str(max_tokens), *self.options], text=True,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            process.stdin.write(header)
            process.stdin.close()
            return process.stdout, process
        if self.server is None or self.server.poll() is not None:
            self.server = subprocess.Popen([self.binary, 'serve'], text=True, bufsize=1,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.server.stdin.write(f'generate {max_tokens}\n' + header)
        self.server.stdin.flush()
        return self.server.stdout, None

    def stream(self, ids, max_tokens, tokenizer, out, *, stop_ids, show_reasoning):
        """Print complete text chunks as tokens arrive. Reasoning stays out of the answer."""
        lines, process = self.request(ids, max_tokens)
        tokens, answer, pending, metrics = [], [], [], None
        start, end = markers(tokenizer)
        thinking = starts_in_reasoning(ids, start, tokenizer)
        for line in lines:
            label, value = line.rstrip('\n').split(' ', 1)
            if label == 'TOKEN':
                token = int(value)
                tokens.append(token)
                if token in stop_ids:
                    continue
                if token in start or token in end:
                    thinking, pending = token in start, []
                    continue
                if thinking and not show_reasoning:
                    continue
                pending.append(token)
                # Byte-level BPE: chunks decode independently. Hold back a partial UTF-8 sequence.
                text = tokenizer.decode(pending, skip_special_tokens=True)
                if not text.endswith('\ufffd'):
                    if thinking:
                        sys.stderr.write(paint('2', text, sys.stderr))
                        sys.stderr.flush()
                    else:
                        answer.extend(pending)
                        if out:
                            out.write(text)
                            out.flush()
                    pending = []
            elif label == 'METRICS':
                metrics = json.loads(value)
                if process is None:
                    break
        if process is not None and process.wait():
            raise SystemExit(process.stderr.read())
        if metrics is None:
            raise SystemExit('the decoder process ended without a METRICS line')
        return Reply(tokens, answer, metrics, thinking)

    def close(self):
        if self.server is not None:
            self.server.stdin.close()
            self.server.wait()


def paint(code, text, stream=sys.stderr):
    """ANSI colour only on a terminal, so piped output stays plain."""
    return f'\033[{code}m{text}\033[0m' if stream.isatty() else text


def report(tokens, m):
    """Generated tokens, real decode speed and how much the speculative drafts saved, one fact per line."""
    produced = len(tokens)
    after_first = max(produced - 1, 0)  # the first token comes out of the prefill
    prefill_s, decode_s, passes = m['prefill_ms'] / 1000, m['decode_ms'] / 1000, m['decode_steps']
    rows = [('prompt', f'{m["prompt_tokens"]} token · {prefill_s:.2f} s · '
                       f'{m["prompt_tokens"] / max(prefill_s, 1e-9):.0f} tok/s'),
            ('risposta', f'{produced} token · {decode_s:.2f} s'
                         + (f' · {after_first / decode_s:.0f} tok/s' if after_first and decode_s > 0 else ''))]
    if passes:
        rows.append(('speculativo', f'{passes} passaggi · {m["accepted_drafts"]} token da bozze · '
                                    f'{after_first / passes:.2f} token per passaggio'))
    rows.append(('memoria', f'{m["peak_rss_bytes"] / 1e6:.0f} MB'))
    return '\n'.join(paint('2', f'  {label:<12} {value}') for label, value in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, default=ROOT / 'build/qwen')
    p.add_argument('--model', type=Path, help='tokenizer directory (default: next to the binary, else data/models/qwen2.5-0.5b-instruct)')
    p.add_argument('--prompt', help='prompt, otherwise read stdin')
    p.add_argument('--chat', action='store_true', help='interactive conversation; empty line or Ctrl-D exits')
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--effort', help='reasoning_effort for templates that take it (Inkling: none, low, medium, high)')
    p.add_argument('--show-reasoning', action='store_true', help='write reasoning to stderr even when redirected')
    p.add_argument('--raw', action='store_true', help='no chat template')
    p.add_argument('--greedy', action='store_true', help='always pick the most likely token')
    p.add_argument('--temperature', type=float)
    p.add_argument('--top-k', type=int)
    p.add_argument('--top-p', type=float)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--metrics', action='store_true')
    args = p.parse_args()
    folder = args.model or (args.binary.parent if (args.binary.parent / 'tokenizer.json').is_file() else ROOT / 'data/models/qwen2.5-0.5b-instruct')
    try:
        spec = read_text_spec(folder)
    except (OSError, ValueError) as error:
        p.error(f'{folder}: {error}')
    binary = args.binary.resolve()
    context = spec.context
    if context is None:
        try:
            info = subprocess.run([binary, 'info'], capture_output=True, text=True, check=True)
            context = json.loads(info.stdout)['context_limit']
            if type(context) is not int or context < 1:
                raise ValueError('context_limit must be a positive integer')
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as error:
            p.error(f'cannot determine the context length from {binary.name} info ({error})')
    manifest = args.binary.parent / 'report.json'
    if manifest.is_file():
        expected = json.loads(manifest.read_text()).get('metadata_sha256')
        if expected and hashes([folder / name for name in expected]) != expected:
            p.error('model metadata or tokenizer does not match the compiled binary')
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    render = None if args.raw else template(folder, args.effort)
    options = sampling(folder, args)
    engine = Engine(binary, options)

    def reply(messages_or_text):
        text = messages_or_text if render is None else render(messages_or_text)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        budget = min(args.max_tokens, context - len(ids))
        if not ids or max(ids) >= spec.vocab or budget < 1:
            p.error('a nonempty prompt, matching vocabulary and free context are required')
        if args.chat:
            print('\n' + paint('1;32', 'modello ›', sys.stdout), end=' ', flush=True)
        result = engine.stream(ids, budget, tokenizer, sys.stdout, stop_ids=spec.stop_ids,
                               show_reasoning=args.show_reasoning or sys.stderr.isatty())
        print(flush=True)
        if args.metrics:
            print('\n' + report(result.tokens, result.metrics), file=sys.stderr)
        answer = tokenizer.decode(result.answer, skip_special_tokens=True)
        return answer, None if answer.strip() else no_visible_answer(result, budget, spec.stop_ids)

    try:
        if not args.chat:
            prompt = args.prompt if args.prompt is not None else sys.stdin.read()
            if not prompt.strip():
                p.error('empty prompt')
            _, reason = reply(prompt if render is None else [{'role': 'user', 'content': prompt}])
            if reason:
                p.exit(1, reason + '\n')
            return
        if render is None:
            p.error('--chat needs the chat template')
        print(f'{args.binary.name}: chat con {args.binary.stat().st_size / 1e6:.0f} MB di binario. '
              'Riga vuota o Ctrl-D per uscire, /reset per ricominciare.', file=sys.stderr)
        messages = []
        while True:
            try:
                line = input('\n' + paint('1;36', 'tu ›', sys.stdout) + ' ')
            except EOFError:
                break
            if not line.strip():
                break
            if line.strip() == '/reset':
                messages = []
                continue
            turn = [*messages, {'role': 'user', 'content': line}]
            text, reason = reply(turn)
            if reason:
                print(reason, file=sys.stderr)
            else:
                messages = [*turn, {'role': 'assistant', 'content': text}]
    finally:
        engine.close()


if __name__ == '__main__':
    main()
