"""Encode ordinary and control segments with the same BPE as the compiler."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Segment:
    text: str
    control: bool


def encode(tokenizer_json, segments):
    compiler = ROOT / 'build/c2si'
    executable = str(compiler) if compiler.is_file() else shutil.which('c2si')
    if not executable:
        raise ValueError('segment input requires c2si tokenize')
    request = json.dumps([asdict(segment) for segment in segments], ensure_ascii=False)
    result = subprocess.run([executable, 'tokenize', tokenizer_json, '--segments', '-'],
                            input=request, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or 'segment tokenization failed')
    words = result.stdout.split()
    if not words or any(not word.isascii() or not word.isdecimal() for word in words):
        raise ValueError('c2si tokenize returned malformed token IDs')
    count, *ids = map(int, words)
    if count != len(ids):
        raise ValueError('c2si tokenize returned an invalid token count')
    return ids
