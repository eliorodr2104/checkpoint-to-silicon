"""Resolve the same local codec for a checkpoint directory or a saved executable bundle."""

import json

from tools.model_spec import checkpoint_codec, hashes

CODEC_FILES = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
CHECKPOINT_FILES = ('config.json', 'generation_config.json')
FILES = (*CHECKPOINT_FILES, *CODEC_FILES)


def select(folder, binary):
    prefix = f'{binary.name}.'
    if (folder / f'{prefix}config.json').is_file():
        return {name: folder / f'{prefix}{name}' for name in FILES}, True
    codec, _ = checkpoint_codec(folder)
    return {**{name: folder / name for name in CHECKPOINT_FILES}, **{name: codec / name for name in CODEC_FILES}}, False


def verify(folder, binary, files, *, prefixed, declared):
    if not (prefixed or declared):
        # Preserve the normalized legacy bundle check.
        legacy_report = binary.parent / 'report.json'
        if legacy_report.is_file():
            record = json.loads(legacy_report.read_text())
            expected = record.get('metadata_sha256') if isinstance(record, dict) else None
            if expected and hashes([files.get(name, folder / name) for name in expected]) != expected:
                raise ValueError('model metadata or tokenizer does not match the compiled binary')
        return
    reports = (binary.parent / f'{binary.name}.json', folder / f'{binary.name}.json',
               folder / 'report.json', binary.parent / 'report.json')
    report_file = next((path for path in reports if path.is_file()), None)
    if report_file is None:
        if prefixed:
            raise ValueError('saved codec bundle needs its compile report')
        return
    report = json.loads(report_file.read_text())
    if not isinstance(report, dict):
        raise ValueError('compile report must contain a metadata object')
    expected = report.get('sha256') or report.get('metadata_sha256', {})
    required = ('config.json', 'tokenizer.json', 'tokenizer_config.json') if declared else ('config.json', 'tokenizer.json')
    if not isinstance(expected, dict) or any(name not in expected for name in required):
        raise ValueError('compile report lacks the saved codec fingerprints')
    for name in FILES:
        path = files[name]
        if name in expected:
            if not path.is_file() or hashes([path]) != {path.name: expected[name]}:
                raise ValueError(f'{name} does not match the compiled binary')
        elif path.exists():
            raise ValueError(f'{name} is present but absent from the compile report')
