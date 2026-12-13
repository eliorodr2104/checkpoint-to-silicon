"""Reference inventory. The detached gate validates the payload and readout mask."""
from pathlib import Path

from .identity import parse, read, record, require


def teacher(root, report):
    path = Path(root) / 'gate/teacher-v1.bin'
    meta = path.with_suffix('.json')
    receipt = read(meta)
    info = record(path)
    require(info['sha256'] == receipt['teacher_sha256'], 'teacher digest mismatch')
    with path.open('rb') as f:
        n = int.from_bytes(f.read(4), 'little')
        require(0 < n <= 1 << 20, 'invalid teacher header')
        h = parse(f.read(n))
    require(h['format'] == 'c2si-gate-teacher-v1', 'invalid teacher format')
    binding = report['gate_binding']
    hashes = report['sha256']
    expected = dict(checkpoint_sha256=hashes['checkpoint'], config_sha256=hashes['config.json'],
                    index_sha256=hashes.get('checkpoint_index') or '',
                    tokenizer_json_sha256=hashes['tokenizer.json'],
                    tokenizer_fingerprint_sha256=report.get('tokenizer', {}).get('fingerprint_sha256', ''),
                    vocabulary=report['vocabulary']['tokens'])
    for k in ('reference_top', 'prefill_rows', 'decode_rows', 'tokens_per_row', 'domain_mask', 'source_readout'):
        expected[k] = binding[k]
    for k, v in expected.items():
        require(h[k] == v, f'teacher mismatch {k}')
    require((h['reference_top'], h['prefill_rows'], h['decode_rows'], h['tokens_per_row']) == (16,64,16,512),
            'unsupported gate geometry')
    return dict(**info, header=h, receipt=record(meta))
