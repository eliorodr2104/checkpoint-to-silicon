#!/usr/bin/env python3
"""Exercise the C PLE preview codec without a checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def bf16(values):
    return b''.join(struct.pack('<f', value)[2:] for value in values)


def write_plan(directory, format_, name, width, group, levels=None):
    plan = {'format': 'c2si-ple-codec-v1', 'codec': name, 'row_values': width, 'group_values': group}
    if levels is not None:
        plan.update(levels=levels, training_sha256=hashlib.sha256(b'synthetic exact vectors').hexdigest())
    raw = json.dumps(plan, sort_keys=True).encode()
    path = directory / (format_ + '.json')
    path.write_bytes(raw)
    return [str(path), hashlib.sha256(raw).hexdigest(), str(width)]


def call(binary, mode, plan, data, error=None):
    ran = subprocess.run([binary, mode, *plan], input=data, capture_output=True, timeout=5)
    if error is not None:
        assert ran.returncode == 1 and error.encode() in ran.stderr, (ran.returncode, ran.stderr)
    else:
        assert ran.returncode == 0, ran.stderr
    return ran.stdout


def check(binary, directory):
    cubic = [-11, -7, -3, -1, 0, 2, 5, 11]
    q3 = write_plan(directory, 'three', 'codebook3', 5, 5, cubic)
    three = [-11., -3., 0., 2., 11.]
    code3 = (2 << 3 | 4 << 6 | 5 << 9 | 7 << 12).to_bytes(2, 'little')
    q3_row = struct.pack('<e', 1.) + code3
    q3_float = struct.pack('<5f', *three)
    assert call(binary, 'encode', q3, bf16(three)) == q3_row + q3_float
    assert call(binary, 'decode', q3, q3_row) == q3_float
    assert call(binary, 'encode', q3, bf16([0., -0., 0., -0., 0.])) == bytes(4 + 20)
    call(binary, 'decode', q3, q3_row[:-1] + bytes([q3_row[-1] | 0x80]), 'invalid packed row')
    call(binary, 'decode', q3, b'\x00\x80' + code3, 'invalid packed row')
    call(binary, 'decode', q3, b'\x00\x00' + code3, 'invalid packed row')

    wider = [-127, -89, -68, -36, -15, -9, -3, -1, 0, 2, 7, 10, 26, 38, 61, 103]
    q4 = write_plan(directory, 'four', 'codebook4', 16, 16, wider)
    q4_row = struct.pack('<e', 1.) + bytes(i | (i + 1) << 4 for i in range(0, 16, 2))
    q4_float = struct.pack('<16f', *wider)
    assert call(binary, 'encode', q4, bf16(wider)) == q4_row + q4_float
    assert call(binary, 'decode', q4, q4_row) == q4_float
    call(binary, 'encode', q4, bf16(wider)[:-1], 'incomplete fixture row')
    call(binary, 'encode', q4, bf16([float('inf')] * 16), 'invalid BF16 row')

    tern = write_plan(directory, 'ternary', 'ternary', 10, 5)
    values = [-16, 0, 1, 1, 1, 7, -7, 0, 0, 0]
    encoded = struct.pack('<2eBB', 16., 7., 2, 7)
    decoded = struct.pack('<10f', -16, 0, 0, 0, 0, 7, -7, 0, 0, 0)
    assert call(binary, 'encode', tern, bf16(values)) == encoded + decoded
    call(binary, 'decode', tern, encoded[:-1] + b'\xf3', 'invalid packed row')
    single = write_plan(directory, 'ternary-partial', 'ternary', 3, 3)
    assert call(binary, 'encode', single, bf16([-2**-25, 0., 2**-25])) == bytes(3 + 12)
    call(binary, 'decode', single, struct.pack('<eB', 1., 27), 'invalid packed row')

    bad_plan = write_plan(directory, 'levels-merged', 'codebook3', 5, 5, [-11, -7, -3, -1, 0, 2, 5, 5])
    call(binary, 'encode', bad_plan, b'', 'sorted levels')
    call(binary, 'encode', [q3[0], q3[1], '6'], b'', 'row geometry')
    call(binary, 'encode', [q3[0], '0' * 64, q3[2]], b'', 'SHA-256 mismatch')
    oversize = directory / 'oversize.json'
    oversize.write_bytes(b' ' * 4096)
    call(binary, 'encode', [str(oversize), '0' * 64, '5'], b'', 'small regular plan')
    print('PLE codec: 3-bit, 4-bit and ternary bytes and FP32 output verified; malformed plans and rows rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--scratch', type=Path, default=Path('build'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix='cmp-ple.') as work:
        check(args.binary.resolve(), Path(work))


if __name__ == '__main__':
    main()
