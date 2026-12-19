"""Verify every physical expert against its original lower, independently of the linker's schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from simulate_tiers import MixedSchedule, stored_expert_bytes, width_spec


def check(lower, profile, package):
    schedule = MixedSchedule(lower / "schedule.h")
    raw = profile.read_bytes()
    report = json.loads((package / "model.json").read_text())
    assert report["expert_order_sha256"] == hashlib.sha256(raw).hexdigest()
    magic, layers, experts = struct.unpack_from("<8sII", raw)
    assert magic == b"C2SIORD1" and (layers, experts) == (len(schedule.widths), schedule.experts)
    order = list(struct.iter_unpack("<III", raw[16:]))
    assert len(order) == layers * experts
    for layer in range(layers):
        assert sorted(e for e, _, _ in order[layer*experts:(layer+1)*experts]) == list(range(experts))
    original = lower / "weights.bin.experts"
    candidate = package / "model.experts"
    assert original.stat().st_size == candidate.stat().st_size == schedule.file_bytes
    total = moved = checked = 0
    with original.open("rb") as src, candidate.open("rb") as dst:
        for first in range(0, experts, 8):
            for layer in range(layers):
                for rank in range(first, min(experts, first + 8)):
                    e, _, bits = order[layer*experts + rank]
                    offset, expected, span = schedule.table[layer*experts + e]
                    assert bits == expected
                    if not bits:
                        continue
                    size = stored_expert_bytes(width_spec(bits), *schedule.shape)
                    assert 0 < size <= span
                    src.seek(offset)
                    dst.seek(total)
                    data = dst.read(size)
                    assert len(data) == size and data == src.read(size), (layer, e, offset, total)
                    moved += offset != total
                    checked += 1
                    total += span
    assert total == schedule.data_bytes and moved
    print(f"{checked} expert matrices verified, {moved} changed offset, {total} bytes including padding")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lower", "profile", "package"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
