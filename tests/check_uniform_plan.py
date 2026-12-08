#!/usr/bin/env python3
"""Check all uniform affine plans from the vendor-tiny headers, with no shard payload in the layout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def metadata_layout(fixture, layout):
    names = ("config.json", "generation_config.json", "model.safetensors.index.json")
    (layout / "headers").mkdir(parents=True)
    for name in names:
        shutil.copyfile(fixture / name, layout / name)
    index = json.loads((layout / names[-1]).read_bytes())["weight_map"]
    manifest = dict(schema=1, config_sha256=sha256((layout / names[0]).read_bytes()).hexdigest(),
                    index_sha256=sha256((layout / names[-1]).read_bytes()).hexdigest(),
                    generation_config_sha256=sha256((layout / names[1]).read_bytes()).hexdigest(), shards={})
    # The source data identity is synthetic. The decoder never opens these named files in this layout.
    for shard in sorted(set(index.values())):
        path = fixture / shard
        with path.open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            assert 0 < length < 256 * 1024
            header = stream.read(length)
            assert len(header) == length
        (layout / "headers" / (shard + ".json")).write_bytes(header)
        manifest["shards"][shard] = dict(file_bytes=path.stat().st_size, source_sha256="1"*64,
                                        header_sha256=sha256(header).hexdigest())
    sealed = json.dumps(manifest).encode()
    (layout / "shards.json").write_bytes(sealed)
    assert not list(layout.glob("*.safetensors"))
    return sha256(sealed).hexdigest()


def verify(compiler, fixture, scratch):
    layout = scratch / "layout"
    pin = metadata_layout(fixture, layout)
    expected = {"head", "embedding", *(f"{layer}.{matrix}" for layer in range(3) for matrix in ("qkv", "z", "a", "b", "o")),
                *("3." + matrix for matrix in ("q", "k", "v", "o")), *(f"{layer}.experts" for layer in range(4))}
    for width in (2, 3, 4):
        command = [compiler, "lower-stages", layout, pin, "--plan-uniform", str(width)]
        plan = json.loads(subprocess.check_output(command, timeout=20))
        assert plan["selection"] == "fixed_uniform" and plan["source_manifest_sha256"] == pin
        assert plan["bits"] == dict.fromkeys(expected, width)
        assert plan["width_counts"] == {str(width): len(expected)}
        assert plan["experts"] == [[width]*4 for _ in range(4)]
        assert plan["expert_width_counts"] == {str(n): 16 if n == width else 0 for n in (2, 3, 4)}
        assert "expert_projection_version" not in plan and "sensitivity_kl" not in plan
    for invalid in ("1", "5"):
        result = subprocess.run([compiler, "lower-stages", layout, pin, "--plan-uniform", invalid], capture_output=True, timeout=20)
        assert result.returncode == 2 and not result.stdout
    wrong = ("0" if pin[0] != "0" else "1") + pin[1:]
    result = subprocess.run([compiler, "lower-stages", layout, wrong, "--plan-uniform", "4"], capture_output=True, timeout=20)
    assert result.returncode == 1 and not result.stdout and b"does not match the pinned JSON" in result.stderr, result.stderr
    print(f"uniform plans 2/3/4: {len(expected)} matrix labels, 4 layers x 4 experts, bad widths and wrong source pin rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("vendor_tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="uniform-plan.") as temporary:
        verify(args.c2si.resolve(), args.vendor_tiny.resolve(), Path(temporary).resolve())
