#!/usr/bin/env python3
"""Check how link resolves targets with no checkpoint or native build."""

import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    c2si = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="link-target-", dir=c2si.parent) as temp:
        root = Path(temp)
        schedule, weights, output = (root / name for name in ("schedule.h", "weights.bin", "out"))
        forward = root / "forward.h"
        schedule.write_text("#define MODEL_RUN 1\n#define TUNE_THREADS 3\n")
        forward.write_text("/* retained driver */\n")
        weights.write_bytes(b"payload")
        retained = {path: path.read_bytes() for path in (schedule, forward, weights)}
        clang_log = root / "clang.json"
        xcrun = root / "xcrun"
        info_script = "#!/bin/sh\nprintf '%s\\n' '{\"weights_bytes\":7}'\n"
        xcrun.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "assert args[0] == 'clang'\n"
            "include = Path(args[args.index('-I') + 1])\n"
            "output = Path(args[args.index('-o') + 1])\n"
            "record = dict(argv=args, schedule=(include / 'schedule.h').read_text(), "
            "forward=(include / 'forward.h').read_text(), target=os.environ.get('MACOSX_DEPLOYMENT_TARGET'))\n"
            "Path(os.environ['TEST_CLANG_LOG']).write_text(json.dumps(record))\n"
            f"output.write_text({info_script!r})\n"
            "output.chmod(0o755)\n"
        )
        xcrun.chmod(0o755)
        env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", TEST_CLANG_LOG=str(clang_log), MODELC_TMPDIR=temp,
                   MODELC_METAL_HYBRID="0")

        env.pop("MACOSX_DEPLOYMENT_TARGET", None)

        def link(extra, expected=None, error=None):
            clang_log.unlink(missing_ok=True)
            result = subprocess.run([c2si, "link", schedule, weights, output, *extra], env=env,
                                    capture_output=True, text=True, timeout=10)
            if error is not None:
                assert result.returncode and error in result.stderr and not clang_log.exists(), result
                return
            assert result.returncode == 0, result.stderr
            record = json.loads(clang_log.read_text())
            assert [arg for arg in record["argv"] if arg.startswith("-mcpu=")] == [f"-mcpu={expected}"]
            assert record["target"] == env.get("MACOSX_DEPLOYMENT_TARGET", "14.4")
            assert record["schedule"].encode() == retained[schedule] and record["forward"].encode() == retained[forward]

        link([], expected="native")
        env["MACOSX_DEPLOYMENT_TARGET"] = "15.0"
        link([], expected="native")
        del env["MACOSX_DEPLOYMENT_TARGET"]
        link(["--target", "m4"], expected="apple-m4")
        brand = ctypes.create_string_buffer(96)
        length = ctypes.c_size_t(len(brand))
        assert not ctypes.CDLL(None).sysctlbyname(b"machdep.cpu.brand_string", brand, ctypes.byref(length), None, 0)
        generation = int(re.match(rb"Apple M(\d+)", brand.value)[1])
        link(["--target", "host"], expected=f"apple-m{min(4, generation)}")
        profile = root / "saved.json"
        profile.write_text('{"name":"saved","cpu":"apple-m2","i8mm":true}\n')
        link(["--target", profile], expected="apple-m2")
        profile.write_text('{"name":"saved","cpu":"apple-m2","i8mm":false}\n')
        link(["--target", profile], error="the runtime needs FEAT_I8MM")
        link(["--target", "unknown-target"], error="not host, m2, m3, m4 or a profile file")
        link(["--target"], error="c2si link")
        assert all(path.read_bytes() == data for path, data in retained.items())
    print("link target: native default, named, host and saved targets, invalid options and retained payload")


if __name__ == "__main__":
    main()
