"""One native line protocol session. stderr goes to the supervised worker log."""

import subprocess
import time

from tools.certify.identity import parse, require


class Session:
    def __init__(self, binary, env=None, clock=time.monotonic_ns, start=subprocess.Popen):
        self.clock = clock
        self.launch = clock()
        self.process = start(
            [binary, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True, bufsize=1
        )

    def request(self, ids, limit, mode="generate"):
        require(mode in ("generate", "bench") and ids and limit > 0, "invalid native request")
        line = f"{mode} {limit}\n{len(ids)} " + " ".join(map(str, ids)) + "\n"
        start = self.clock()
        self.process.stdin.write(line)
        self.process.stdin.flush()
        tokens, stamps = [], []
        for line in iter(self.process.stdout.readline, ""):
            stamp = self.clock()
            if line.startswith("TOKEN "):
                tokens.append(int(line[6:]))
                stamps.append(stamp)
                require(len(tokens) <= limit, "too many tokens")
            elif line.startswith("METRICS "):
                m = parse(line[8:])
                require(m["prompt_tokens"] == (limit if mode == "bench" else len(ids)), "prompt mismatch")
                require(mode == "bench" or tokens, "empty generation")
                return {
                    "tokens": tokens,
                    "metrics": m,
                    "submitted_ns": start,
                    "token_ns": stamps,
                    "finished_ns": stamp,
                }
            else:
                raise ValueError("invalid native response")
        raise ValueError("native server stopped before METRICS")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        p = self.process
        try:
            p.stdin.close()
            if kind:
                p.kill()
            code = p.wait(timeout=15)
            require(kind or code == 0, "native server failed")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdout.close()
