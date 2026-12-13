"""Reserved for Phase VIII. No code execution path."""

REASON = "HumanEval+ requires isolated EvalPlus execution, disabled (data release v0.1.10)"


def evaluate(*args, **kwargs):
    raise NotImplementedError(REASON)
