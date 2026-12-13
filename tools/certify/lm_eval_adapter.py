"""Generation-only adapter. Task prompts, filters and correctness belong to lm-eval."""

import json
import os
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from tools.measurement import guard
from tools.measurement.transport import Session

from . import datasets, statistics
from .evidence import atomic
from .identity import digest, identity, read, require
from .native import check_info

CAPS = {"gsm8k": 512, "ifeval": 1280, "mmlu_pro": 2048}


class C2SiLM:
    def __init__(self, plan, task, session, tokenizer, info, journal, renderer=None):
        super().__init__()
        self.plan, self.task, self.session, self.tokenizer = plan, task, session, tokenizer
        self.info, self.journal, self.renderer = info, journal, renderer
        self.prompt = plan["profile"]["prompt"]
        self.segments = {}
        self.responses = []
        self.pin = identity(plan)

    def apply_chat_template(self, chat_history, add_generation_prompt=True, **kwargs):
        require(add_generation_prompt and self.renderer, "unsupported prompt format")
        messages = list(chat_history)
        if self.prompt["system_prompt"] is not None:
            messages.insert(0, {"role": "system", "content": self.prompt["system_prompt"]})
        rendered = self.renderer(messages)
        if isinstance(rendered, str):
            return rendered
        text = "".join(s.text for s in rendered)
        segments = [asdict(s) for s in rendered]
        require(self.segments.setdefault(text, segments) == segments, "ambiguous control boundaries")
        return text

    def encode(self, text):
        if self.prompt.get("template_source") == "native_segments":
            o = self.plan["options"]
            data = subprocess.check_output(
                [o["c2si"], "tokenize", o["model"] + ".tokenizer.json", "--segments", "-"],
                input=json.dumps(self.segments[text]).encode(),
            )
            n, *ids = map(int, data.split())
            require(len(ids) == n, "invalid segment tokens")
            return ids
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate_until(self, requests, **kwargs):
        return [self.answer(*request.args) for request in requests]

    def answer(self, text, settings):
        require(not settings.get("do_sample") and not settings.get("temperature"), "only greedy generation")
        ids = self.encode(text)
        cap = CAPS[self.task]
        require(ids and min(ids) >= 0 and max(ids) < self.info["vocab_size"], "unsupported token ID")
        require(len(ids) + cap <= self.info["context_limit"], "context overflow, no truncation")
        stops = settings.get("until") or []
        if isinstance(stops, str):
            stops = [stops]
        spec = {
            "plan_sha256": self.pin,
            "task": self.task,
            "cap": cap,
            "settings": settings,
            "prompt_sha256": digest(text.encode()),
            "tokens_sha256": identity(ids),
        }
        key = identity(spec)
        path = self.journal / (key + ".json")
        if path.exists():
            row = read(path)
            require(identity({k: row[k] for k in spec}) == key, "request cache identity mismatch")
            require(
                row["request_sha256"] == key
                and row["output_sha256"] == digest(row["answer"].encode())
                and row["plan_sha256"] == self.pin,
                "corrupt cached response",
            )
        else:
            native = self.session.request(ids, cap)
            tokens = native["tokens"]
            require(all(0 <= i < self.info["vocab_size"] for i in tokens), "invalid output token")
            raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
            end = self.prompt.get("thinking_end")
            if end and not self.prompt["preserve_thinking"]:
                require(end in raw, "unterminated thinking")
                raw = raw.split(end, 1)[1]
            answer = raw[: min([raw.index(s) for s in stops if s and s in raw] + [len(raw)])]
            scored = self.tokenizer.encode(answer, add_special_tokens=False).ids
            row = dict(
                **spec,
                request_sha256=key,
                answer=answer,
                output_sha256=digest(answer.encode()),
                generated_tokens_raw=len(tokens),
                generated_tokens_scored=len(scored),
                prompt_tokens=len(ids),
                native=native,
                finish_reason="text_stop"
                if answer != raw
                else "eos"
                if tokens[-1] in self.info["stop_ids"]
                else "limit",
            )
            # Keep raw Unicode and floats intact for exact replay into upstream filters.
            atomic(path, json.dumps(row, allow_nan=False).encode())
        # Native token traces stay on disk, even during the largest subject.
        self.responses.append({k: v for k, v in row.items() if k not in ("native", "answer")})
        return row["answer"]

    def loglikelihood(self, requests):
        raise NotImplementedError("likelihood semantics unqualified")

    loglikelihood_rolling = loglikelihood


def renderer(plan):
    prompt = plan["profile"]["prompt"]
    if prompt["format"] == "raw":
        return None
    if prompt["template_source"] == "native_segments":
        from frontend.chat import qwen4

        require(prompt["protocol"] == qwen4.PROFILE, "unknown native protocol")
        return lambda messages: qwen4.render(messages, prompt["reasoning_effort"])
    from frontend.chat.template import template_files

    model = plan["options"]["model"]
    return template_files(
        Path(model + ".tokenizer_config.json"),
        Path(model + ".chat_template.jinja"),
        prompt["reasoning_effort"],
    )


def score(lm, task, selected, where):
    """Call upstream task APIs on an explicit sequence, preserving original doc IDs."""
    seed = lm.plan["seed"]
    task.set_fewshot_seed(seed)
    docs = task.eval_docs
    chosen = [(s["index"], docs[s["index"]]) for s in selected]
    require(
        all(identity(doc) == s["id"] for (_, doc), s in zip(chosen, selected)), "dataset projection mismatch"
    )
    from contextlib import ExitStack

    demonstrations = []
    sampler = getattr(task, "sampler", None)
    with ExitStack() as stack:
        stack.enter_context(patch.object(task, "doc_iterator", lambda *args, **kw: iter(chosen)))
        if sampler is not None and hasattr(sampler, "sample"):
            original = sampler.sample

            def tracked(*a, **kw):
                result = original(*a, **kw)
                demonstrations.append([identity(d) for d in result])
                return result

            stack.enter_context(patch.object(sampler, "sample", tracked))
        task.build_all_requests(
            limit=None,
            rank=0,
            world_size=1,
            apply_chat_template=lm.renderer is not None,
            chat_template=lm.apply_chat_template,
            tokenizer_name=lm.pin,
        )
    requests = list(task.instances)
    require(
        [r.doc_id for r in requests] == [i for i, _ in chosen]
        and all(r.request_type == "generate_until" and r.repeats == 1 for r in requests),
        "expected one generation per selected document",
    )
    lm.responses = []
    for request, answer in zip(requests, lm.generate_until(requests)):
        request.resps.append(answer)
    task.apply_filters()
    rows = []
    for s, req, response, (_, doc) in zip(selected, requests, lm.responses, chosen):
        metrics, missing = {}, []
        for filt, value in req.filtered_resps.items():
            if value in ("[invalid]", ""):
                missing.append(filt)
            for k, v in task.process_results(doc, [value]).items():
                values = v if isinstance(v, (list, tuple)) else [v]
                require(all(x in (0, 1) for x in values), "nonbinary harness metric")
                metrics[f"{k},{filt}"] = [int(x) for x in v] if isinstance(v, (list, tuple)) else int(v)
        demos = demonstrations[len(rows)] if len(demonstrations) == len(chosen) else []
        row = dict(
            **s,
            demonstrations=demos,
            metrics=metrics,
            unparsed=missing,
            **{
                k: response[k]
                for k in (
                    "plan_sha256",
                    "request_sha256",
                    "prompt_sha256",
                    "output_sha256",
                    "settings",
                    "generated_tokens_raw",
                    "generated_tokens_scored",
                )
            },
        )
        atomic(where / "items" / (s["id"] + ".json"), row)
        rows.append(row)
    lm.segments.clear()
    return rows


def evaluate(plan, name, where, attempt):
    datasets.offline()
    root = Path(plan["options"]["cache"])
    os.environ["NLTK_DATA"] = str(root / "nltk")
    if name == "ifeval":
        import nltk
        from langdetect import DetectorFactory

        DetectorFactory.seed = plan["seed"]
        nltk.data.path[:] = [os.environ["NLTK_DATA"]]
        nltk.data.find("tokenizers/punkt_tab/english/")

        def cached(resource, **kwargs):
            require(resource == "punkt_tab", "unexpected NLTK resource")
            return True

        nltk.download = cached
    tasks = datasets.load(name, root)
    from lm_eval.api.model import LM
    from tokenizers import Tokenizer

    class HarnessLM(C2SiLM, LM):
        pass

    random.seed(plan["seed"])
    info = check_info(plan)
    atomic(attempt / "model-info.json", info)
    model = plan["options"]["model"]
    tokenizer = Tokenizer.from_file(model + ".tokenizer.json")
    selected = plan["samples"][name]["items"]
    memory = guard.usage(os.getpgrp(), os.getppid())
    os.environ["MODEL_MEMORY"] = guard.allowance(plan["budget_bytes"], max(memory[0], memory[1] or 0))
    atomic(attempt / "effective.json", {"memory": os.environ["MODEL_MEMORY"], "helpers": memory})
    rows = []
    with Session(model) as session:
        lm = HarnessLM(plan, name, session, tokenizer, info, where / "responses", renderer(plan))
        for key, task in sorted(tasks.items()):
            subset = [s for s in selected if s["task"] == key]
            if subset:
                rows.extend(score(lm, task, subset, where))
    require(len(rows) == len(selected), "missing required items")
    return statistics.summarize(plan, name, rows)
