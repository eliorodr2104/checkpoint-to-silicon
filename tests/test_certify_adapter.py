from io import StringIO
from types import SimpleNamespace as NS
from unittest.mock import Mock

from test_certify_identity import Fixture

from tools.certify.identity import HERE, identity, read
from tools.certify.lm_eval_adapter import C2SiLM, renderer, score
from tools.certify.statistics import summarize
from tools.measurement.transport import Session


class Fake:
    def __init__(self):
        self.stdin = StringIO()
        self.stdout = StringIO(
            'TOKEN 52\nTOKEN 50\nTOKEN 65\nTOKEN 66\nTOKEN 90\nMETRICS {"prompt_tokens":2}\n'
        )


class Tokenizer:
    def encode(self, text, **kw):
        return NS(ids=list(text.encode()))

    def decode(self, tokens, **kw):
        return bytes(tokens).decode()


class TestAdapter(Fixture):
    def setUp(self):
        super().setUp()
        self.fake = Fake()
        self.session = Session("fake", clock=iter(range(100)).__next__, start=lambda *a, **k: self.fake)
        self.plan = {
            "seed": 1729,
            "profile": {"prompt": {"format": "raw"}, "generation": {}},
            "samples": {"gsm8k": {"seed": 1729, "population": 12, "items": [1]}},
        }
        self.lm = C2SiLM(
            self.plan,
            "gsm8k",
            self.session,
            Tokenizer(),
            {"vocab_size": 256, "context_limit": 514, "stop_ids": []},
            self.root,
        )

    def test_wire(self):
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.lm.answer("abc", {})
        self.assertEqual(self.fake.stdin.getvalue(), "")
        for _ in range(2):
            self.assertEqual(self.lm.answer("ab", {"until": ["AB"]}), "42")
        self.assertEqual(self.fake.stdin.getvalue(), "generate 512\n2 97 98\n")
        row = read(self.root / (self.lm.responses[0]["request_sha256"] + ".json"))
        self.assertEqual((row["generated_tokens_raw"], row["generated_tokens_scored"]), (5, 2))
        self.assertLess(row["native"]["token_ns"][0], row["native"]["finished_ns"])

    def test_upstream_filters_and_resume(self):
        doc = {"question": "ab"}
        task = Mock(eval_docs=[doc])
        request = NS(
            doc_id=0, repeats=1, request_type="generate_until", args=("ab", {"until": "AB"}), resps=[]
        )
        task.instances = [request]
        task.apply_filters.side_effect = lambda: setattr(
            request, "filtered_resps", {"strict-match": "[invalid]", "flexible-extract": request.resps[0]}
        )
        task.process_results.side_effect = lambda d, outputs: {"exact_match": outputs == ["42"]}

        def run():
            request.resps.clear()
            items = score(self.lm, task, [{"id": identity(doc), "index": 0}], self.root)
            return summarize(self.plan, "gsm8k", items)

        first = run()
        self.assertEqual(run(), first)
        self.assertEqual(first["metrics"]["exact_match,strict-match"]["correct"], 0)
        self.assertEqual(first["metrics"]["exact_match,flexible-extract"]["correct"], 1)

    def test_typed_chat(self):
        self.lm.plan["profile"] = read(HERE / "profiles/Qwen4-Mixed-16G.json")
        self.lm.prompt = self.lm.plan["profile"]["prompt"]
        self.lm.renderer = renderer(self.plan)
        text = self.lm.apply_chat_template([{"role": "user", "content": "hi"}])
        self.assertEqual(
            text,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        )
