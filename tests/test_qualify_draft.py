import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.qualify_draft import parse_turns


class DraftSession(unittest.TestCase):
    def events(self, **fields):
        native = dict(prompt_tokens=5, reused_tokens=0, memory_budget_bytes=600, peak_rss_bytes=500,
                      decode_ms=20, accepted_drafts=1, mtp_proposed=4, mtp_proposal_ms=1, mtp_weight_bytes=40)
        native.update(fields)
        return [(0, "TOKEN 17"), (1, "TOKEN 11"), (2, "TOKEN 18"), (3, "METRICS "+json.dumps(native))]

    def test_count_output_tokens_across_distinct_server_turns(self):
        events = self.events() + self.events(prompt_tokens=8, accepted_drafts=0, mtp_proposed=0)
        rows = parse_turns(events, [5, 8], 3, 600, True)
        self.assertEqual([r["ids"] for r in rows], [[17, 11, 18]] * 2)
        self.assertEqual(rows[0]["decode_tok_s"], 100)

    def test_reject_silent_fallback_or_incomplete_turn(self):
        with self.assertRaisesRegex(ValueError, "without a DSpark proposal"):
            parse_turns(self.events(accepted_drafts=0, mtp_proposed=0), [5], 3, 600, True)
        with self.assertRaisesRegex(ValueError, "missing turn"):
            parse_turns(self.events(), [5, 8], 3, 600, True)
        with self.assertRaisesRegex(ValueError, "drafts in baseline"):
            parse_turns(self.events(), [5], 3, 600, False)
        with self.assertRaisesRegex(ValueError, "peak RSS"):
            parse_turns(self.events(peak_rss_bytes=601), [5], 3, 600, True)


if __name__ == "__main__":
    unittest.main()
