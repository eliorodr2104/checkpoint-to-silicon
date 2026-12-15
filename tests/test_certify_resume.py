from unittest.mock import Mock, patch

from test_certify_identity import Fixture

from tools.certify import evidence
from tools.certify.plan import make_plan
from tools.measurement import guard


class Recovery(Fixture):
    def test_guard(self):
        s = {"limit": 99, "sched": None, "lowpower": 0, "cpus": 8, "swap": 0, "pressure": 1, "power": "AC"}
        with (
            patch.object(guard, "snapshot", side_effect=[s, dict(s, limit=100)]),
            patch.object(guard.time, "sleep") as sleep,
        ):
            guard.calm(False)
            sleep.assert_called_once()
        reasons = guard.noise(s, [dict(s, swap=301)])
        self.assertIn("swap growth", reasons)
        self.assertIn("unknown telemetry", reasons)
        p = Mock(pid=99999)
        p.poll.return_value = None
        with (
            patch.object(guard.subprocess, "Popen", return_value=p),
            patch.object(guard, "usage", return_value=(guard.LIMIT, None)),
            patch.object(guard, "power", return_value="AC Power"),
            patch.object(guard.os, "killpg") as kill,
        ):
            with self.assertRaises(guard.Safety):
                guard.supervise([], {}, None, {})
            kill.assert_called_once()

    def test_resume(self):
        out = self.root / "out"
        a = Mock(command="run", out=out)

        def execute(out, task, plan, stats):
            if task == "gsm8k":
                raise KeyboardInterrupt
            evidence.atomic(out / "private" / task / "result.json", {})
            return "COMPLETE"

        def available(o):
            return dict(make_plan(o), unavailable={})

        with (
            patch("tools.certify.verify.protected"),
            patch.object(evidence, "execute", execute),
            self.assertRaises(KeyboardInterrupt),
        ):
            evidence.run(a, self.o, available)
        _, state = evidence.restore(out, available)
        self.assertIn("numerical", state["complete"])
        self.assertEqual("INTERRUPTED", state["tasks"]["gsm8k"])
        self.model.write_text("substituted")
        with self.assertRaises(ValueError):
            evidence.restore(out, available)
