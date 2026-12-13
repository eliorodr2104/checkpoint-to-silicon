import subprocess
from unittest.mock import patch

from test_certify_identity import Fixture

from tools.certify.identity import parse
from tools.certify.plan import make_plan
from tools.certify.verify import keygen, protected, publish, verify


class Signing(Fixture):
    def setUp(self):
        super().setUp()
        self.keys = self.root / "keys"
        self.out = self.root / "out"
        self.public = self.out / "public"
        self.allowed = self.keys / "allowed_signers"
        keygen(self.keys)
        self.key = self.keys / "release"

    def test_permissions(self):
        self.key.chmod(0o644)
        with self.assertRaises(ValueError):
            protected(self.key)
        self.key.chmod(0o600)
        # Simulate the Git index response without ever staging a private key.
        with (
            patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"release\0")),
            self.assertRaisesRegex(ValueError, "tracked"),
        ):
            protected(self.key)

    def test_strict(self):
        for bad in ['{"x":1,"x":2}', "NaN", "1e999"]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_offline(self):
        plan = make_plan(dict(self.o, tier="quick"))
        private = self.out / "private"
        private.mkdir(parents=True)
        proof = private / "proof"
        proof.write_bytes(b"proof")
        state = {
            "complete": {},
            "tasks": {k: "FAILED" for k in plan["tasks"]},
            "started": "fixture",
            "attempts": [],
        }
        self.assertEqual(publish(self.out, plan, state, self.key), 3)
        verify(self.public, self.allowed, self.model, private)
        with self.assertRaises(ValueError):
            verify(self.public, self.allowed, revoked_keys=self.keys / "release.pub")
        other = self.root / "other"
        keygen(other)
        with self.assertRaises(ValueError):
            verify(self.public, other / "allowed_signers")
        proof.unlink()
        with self.assertRaisesRegex(ValueError, "proof"):
            verify(self.public, self.allowed, private=private)
        self.model.write_text("replacement")
        with self.assertRaisesRegex(ValueError, "package"):
            verify(self.public, self.allowed, self.model)
        for f in self.public.iterdir():
            data = f.read_bytes()
            f.write_bytes(b"!" + data[1:])
            with self.assertRaises(ValueError):
                verify(self.public, self.allowed)
            f.write_bytes(data)
        f = self.public / "report.md"
        f.rename(self.root / "md")
        f.symlink_to(self.root / "md")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            verify(self.public, self.allowed)
