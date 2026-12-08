import json
from pathlib import Path
import tempfile
import unittest

from tools.stage_qwen4_tokenizer import CODEC_DIRECTORY, DECLARATION, complete_codec, publish


PRETOKENIZER = {"pretokenizers": [{"pattern": {"Regex": "fixture"}}, {"add_prefix_space": False, "use_regex": False}]}
OPTIONS = {"normalized": False, "lstrip": False, "rstrip": False, "single_word": False, "special": True}
CUSTOM = {"content": "<end>", **OPTIONS}
VENDOR = {"tokenizer_class": "Qwen4Tokenizer", "pretokenize_regex": "fixture", "added_tokens_decoder": {"3": CUSTOM}}
COMPAT = {"normalizer": None, "pre_tokenizer": PRETOKENIZER, "added_tokens": [{"id": 3, **CUSTOM}],
          "model": {"type": "BPE", "ignore_merges": True, "vocab": {"A": 0, "Ġ": 1, "ĠA": 2}}}
RANKS = b"QQ== 0\nIA== 1\nIEE= 2\n"


class StageTokenizerTests(unittest.TestCase):
    def test_completes_reserved_ids_and_preserves_ordinary_vocab(self):
        codec = complete_codec(COMPAT, RANKS, VENDOR, 5, 3)
        self.assertEqual(codec["model"], COMPAT["model"])
        self.assertEqual(codec["added_tokens"], [{"id": 3, **CUSTOM},
                                                {"id": 4, "content": "<|reserved_token_4|>", **OPTIONS}])
        self.assertEqual(len(COMPAT["added_tokens"]), 1)

    def test_rejects_mismatched_byte_mapping(self):
        with self.assertRaisesRegex(ValueError, "ordinary IDs"):
            complete_codec(COMPAT, RANKS.replace(b"IEE=", b"IEI="), VENDOR, 5, 3)

    def test_stage_twice_and_preserve_existing_files(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            checkpoint = Path(temporary)
            vendor = checkpoint / "tokenizer_config.json"
            vendor.write_text("vendor data")
            config = {"c2si_chat_protocol": "qwen4-text-v1"}
            publish(checkpoint, COMPAT, config)
            self.assertEqual(json.loads((checkpoint / "tokenizer-source.json").read_bytes()), DECLARATION)
            staged = checkpoint / CODEC_DIRECTORY / "tokenizer_config.json"
            inode = staged.stat().st_ino
            publish(checkpoint, COMPAT, config)
            self.assertEqual(staged.stat().st_ino, inode)
            self.assertEqual(vendor.read_text(), "vendor data")
            with self.assertRaisesRegex(ValueError, "existing file differs"):
                publish(checkpoint, COMPAT, {"c2si_chat_protocol": "different"})
            self.assertEqual(json.loads(staged.read_bytes()), config)

    def test_conflicting_declaration_is_checked_before_publication(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            checkpoint = Path(temporary)
            declaration = checkpoint / "tokenizer-source.json"
            declaration.write_text("{}")
            with self.assertRaisesRegex(ValueError, "existing file differs"):
                publish(checkpoint, COMPAT, {})
            self.assertFalse((checkpoint / CODEC_DIRECTORY).exists())


if __name__ == "__main__":
    unittest.main()
