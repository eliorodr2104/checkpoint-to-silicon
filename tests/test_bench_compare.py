#!/usr/bin/env python3
"""Check request alignment and archived counters without a decoder or Ollama server."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import bench_compare as bench


class Tokenizer:
    @classmethod
    def from_file(cls, _):
        return cls()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, tokens, *, skip_special_tokens=True):
        return ''.join(chr(t) for t in tokens)


class BenchCompare(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.corpus = self.dir / 'input.txt'
        self.corpus.write_text('The prompt. Another prompt. These are mock token rows.')
        config = {'model_type': 'inkling2_loop', 'text_config': {'vocab_size': 256, 'model_max_length': 16, 'eos_token_id': 2}}
        (self.dir / 'config.json').write_text(json.dumps(config))
        (self.dir / 'tokenizer.json').write_text('{}')
        self.out = self.dir / 'report.json'
        self.calls = []
        self.backend_calls = []
        self.external_results = []
        self.digests = iter(('model-digest', 'model-digest'))

    def native(self, command, **options):
        if command[1] == 'info':
            return SimpleNamespace(stdout='{"context_limit":16}')
        request = [int(token) for token in options['input'].split()]
        self.assertEqual(request[0], len(request[1:]))
        self.calls.append((command, request, options['env']))
        if command[1] == 'bench':
            self.assertEqual((command[2], request[0]), ('4', 7))
            lines = []
            steps = 3
        else:
            self.assertEqual((command[1:], request[0]), (['generate', '3'], 4))
            self.assertEqual((options['env']['MODEL_DRAFT'], options['env']['MODEL_REUSE']), ('0', '0'))
            lines = [f'TOKEN {ord(c)}' for c in 'ABC']
            steps = 2
        metrics = {'prompt_tokens': 4, 'reused_tokens': 0, 'decode_steps': steps, 'accepted_drafts': 0, 'prefill_ms': 5,
                   'decode_ms': 2, 'peak_rss_bytes': 12345}
        return SimpleNamespace(stdout='\n'.join([*lines, 'METRICS ' + json.dumps(metrics)]))

    def external(self, host, payload=None, *, endpoint='/api/generate'):
        self.assertEqual(host, 'http://127.0.0.1:11434')
        if endpoint == '/api/tags':
            return {'models': [{'name': 'mock:latest', 'digest': next(self.digests), 'size': 100,
                                'details': {'quantization_level': 'Q4_K_M'}}]}
        self.assertTrue(payload['raw'])
        self.assertFalse(payload['stream'])
        self.assertEqual(payload['options']['num_ctx'], 16)
        if not payload['prompt']:
            return {}
        self.assertEqual(len(payload['prompt']), 4)
        self.assertEqual(payload['options']['num_predict'], 3)
        self.backend_calls.append(payload['prompt'])
        result = {'done': True, 'done_reason': 'length', 'prompt_eval_count': 4, 'eval_count': 3, 'response': 'XYZ',
                  'prompt_eval_duration': 5_000_000, 'eval_duration': 4_000_000, 'load_duration': 1_000_000}
        if self.external_results:
            result.update(self.external_results.pop(0))
        return result

    def cli(self, options, *, tokenizer=Tokenizer, binary='native=fake'):
        args = ['--binary', binary, '--model', str(self.dir), '--corpus', str(self.corpus),
                '--prompt', '4', '--decode', '3', '--rounds', '1', '--out', str(self.out), *options]
        with (patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=tokenizer)}),
              patch.object(bench.subprocess, 'run', side_effect=self.native),
              patch.object(bench, 'ollama', side_effect=self.external), patch.object(bench.time, 'sleep'),
              redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors):
            try:
                code = bench.main(args)
            except SystemExit as exc:
                code = exc.code
        report = json.loads(self.out.read_text()) if self.out.exists() else None
        return code, report, errors.getvalue()

    def test_declared_ordinary_codec_supplies_ids_and_fingerprint(self):
        codec = self.dir / 'codec'
        codec.mkdir()
        (codec / 'tokenizer.json').write_text('selected fixture')
        (self.dir / 'tokenizer-source.json').write_text(json.dumps({'version': 1, 'directory': 'codec', 'corpus': 'ordinary'}))
        with patch.object(bench, 'encode_segments', return_value=list(range(24))) as encode:
            code, report, _ = self.cli(['--ollama'])
        self.assertEqual(code, 0)
        encode.assert_called_once_with(codec / 'tokenizer.json', [bench.Segment(self.corpus.read_text(), False)])
        self.assertEqual(report['source']['metadata_sha256']['tokenizer.json'], bench.hashes([codec / 'tokenizer.json'])['tokenizer.json'])
        self.assertEqual(report['source']['corpus_encoding'], 'ordinary')

    def test_external_uses_greedy_and_excludes_short_output(self):
        self.external_results = [{}, {}, {'done_reason': 'stop', 'eval_count': 2}]
        code, report, _ = self.cli(['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16', '--rounds', '2'])
        self.assertEqual(code, 1)
        self.assertEqual(report['mode'], 'greedy')
        self.assertEqual(report['ollama_artifact']['digest'], 'model-digest')
        self.assertIn('tokenizer.json', report['source']['metadata_sha256'])
        self.assertEqual(self.backend_calls, [''.join(map(chr, req[1:])) for _, req, _ in self.calls])
        self.assertEqual(report['results']['native']['decode_tokens'], [2])
        self.assertEqual(report['results']['ollama cpu']['decode_tokens'], [3])
        self.assertFalse(report['trials'][1]['output_text_equal'])
        self.assertFalse(report['scope']['quality_matched'])
        bad = report['trials'][2]
        self.assertEqual(bad['samples']['ollama cpu']['output_tokens'], 2)
        self.assertEqual(bad['samples']['native']['memory']['peak_rss_bytes'], 12345)
        self.assertTrue(any('output count' in reason for reason in bad['excluded']))
        self.assertTrue(any('ended by stop' in reason for reason in bad['excluded']))

    def test_meter_brackets_request_and_retains_invalid_channels(self):
        meter = self.dir / 'meter'
        meter.write_text(f'#!{sys.executable}\nimport sys\n'
                         'assert sys.argv[1:] == ["--json", "--wait"]\nprint("ready", flush=True)\nsys.stdin.read()\n'
                         'print(\'ENERGY {"pmgr_live":false,"joules":{"gpu":0.1}}\')\n')
        meter.chmod(0o700)
        with bench.meter_span(meter) as receipt:
            self.assertEqual(receipt, {})
        self.assertFalse(receipt['pmgr_live'])
        self.assertEqual(receipt['joules']['gpu'], 0.1)

    def test_strict_output_excludes_mismatched_round_from_speeds(self):
        opts = ['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16', '--match-output']
        self.external_results = [{}, {'response': 'ABC', 'thinking': 'extra work'}]
        code, report, _ = self.cli(opts)
        self.assertEqual(code, 1)
        self.assertEqual(report['results']['native']['prefill'], [])
        self.assertIn('separate reasoning', ' '.join(report['trials'][1]['excluded']))

    def test_checkpoint_window_exactly_fits_native_only(self):
        self.corpus.write_text('1234567')
        code, report, _ = self.cli(['--ollama'])
        self.assertEqual(code, 0)
        self.assertEqual(report['mode'], 'teacher-forced')
        self.assertEqual(report['results']['native']['decode_tokens'], [3])
        self.assertFalse(self.backend_calls)

    def test_native_server_uses_teacher_forced_protocol_and_is_closed(self):
        class Requests(StringIO):
            def close(self):
                self.requests = self.getvalue().splitlines()
                super().close()

        stdin = Requests()
        line = 'METRICS {"prompt_tokens":4,"prefill_ms":5,"decode_ms":2,"decode_steps":3}\n'
        server = SimpleNamespace(stdin=stdin, stdout=StringIO(line * 2), wait=lambda: 0)
        with patch.object(bench.subprocess, 'Popen', return_value=server) as spawn:
            code, report, _ = self.cli(['--ollama'], binary='native=fake:serve')
        self.assertEqual(code, 0)
        self.assertEqual(stdin.requests[::2], ['bench 4', 'bench 4'])
        self.assertTrue(stdin.closed and report['engines']['native']['resident'])
        self.assertEqual(spawn.call_args.args[0], ['fake', 'serve'])

    def test_prompt_count_mismatch_keeps_contenders_out_of_summary(self):
        self.external_results = [{}, {'prompt_eval_count': 3}]
        code, report, _ = self.cli(['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16'])
        self.assertEqual(code, 1)
        self.assertEqual(report['results']['native']['prefill'], [])
        self.assertIn('ollama cpu: prompt count 3 differs from 4 requested', report['trials'][1]['excluded'])

    def test_context_overflow_and_mixed_workload_are_rejected_up_front(self):
        options = ['--ollama', 'cpu', '--ollama-model', 'mock']
        for extra, expected in ((['--context', '6'], 'exceed the context cap'),
                                (['--mode', 'teacher-forced'], 'require greedy mode')):
            code, report, error = self.cli(options + extra)
            self.assertEqual(code, 2)
            self.assertIsNone(report)
            self.assertIn(expected, error)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.backend_calls, [])

    def test_tag_changes_exclude_the_whole_run(self):
        self.digests = iter(('old', 'new'))
        code, report, _ = self.cli(['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16'])
        self.assertEqual(code, 1)
        self.assertEqual(report['results']['native']['prefill'], [])
        self.assertEqual(report['ollama_artifact_after']['digest'], 'new')
        self.assertIn('Ollama tag digest changed or could not be rechecked', report['trials'][1]['excluded'])

    def test_unrepresentable_raw_prompt_never_reaches_either_engine(self):
        class LossyTokenizer(Tokenizer):
            def decode(self, tokens, *, skip_special_tokens=True):
                return '????'

        code, report, _ = self.cli(['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16'], tokenizer=LossyTokenizer)
        self.assertEqual(code, 1)
        self.assertEqual(report['trials'][1]['samples'], {})
        self.assertIn('raw prompt text does not round-trip to the source token IDs', report['trials'][1]['excluded'])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.backend_calls, [])

    def test_repeated_external_prompt_is_not_timed_as_another_row(self):
        self.corpus.write_text('ABCD')
        code, report, _ = self.cli(['--ollama', 'cpu', '--ollama-model', 'mock', '--context', '16'])
        self.assertEqual(code, 1)
        self.assertEqual(len(self.backend_calls), 1)
        self.assertIn('raw prompt repeats an earlier request in this session', report['trials'][1]['excluded'])


if __name__ == '__main__':
    unittest.main()
