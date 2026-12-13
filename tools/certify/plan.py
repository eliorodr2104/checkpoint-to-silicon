"""Certification command line. Plans never launch the model or import the harness."""
import argparse
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .identity import (HERE, ROOT, LIMIT, artifact, canonical, digest, identity, inventory,
                       memory, parse, read, record, require, schema)

from .evalplus_adapter import REASON

KEYS = Path(os.getenv('C2SI_CERT_KEY_DIR', ROOT / '.certify-keys')).absolute()
BLOCKED = {'gpqa_diamond': 'GPQA requires separate authorization and a qualified loader',
           'humaneval_plus': REASON}
PATHS = ('model', 'candidate_report', 'references', 'profile', 'cache', 'c2si', 'energy', 'membw')


def options(a):
    d = vars(a).copy()
    for k in ('command', 'out', 'sign_key', 'metadata_only'):
        d.pop(k, None)
    for k in PATHS:
        if d.get(k):
            d[k] = os.path.abspath(d[k])
    return d


def git(*args):
    return subprocess.run(['git', '-C', ROOT, *args], capture_output=True).stdout


def dependencies():
    versions = {}
    req = HERE / 'requirements-eval.txt'
    if req.exists():
        for line in req.read_text().splitlines():
            if '==' in line and not line.startswith('#'):
                name, pin = line.split('==')
                try:
                    installed = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    installed = None
                versions[name] = dict(required=pin, installed=installed)
    return versions


def setup(o):
    profile = read(o['profile'])
    schema('profile', profile)
    generation = profile['generation']
    require(generation == dict(mode='greedy', batch_size=1, concurrency=1, stop_ids_source='runtime_info')
            and profile['capabilities']['text_generation'] and profile['tokenizer']['source'] == 'compiled_metadata',
            'unsupported generation profile')
    fmt = profile['prompt']['format']
    require(fmt == 'raw' or (fmt == 'chat' and profile['capabilities']['chat']), 'invalid chat capability')
    protocol = read(HERE / 'protocols' / (o['tier'] + '-v1.json'))
    schema('protocol', protocol)
    tasks = dict(numerical=protocol['gate'], **protocol['tasks'], performance=True)
    exclusions = {}
    for task, count in list(tasks.items()):
        if not count or not profile['benchmarks'].get(task, True):
            exclusions[task] = 'deferred by tier' if not count else 'excluded by profile'
            del tasks[task]
    for task, switch, count in [('gpqa_diamond', 'gpqa', 198), ('humaneval_plus', 'humaneval_plus', 164)]:
        if o[switch]:
            tasks[task] = count
        elif o['tier'] == 'full':
            exclusions[task] = 'opt-in disabled'
    if o.get('only'):
        chosen = set(o['only'].split(','))
        require(chosen <= tasks.keys(), 'task unavailable in this tier/profile or missing opt-in')
        for k in tasks.keys() - chosen:
            exclusions[k] = 'outside --only'
            del tasks[k]
    return dict(protocol=protocol, profile=profile, tasks=tasks, exclusions=exclusions,
                unavailable={k: BLOCKED[k] for k in tasks if k in BLOCKED},
                dependencies=dependencies(), ceiling_bytes=LIMIT, seed=o['seed'])


def make_plan(o):
    plan = setup(o)
    budget = memory(o['memory'])
    report = read(o['candidate_report'])
    candidate = artifact(o['model'], report, plan['profile'])
    diff = git('diff', 'HEAD', '--binary')
    tools = {}
    for name in ('c2si', 'energy', 'membw'):
        tools[name] = record(Path(o[name]).resolve()) if Path(o[name]).is_file() else None
    code = [HERE, HERE.parent / 'measurement']
    helpers = {str(f.relative_to(ROOT)): record(f) for d in code for f in d.rglob('*')
               if f.is_file() and '__pycache__' not in f.parts}
    for path in ('tools/certify.sh', 'frontend/chat/template.py', 'frontend/chat/qwen4.py', 'tools/tokenizer_cli.py'):
        helpers[path] = record(ROOT / path)
    env = {'MODEL_' + k: '0' for k in ('LOCK', 'DRAFT', 'PREFETCH', 'REUSE', 'SKIP')}
    env['MODEL_MEMORY'] = f'{budget // 1024}K'
    plan.update(options=o, budget_bytes=budget, artifact=candidate, runtime=env, unset='all other MODEL_*, MODELC_*, QWEN_*',
                report=record(o['candidate_report']), profile_file=record(o['profile']),
                producer=report.get('build_provenance', 'UNKNOWN'), tools=tools,
                evaluator=dict(commit=git('rev-parse', 'HEAD').decode().strip() or 'UNKNOWN',
                               dirty=bool(diff), diff_sha256=digest(diff), helpers_sha256=identity(helpers),
                               python=platform.python_version(), host=platform.platform()))
    if 'numerical' in plan['tasks']:
        from .reference import teacher
        if not o['references'] or not (Path(o['references']) / 'gate/teacher-v1.bin').is_file():
            plan['unavailable']['numerical'] = 'missing pinned gate/teacher-v1.bin and export JSON'
        else:
            plan['teacher'] = teacher(o['references'], report)
            if not tools['c2si']:
                plan['unavailable']['numerical'] = 'missing detached evaluator'
    from .datasets import bind
    bind(plan)
    if o['references']:
        root = Path(o['references'])
        plan['intelligence_references'] = {prefix + '/' + k:v for prefix in ('intelligence','reported')
                                           for k,v in inventory(root / prefix).items()}
    return parse(canonical(plan))


def doctor(o):
    p = setup(o)
    ssh = shutil.which('ssh-keygen')
    p.update(cache=str(o['cache']), prepared=(Path(o['cache']) / 'manifest.json').is_file(),
             signing=bool(ssh and b'-Y sign' in subprocess.run([ssh, '-?'], capture_output=True).stderr),
             release_key=(KEYS / 'release').is_file(), python=platform.python_version(),
             estimates='core 120-300 MB download / 400-900 MB installed, extras 15-60 / 50-160 MB',
             binaries={k: os.access(o[k], os.X_OK) for k in ('energy', 'membw', 'c2si')})
    return p


def parser():
    cli = argparse.ArgumentParser(prog='tools/certify.sh')
    sub = cli.add_subparsers(dest='command', required=True)
    for cmd in ('plan', 'doctor', 'run', 'prepare'):
        p = sub.add_parser(cmd)
        p.add_argument('--profile', default=HERE / 'profiles/generic-instruct.json')
        p.add_argument('--tier', choices=['quick', 'standard', 'full'], default='standard')
        p.add_argument('--seed', type=int, default=1729)
        p.add_argument('--cache', default=ROOT / 'build/certify-data')
        for binary in ('c2si', 'energy', 'membw'):
            p.add_argument('--' + binary, default=ROOT / 'build' / binary)
        p.add_argument('--gpqa', action='store_true')
        p.add_argument('--humaneval-plus', action='store_true')
        p.add_argument('--only')
        if cmd in ('plan', 'run'):
            p.add_argument('--model', required=True)
            p.add_argument('--candidate-report', required=True)
            p.add_argument('--references')
            p.add_argument('--memory', default='8G')
        if cmd == 'plan':
            p.add_argument('--metadata-only', action='store_true', help='always enabled')
        if cmd == 'run':
            p.add_argument('--out', required=True)
            p.add_argument('--sign-key', default=KEYS / 'release')
    p = sub.add_parser('resume')
    p.add_argument('--run', required=True)
    p.add_argument('--sign-key', default=KEYS / 'release')
    sub.add_parser('keygen')
    p = sub.add_parser('verify')
    p.add_argument('--certificate', required=True)
    p.add_argument('--trusted-signers', required=True)
    p.add_argument('--private')
    p.add_argument('--model')
    p = sub.add_parser('report', aliases=['render'])
    p.add_argument('--certificate', required=True)
    return cli


def main():
    a = parser().parse_args()
    try:
        o = options(a)
        if a.command == 'prepare':
            from .datasets import prepare
            prepare(o)
        elif a.command == 'keygen':
            from .verify import keygen
            keygen(KEYS)
        elif a.command == 'verify':
            from .verify import verify
            verify(a.certificate, a.trusted_signers, a.model, a.private)
        elif a.command in ('report','render'):
            from .verify import validate, strict
            from .render import render
            p = Path(a.certificate)
            c = strict(p / 'certificate.json' if p.is_dir() else p)
            validate(c)
            sys.stdout.buffer.write(render(c))
        elif a.command == 'doctor':
            print(canonical(doctor(o)).decode())
        elif a.command == 'plan':
            plan = make_plan(o)
            print(canonical(dict(plan=plan, plan_sha256=identity(plan))).decode())
        else:
            import signal
            from .evidence import run
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            return run(a, o, make_plan)
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as e:
        print(f'{a.command}: {e}', file=sys.stderr)
        return 6 if a.command in ("verify","keygen") else 4
