#!/usr/bin/env python3
"""Select a local C2Si decoder and open its terminal chat."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from frontend.chat import assets, qwen4


def metadata_json(path):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f'oversized chat metadata: {path.name}')
    return json.loads(path.read_bytes())


def model_folder(binary):
    """Match current compiler exports, the saved Inkling layout, or a legacy compile report."""
    parent = binary.parent
    report_path = parent / (binary.name + '.json')
    report = metadata_json(report_path) if report_path.is_file() else {}
    if not isinstance(report, dict):
        return None
    hashes = report.get('sha256', {})
    if not isinstance(hashes, dict):
        return None
    for side in ('experts', 'ple'):
        if side in hashes and not (parent / (binary.name + '.' + side)).is_file():
            return None

    folders = [parent, parent / 'chat-metadata']
    source = report.get('model')
    if isinstance(source, str) and source:
        folders.append(ROOT / source)
    for folder in folders:
        files, prefixed = assets.select(folder, binary)
        if not (files['config.json'].is_file() and files['tokenizer.json'].is_file()
                and files['tokenizer_config.json'].is_file()):
            continue
        if prefixed and not (report_path.is_file() or (folder / 'report.json').is_file()):
            continue
        config = metadata_json(files['tokenizer_config.json'])
        model = metadata_json(files['config.json'])
        if not isinstance(model, dict):
            continue
        text = model.get('text_config', model)
        if isinstance(text, dict) and any(isinstance(text.get(k), int) and text[k] > 0
                for k in ('n_routed_experts', 'num_local_experts', 'num_experts')):
            if not (parent / (binary.name + '.experts')).is_file():
                continue
        if isinstance(config, dict) and (files['chat_template.jinja'].is_file()
                or config.get('chat_template') or qwen4.profile(config)):
            return folder
    return None


def display_label(binary, fallback):
    """Read an optional UTF-8 label without opening a decoder or changing its receipts."""
    for artifact in dict.fromkeys((binary, binary.resolve())):
        path = artifact.with_name(artifact.name + '.chat-label')
        try:
            if not path.is_file():
                continue
            with path.open('rb') as stream:
                raw = stream.read(258)  # 64 four-byte characters, optional LF, and one overflow byte
            if len(raw) >= 258:
                continue
            label = raw.decode('utf-8').removesuffix('\n')
            if 0 < len(label) <= 64 and label == label.strip() and label.isprintable():
                return label
        except (OSError, UnicodeError):
            continue
    return fallback


def discover(roots):
    """Find compiled bundles under each directory; a root that is a file names one decoder, whatever it is called."""
    models = {}

    def add(root, folder, name):
        binary = folder / name
        if not binary.is_file() or not os.access(binary, os.X_OK) or binary.resolve() in models:
            return
        try:
            metadata = model_folder(binary)
        except (OSError, ValueError):
            return
        if metadata is not None:
            label = str(binary.relative_to(root))
            if name in ('bin', 'model'):
                label = str(folder.relative_to(root)) if folder != root else folder.name
            models[binary.resolve()] = (display_label(binary, label), binary, metadata)

    for root in roots:
        if root.is_file():
            binary = root.absolute()
            add(binary.parent, binary.parent, binary.name)
            continue
        root = root.resolve()
        if not root.is_dir():
            continue
        for directory, subdirs, names in os.walk(root):
            subdirs[:] = sorted(n for n in subdirs if not n.startswith('.') and n not in {
                '__pycache__', 'cache', 'obj', 'lowered', 'work', 'tmp',
            })
            folder = Path(directory)
            # Output names are user-chosen. The tokenizer export identifies them without running a binary.
            candidates = {n.removesuffix('.tokenizer.json') for n in names if n.endswith('.tokenizer.json')}
            if 'tokenizer.json' in names or 'chat-metadata' in subdirs or 'tokenizer-source.json' in names:
                candidates.update({'model', 'bin'}.intersection(names))
            for name in sorted(candidates):
                add(root, folder, name)
    # Distinguish identically named bundles supplied via multiple library roots.
    counts = {}
    for label, _, _ in models.values():
        key = label.casefold()
        counts[key] = counts.get(key, 0) + 1
    return sorted(((label if counts[label.casefold()] == 1 else str(binary), binary, metadata)
                   for label, binary, metadata in models.values()), key=lambda item: (item[0].casefold(), str(item[1])))


def terminal_text(value):
    return ''.join(char if char.isprintable() else repr(char)[1:-1] for char in str(value))


def clean_path(text):
    """A typed, pasted or dragged path: Finder drops arrive with backslash escapes or quotes."""
    text = text.strip()
    path = Path(text).expanduser()
    if path.exists():
        return path
    try:
        parts = shlex.split(text)
    except ValueError:
        return path
    return Path(parts[0]).expanduser() if len(parts) == 1 else path


def quarantined(path):
    result = subprocess.run(['/usr/bin/xattr', '-p', 'com.apple.quarantine', str(path)], capture_output=True)
    return result.returncode == 0


def bundle_binaries(folder):
    """The decoder names directly in a folder, `model` first."""
    return [name for name in ('model', 'bin') if (folder / name).is_file()] or sorted(
        entry.name.removesuffix('.tokenizer.json') for entry in folder.glob('*.tokenizer.json')
        if (folder / entry.name.removesuffix('.tokenizer.json')).is_file())


def check_model(path):
    """The decoder named by a bundle directory or an executable, or a ValueError that says how to fix it.
    Nothing is executed. Sidecar contents are not hashed: the decoder is many gigabytes."""
    path = path.absolute()
    if path.is_dir():
        names = bundle_binaries(path)
        if not names:
            raise ValueError(f'{path} has no `model` file. Give the folder that holds `model`, `model.experts`, '
                             '`model.ple`, `model.json` and the tokenizer files.')
        binary = path / names[0]
    elif path.is_file():
        binary = path
    else:
        raise ValueError(f'{path}: no such file or folder')

    parent, name = binary.parent, binary.name
    report_path = parent / f'{name}.json'
    try:
        report = metadata_json(report_path) if report_path.is_file() else {}
    except (OSError, ValueError) as error:
        raise ValueError(f'{report_path} cannot be read ({error}); download it again') from None
    hashes = report.get('sha256') if isinstance(report, dict) else None
    hashes = hashes if isinstance(hashes, dict) else {}
    missing = [f'{name}.{side}' for side in ('experts', 'ple') if side in hashes and not (parent / f'{name}.{side}').is_file()]
    if (parent / f'{name}.tokenizer.json').is_file():  # the files a compiler export carries beside the decoder
        missing += [f'{name}.{suffix}' for suffix in ('json', 'config.json', 'tokenizer_config.json')
                    if not (parent / f'{name}.{suffix}').is_file()]
    if missing:
        raise ValueError(f'{parent} is incomplete, missing: {", ".join(missing)}')
    try:
        usable = model_folder(binary) is not None
    except (OSError, ValueError) as error:
        raise ValueError(f'{parent} has unreadable chat metadata: {error}') from None
    if not usable:
        raise ValueError(f'{binary} is not a complete chat model: it needs config.json, tokenizer.json and '
                         'tokenizer_config.json (with a chat template), and model.experts for a MoE model')
    if not os.access(binary, os.X_OK):
        raise ValueError(f'{binary} is not executable. Run: chmod +x {shlex.quote(str(binary))}')
    if quarantined(binary):
        raise ValueError(f'macOS quarantined {binary} (downloaded file). If you trust its source, run: '
                         f'xattr -d com.apple.quarantine {shlex.quote(str(binary))}')
    return binary


def config_path():
    if os.environ.get('C2SI_CONFIG'):
        return Path(os.environ['C2SI_CONFIG'])
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'c2si/config.json'


def load_config():
    """Saved model paths: decoder files, and directories that are searched."""
    path = config_path()
    if not path.exists():
        return []
    try:
        models = json.loads(path.read_text()).get('models', [])
        if not isinstance(models, list) or not all(isinstance(entry, str) for entry in models):
            raise ValueError('"models" must be a list of paths')
    except (OSError, ValueError, AttributeError) as error:
        raise ValueError(f'cannot read {path}: {error}. Fix or delete it.') from None
    return [Path(entry) for entry in models]


def save_config(paths):
    path = config_path()
    models = list(dict.fromkeys(str(entry.absolute()) for entry in [*load_config(), *paths]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
        json.dump({'models': models}, out, indent=2)
        out.write('\n')
    os.replace(out.name, path)


def ask_model():
    """First run: keep asking until a path holds a model. Empty input or Ctrl-D gives up."""
    print('No C2Si model found yet. Drag the model folder (or its `model` file) into this window, '
          'or paste its path, then press Return. Leave empty to quit.')
    while True:
        try:
            text = input('model path> ')
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not text.strip():
            return None
        path = clean_path(text)
        try:
            return check_model(path)
        except ValueError as error:
            # A library of bundles is fine too; a broken bundle must not slip in that way.
            if path.is_dir() and not bundle_binaries(path) and discover([path]):
                return path.absolute()
            print(terminal_text(error))


def main():
    parser = argparse.ArgumentParser(prog="c2si chat", description=__doc__,
                                     epilog="A BINARY.chat-label file can set the decoder's display name.")
    parser.add_argument('--model', metavar='PATH',
                        help='open this compiled model: its folder or its `model` file')
    parser.add_argument('--models-dir', type=Path, action='append', metavar='DIR',
                        help='search this trusted directory for compiled bundles (repeatable)')
    parser.add_argument('--save', action='store_true',
                        help='remember the --model and --models-dir paths, so that a plain `c2si` finds them '
                             f'(stored in {config_path()})'.replace('%', '%%'))
    parser.add_argument('--workspace', type=Path, default=Path.cwd(), help='project directory for chat tools')
    parser.add_argument('--effort', choices=('none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
                        help='request a reasoning effort supported by the selected model')
    parser.add_argument('--qsa', action='store_true', help='enable the sparse index on compatible decoders')
    spill = parser.add_mutually_exclusive_group()
    spill.add_argument('--kv-spill', nargs='?', const='', metavar='DIR',
                       help='compact KV format 5 with a temporary disk cache, already the default on compatible decoders (default directory: system temp)')
    spill.add_argument('--no-kv-spill', action='store_true', help='keep the KV cache in RAM instead of the compact disk cache default')
    parser.add_argument('--list', action='store_true', help='list available decoders and exit')
    args = parser.parse_args()
    if args.models_dir and any(not root.is_dir() for root in args.models_dir):
        parser.error('each --models-dir must be an existing directory')
    explicit = list(args.models_dir or [])
    if args.save and not (explicit or args.model is not None):
        parser.error('--save needs --model or --models-dir')
    try:
        if args.model is not None:
            explicit.append(check_model(clean_path(args.model)))
        roots = explicit
        if not explicit:
            roots = [ROOT / 'data/builds', ROOT / 'build']
            for saved in load_config():
                try:
                    roots.append(saved if saved.is_dir() else check_model(saved))
                except ValueError as error:
                    print(f'saved model skipped: {terminal_text(error)}', file=sys.stderr)
        models = discover(roots)
        if not models and not explicit and not args.list and sys.stdin.isatty() and sys.stdout.isatty():
            chosen = ask_model()
            if chosen is not None:
                save_config([chosen])
                print(f'Saved in {config_path()}.')
                models = discover([chosen])
        if not models:
            parser.exit(1, 'No compiled chat models found. Use --model PATH or --models-dir with a C2Si output '
                           'directory.\n')
        if args.save:
            save_config(explicit)
    except (OSError, ValueError) as error:
        parser.error(terminal_text(error))
    if args.list:
        for label, binary, _ in models:
            print(f'{terminal_text(label)}\t{terminal_text(binary)}')
        return
    if not args.workspace.is_dir():
        parser.error('--workspace must be an existing directory')
    ui = ROOT / 'build/chat-ui'
    if not ui.is_file():
        parser.error('build the terminal interface with make chat-ui')
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error('interactive chat needs a terminal')
    if args.qsa:
        os.environ['C2SI_CHAT_QSA'] = '1'
    if args.no_kv_spill:
        os.environ['C2SI_CHAT_NO_KV_SPILL'] = '1'
    if args.kv_spill is not None:
        directory = Path(args.kv_spill or tempfile.gettempdir()).resolve()
        if not directory.is_dir():
            parser.error('--kv-spill needs an existing directory')
        os.environ['C2SI_CHAT_KV_SPILL'] = str(directory)
    argv = [ui, sys.executable, Path(__file__).with_name('session.py').resolve(), args.workspace.resolve()]
    for model in models:
        argv.extend(model)
    if args.effort is not None:
        os.environ['C2SI_CHAT_EFFORT'] = args.effort
    os.execv(ui, argv)


if __name__ == '__main__':
    main()
