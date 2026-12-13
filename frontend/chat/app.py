#!/usr/bin/env python3
"""Select a local C2Si decoder and open its terminal chat."""
import argparse
import json
import os
from pathlib import Path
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
    models = {}
    for root in roots:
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
                binary = folder / name
                if not binary.is_file() or not os.access(binary, os.X_OK) or binary.resolve() in models:
                    continue
                try:
                    metadata = model_folder(binary)
                except (OSError, ValueError):
                    continue
                if metadata is not None:
                    label = str(binary.relative_to(root))
                    if name in ('bin', 'model'):
                        label = str(folder.relative_to(root)) if folder != root else folder.name
                    models[binary.resolve()] = (display_label(binary, label), binary, metadata)
    # Distinguish identically named bundles supplied via multiple library roots.
    counts = {}
    for label, _, _ in models.values():
        key = label.casefold()
        counts[key] = counts.get(key, 0) + 1
    return sorted(((label if counts[label.casefold()] == 1 else str(binary), binary, metadata)
                   for label, binary, metadata in models.values()), key=lambda item: (item[0].casefold(), str(item[1])))


def terminal_text(value):
    return ''.join(char if char.isprintable() else repr(char)[1:-1] for char in str(value))


def main():
    parser = argparse.ArgumentParser(prog="c2si chat", description=__doc__,
                                     epilog="A BINARY.chat-label file can set the decoder's display name.")
    parser.add_argument('--models-dir', type=Path, action='append', metavar='DIR',
                        help='search this trusted directory for compiled bundles (repeatable)')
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
    roots = args.models_dir or [ROOT / 'data/builds', ROOT / 'build']
    if args.models_dir and any(not root.is_dir() for root in roots):
        parser.error('each --models-dir must be an existing directory')
    models = discover(roots)
    if not models:
        parser.exit(1, 'No compiled chat models found. Use --models-dir with a C2Si output directory.\n')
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
