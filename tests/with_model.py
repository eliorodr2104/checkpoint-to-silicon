"""Run a checkpoint test, reporting missing fixtures before entering native code."""
import json
import os
from pathlib import Path
import sys

command, directory, *arguments = sys.argv[1:]
model = Path(directory)
files = [model / 'config.json']
index = model / 'model.safetensors.index.json'
if index.is_file():
    files.extend(model / name for name in set(json.loads(index.read_text())['weight_map'].values()))
else:
    files.append(model / 'model.safetensors')
for path in files:
    if not path.is_file():
        label = 'features' if command == '--check' else command
        print(f'{label}: SKIPPED (missing {path})', file=sys.stderr)
        if os.getenv('MODELC_ALLOW_SKIP') == '1':
            sys.exit(77 if command == '--check' else 0)
        sys.exit(1)
if command != '--check':
    os.execvp(command, [command, directory, *arguments])
