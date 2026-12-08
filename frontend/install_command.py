"""Install the C2Si terminal command for the current checkout and chat interpreter."""
from pathlib import Path
import os
import shlex
import sys
import tempfile


def install(bindir, repo, python):
    marker = '# Installed by C2Si frontend/install_command.py'
    command = f'''#!/bin/sh
{marker}
if [ "$#" -eq 0 ] || [ "$1" = chat ]; then
    if [ "$#" -gt 0 ]; then shift; fi
    exec {shlex.quote(str(python))} {shlex.quote(str(repo / 'frontend/chat/app.py'))} "$@"
fi
if [ "$1" = --help ] || [ "$1" = -h ]; then
    printf '%s\\n' 'c2si         Open project chat in the current directory' 'c2si chat    Open project chat (chat --help for options)'
fi
if [ ! -x {shlex.quote(str(repo / 'build/c2si'))} ]; then
    printf '%s\\n' 'Build the native C2Si compiler with make in its checkout.' >&2
    exit 1
fi
exec {shlex.quote(str(repo / 'build/c2si'))} "$@"
'''
    bindir.mkdir(parents=True, exist_ok=True)
    target = bindir / 'c2si'
    if target.is_symlink() or target.exists():
        if target.is_symlink() or not target.is_file():
            raise ValueError(f'{target} is not a regular C2Si launcher')
        with target.open('rb') as previous:
            if previous.read(96).splitlines()[:2] != [b'#!/bin/sh', marker.encode()]:
                raise ValueError(f'{target} already exists and belongs to another installation')
    with tempfile.NamedTemporaryFile(mode='w', dir=bindir, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(command)
            out.flush()
            os.fchmod(out.fileno(), 0o755)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: install_command.py BINDIR')
    try:
        print(install(Path(sys.argv[1]), Path(__file__).resolve().parents[1], sys.executable))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
