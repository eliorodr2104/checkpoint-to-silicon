#!/bin/sh
# Build C2Si and install the `c2si` command for this checkout. Safe to run again.
# C2SI_VENV=DIR uses another virtual environment (C2SI_VENV="$VIRTUAL_ENV": the active one), BINDIR=DIR another
# directory for the command.
set -eu
cd "$(dirname "$0")"
venv=${C2SI_VENV:-$PWD/.venv}
bindir=${BINDIR:-$HOME/.local/bin}
fail() { printf 'install: %s\n' "$1" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || fail 'C2Si needs a Mac with Apple Silicon (macOS arm64).'
xcode-select -p >/dev/null 2>&1 && xcrun clang --version >/dev/null 2>&1 ||
    fail 'install the Apple Command Line Tools first: xcode-select --install'

[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 9))' || fail "$venv has a Python older than 3.9"
"$venv/bin/python" -m pip install --quiet --disable-pip-version-check -r tools/requirements.txt
"$venv/bin/python" -c 'import jinja2, tokenizers'

make build/c2si chat-ui
# Reached only when everything above worked: a failed run leaves the previous command as it was.
make install-cli PYTHON="$venv/bin/python" BINDIR="$bindir"

printf '\nInstalled %s/c2si (checkout %s, Python %s/bin/python).\n' "$bindir" "$PWD" "$venv"
case ":$PATH:" in
    *":$bindir:"*) ;;
    *) printf '%s is not in your PATH. zsh: echo '\''export PATH="%s:$PATH"'\'' >> ~/.zshrc   fish: fish_add_path %s\n' \
           "$bindir" "$bindir" "$bindir" ;;
esac
printf '%s\n' 'Point C2Si at a downloaded model once:' \
    '    c2si chat --model /path/to/model-folder --save' \
    'Then run `c2si` in any project folder. With no saved model, `c2si` asks for the path.'
