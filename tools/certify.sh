#!/bin/bash
set -eu
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
# Keep the caller's working directory for relative paths. Forward signals directly.
exec python3 -IB -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from tools.certify.plan import main; sys.exit(main())' "$root" "$@"
