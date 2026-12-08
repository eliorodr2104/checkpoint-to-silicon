#!/bin/sh
# Rebuilds the debug interface, then opens it on the mock model. No compiled model is needed.
# Usage: launch.sh [WORKSPACE]    (the installed c2si-debug command runs this script)
# BUILD overrides the build directory (default: <repository>/build).
tui=$(cd "$(dirname "$0")/.." && pwd) || exit 1
build=${BUILD:-$(cd "$tui/../../.." && pwd)/build}
workspace=$(cd "${1:-.}" && pwd) || exit 1
make -s --no-print-directory -C "$tui" BUILD="$build" debug || exit 1
# The TUI starts "PYTHON SESSION ..." for each model. Here the "interpreter" is the mock and ignores the rest.
exec "$build/debug/chat-ui" "$build/debug/mock-session" mock "$workspace" \
    "Mock model" mock mock "Mock model B" mock mock
