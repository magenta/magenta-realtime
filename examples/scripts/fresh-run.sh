#!/bin/bash
# Copyright 2026 Google LLC

# Launch an app as on first run, for testing onboarding: clears saved app
# settings, then runs the app with an empty temporary MAGENTA_HOME that's
# deleted when the app quits.
#
# Usage: ./scripts/fresh-run.sh [a2a|mrt2|jam|collider]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

case "${1:-a2a}" in
  a2a)      APP="MRT3 - Hello A2A"; BIN="hello_a2a" ;;
  mrt2)     APP="MRT2";            BIN="MRT2" ;;
  jam)      APP="MRT2 - Jam";      BIN="MRT2_Jam" ;;
  collider) APP="MRT2 - Collider"; BIN="MRT2_Collider" ;;
  -h|--help) echo "Usage: $0 [a2a|mrt2|jam|collider]"; exit 0 ;;
  *) echo "Invalid app: $1"; echo "Usage: $0 [a2a|mrt2|jam|collider]"; exit 1 ;;
esac

EXE="$HOME/Applications/$APP.app/Contents/MacOS/$BIN"
if [ ! -x "$EXE" ]; then
  echo "Not found: $EXE"
  exit 1
fi

# A second copy would start alongside a running one.
osascript -e "quit app \"$APP\"" 2>/dev/null || true

"$SCRIPT_DIR/clear-defaults.sh"

MAGENTA_HOME="$(mktemp -d -t magenta-home)"
trap 'rm -rf "$MAGENTA_HOME"; echo "Deleted $MAGENTA_HOME"' EXIT
echo "MAGENTA_HOME=$MAGENTA_HOME"

# Not `open`: the app wouldn't get MAGENTA_HOME, and this has to wait for it
# to quit.
MAGENTA_HOME="$MAGENTA_HOME" "$EXE"
