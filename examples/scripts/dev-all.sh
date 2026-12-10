#!/bin/bash
# Copyright 2026 Google LLC

# Launch Vite dev servers and their host apps for development.
#
# Usage: ./scripts/dev-all.sh [all|mrt2|jam|collider|a2a] [--log] [--servers-only]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXAMPLES_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SHOW_LOGS=false
MODE="all"
SERVERS_ONLY=false

for arg in "$@"; do
  case "$arg" in
    all|mrt2|jam|collider|a2a) MODE="$arg" ;;
    --log) SHOW_LOGS=true ;;
    --servers-only|--server-only) SERVERS_ONLY=true ;;
    -h|--help) echo "Usage: $0 [all|mrt2|jam|collider|a2a] [--log] [--servers-only]"; exit 0 ;;
    *) echo "Invalid option: $arg"; echo "Valid options: all, mrt2, jam, collider, a2a [--log] [--servers-only]"; exit 1 ;;
  esac
done

# --log opens each app's binary directly, which may not pass on
# --skip_model_load, so every app could load a model at once.
if [ "$MODE" = "all" ] && $SHOW_LOGS && ! $SERVERS_ONLY; then
  echo "--log can't be used with all; pick one app (mrt2, jam, collider or a2a)."
  exit 1
fi

CLEANED_UP=false
cleanup() {
    if $CLEANED_UP; then return; fi
    CLEANED_UP=true
    echo ""
    echo "Shutting down dev servers and closing apps..."
    kill 0 2>/dev/null
    if ! $SERVERS_ONLY; then
        [[ "$MODE" == "all" || "$MODE" == "mrt2" ]] && osascript -e 'quit app "MRT2"' 2>/dev/null || true
        [[ "$MODE" == "all" || "$MODE" == "jam" ]] && osascript -e 'quit app "MRT2 - Jam"' 2>/dev/null || true
        [[ "$MODE" == "all" || "$MODE" == "collider" ]] && osascript -e 'quit app "MRT2 - Collider"' 2>/dev/null || true
        [[ "$MODE" == "all" || "$MODE" == "a2a" ]] && osascript -e 'quit app "MRT3 - Hello A2A"' 2>/dev/null || true
    fi
    wait 2>/dev/null
    echo "Done."
}
trap cleanup EXIT INT TERM

echo ""
echo "Starting Vite dev servers..."
echo ""

if [[ "$MODE" == "all" || "$MODE" == "mrt2" ]]; then
  echo "  mrt2/ui         → http://localhost:62420"
  (cd "$EXAMPLES_DIR/mrt2/ui" && npm run dev) &
fi

if [[ "$MODE" == "all" || "$MODE" == "jam" ]]; then
  echo "  jam             → http://localhost:62421"
  (cd "$EXAMPLES_DIR/jam/ui" && npm run dev) &
fi

if [[ "$MODE" == "all" || "$MODE" == "collider" ]]; then
  echo "  collider → http://localhost:62419"
  (cd "$EXAMPLES_DIR/collider/ui" && npm run dev) &
fi

if [[ "$MODE" == "all" || "$MODE" == "a2a" ]]; then
  echo "  hello_a2a/ui    → http://localhost:62422"
  (cd "$EXAMPLES_DIR/hello_a2a/ui" && npm run dev) &
fi

if ! $SERVERS_ONLY; then
  echo ""
  echo "Waiting 3s for servers to start..."
  sleep 3

  echo "Launching apps..."

  # In all mode, apps launch without loading a model: loading one in every app
  # at once would use too much memory.
  LAUNCH_ARGS=()
  [ "$MODE" = "all" ] && LAUNCH_ARGS=(--args --skip_model_load)

  launch_app() {
    local app_name="$1"
    local bundle_name="$2"
    local bin_name="$3"

    if $SHOW_LOGS; then
      open "$HOME/Applications/${bundle_name}.app/Contents/MacOS/${bin_name}" "${LAUNCH_ARGS[@]}" 2>/dev/null && echo "  ✓ ${app_name} (with logs)" || echo "  ✗ ${app_name} (not found)"
    else
      open "$HOME/Applications/${bundle_name}.app" "${LAUNCH_ARGS[@]}" 2>/dev/null && echo "  ✓ ${app_name}" || echo "  ✗ ${app_name} (not found)"
    fi
  }

  [[ "$MODE" == "all" || "$MODE" == "mrt2" ]] && launch_app "MRT2" "MRT2" "MRT2"
  [[ "$MODE" == "all" || "$MODE" == "jam" ]] && launch_app "MRT2 - Jam" "MRT2 - Jam" "MRT2_Jam"
  [[ "$MODE" == "all" || "$MODE" == "collider" ]] && launch_app "MRT2 - Collider" "MRT2 - Collider" "MRT2_Collider"
  [[ "$MODE" == "all" || "$MODE" == "a2a" ]] && launch_app "MRT3 - Hello A2A" "MRT3 - Hello A2A" "hello_a2a"
fi

echo ""
echo "Dev servers running. Press Ctrl+C to stop all."
wait
