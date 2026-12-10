#!/bin/bash
#
# End-to-end check of the in-app update dialog. Launches each installed app
# with --releases_url pointing at fixture releases.json files and checks the
# dialog shows only when a newer release is published. The `online` case
# launches without the override and only checks the app fetched the
# releases.json it ships with; it fails until that file is published.
#
# Usage: examples/scripts/test-update-check.sh
#
# Needs a logged-in session (the apps open windows) and model resources
# installed (the dialog waits while onboarding is showing). Quit the apps first.

set -u

APPS=("MRT3 - Hello A2A" "MRT2" "MRT2 - Jam" "MRT2 - Collider")
TIMEOUT=20

FIXTURES=$(mktemp -d)
trap 'rm -rf "$FIXTURES"' EXIT

release_json() { # version url
  printf '{"releases": [{"version": "%s", "url": "%s", "notes": ["Test release"]}]}\n' "$1" "$2"
}

release_json 999.0.0 https://example.com > "$FIXTURES/newer.json"
release_json 0.0.1 https://example.com > "$FIXTURES/older.json"
release_json 999.0.0 http://example.com > "$FIXTURES/insecure.json"
echo '{' > "$FIXTURES/malformed.json"

FAILURES=0

# Waits up to $2 seconds for $1 to appear in the log.
wait_for() {
  local pattern=$1 seconds=$2
  for ((i = 0; i < seconds * 4; i++)); do
    grep -q "$pattern" "$LOG" && return 0
    sleep 0.25
  done
  return 1
}

# run_case <app> <case> <url, or empty for the app's own> <shown|hidden|fetched>
run_case() {
  local app=$1 name=$2 url=$3 expect=$4
  LOG="$FIXTURES/$app-$name.log"
  : > "$LOG"
  local args=(--skip_model_load)
  [ -n "$url" ] && args+=(--releases_url="$url")
  # `open` brings the app to the front, so the dialog can be watched.
  open -n "$BUNDLE" --stderr "$LOG" --args "${args[@]}"

  local result
  if ! wait_for "MagentaUpdateChecker:" "$TIMEOUT"; then
    result="FAIL (no update check logged)"
  elif [ "$expect" = fetched ]; then
    # The checker logs "(running <version>)" only after a successful fetch.
    grep -q "MagentaUpdateChecker: .*(running " "$LOG" && result="ok" || result="FAIL (not fetched)"
  elif [ "$expect" = shown ]; then
    if wait_for "UpdateDialog shown" "$TIMEOUT"; then
      result="ok"
      sleep 2
    else
      result="FAIL (dialog not shown)"
    fi
  else
    # Give the UI a moment to show a dialog it shouldn't.
    sleep 3
    grep -q "UpdateDialog shown" "$LOG" && result="FAIL (dialog shown)" || result="ok"
  fi

  pkill -f "$EXE"
  while pgrep -f "$EXE" > /dev/null; do sleep 0.25; done
  [ "$result" = ok ] || FAILURES=$((FAILURES + 1))
  printf '  %-10s expect %-7s  %s\n' "$name" "$expect" "$result"
  [ "$result" = ok ] || sed 's/^/      | /' "$LOG" | grep -e "MagentaUpdateChecker" -e "UpdateDialog" -e "UI:"
}

for app in "${APPS[@]}"; do
  BUNDLE="$HOME/Applications/$app.app"
  if [ ! -d "$BUNDLE" ]; then
    echo "$app: not installed, skipping"
    continue
  fi
  EXE="$BUNDLE/Contents/MacOS/$(plutil -extract CFBundleExecutable raw "$BUNDLE/Contents/Info.plist")"
  if pgrep -f "$EXE" > /dev/null; then
    echo "$app: running; quit it and run again"
    FAILURES=$((FAILURES + 1))
    continue
  fi
  VERSION=$(plutil -extract CFBundleShortVersionString raw "$BUNDLE/Contents/Info.plist")
  release_json "$VERSION" https://example.com > "$FIXTURES/same.json"

  echo "$app ($VERSION)"
  run_case "$app" newer "file://$FIXTURES/newer.json" shown
  run_case "$app" same "file://$FIXTURES/same.json" hidden
  run_case "$app" older "file://$FIXTURES/older.json" hidden
  run_case "$app" insecure "file://$FIXTURES/insecure.json" hidden
  run_case "$app" malformed "file://$FIXTURES/malformed.json" hidden
  run_case "$app" missing "file://$FIXTURES/missing.json" hidden
  run_case "$app" online "" fetched
done

echo
if [ "$FAILURES" -eq 0 ]; then
  echo "✓ All update checks passed"
else
  echo "✗ $FAILURES update check(s) failed"
  exit 1
fi
