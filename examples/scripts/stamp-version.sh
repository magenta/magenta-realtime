#!/bin/sh
# Copyright 2026 Google LLC

# Sets CFBundleVersion in each given Info.plist to the current commit's short
# hash, so the About window reads "Version <MAGENTART_VERSION> (<hash>)".
# Runs at deploy time: plists are generated at configure time, which doesn't
# re-run on every commit.
#
# Usage: stamp-version.sh <Info.plist>...

hash=$(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)
for plist in "$@"; do
    /usr/libexec/PlistBuddy -c "Set :CFBundleVersion $hash" "$plist"
done
