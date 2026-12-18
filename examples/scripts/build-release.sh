#!/bin/bash
# Copyright 2026 Google LLC

# Build all MRT2/MRT3 applications, plugins, and externals, sign them,
# and package them into the 7 ZIP files required for web distribution.
#
# Usage: ./examples/scripts/build-release.sh [output_directory] [--keychain-profile <profile>]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CMAKE_CMD="$REPO_ROOT/.venv/bin/cmake"
BUILD_DIR="$REPO_ROOT/build"
CORES=$(sysctl -n hw.ncpu 2>/dev/null || echo "4")

# Parse arguments
OUT_DIR=""
KEYCHAIN_PROFILE=""

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --keychain-profile)
            KEYCHAIN_PROFILE="$2"
            shift
            ;;
        -*)
            echo "Unknown parameter passed: $1"
            exit 1
            ;;
        *)
            if [ -z "$OUT_DIR" ]; then
                OUT_DIR="$1"
            else
                echo "Unknown parameter passed: $1"
                exit 1
            fi
            ;;
    esac
    shift
done

# Set default OUT_DIR if not provided
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"

# Convert OUT_DIR to absolute path if it is relative
if [[ "$OUT_DIR" != /* ]]; then
    OUT_DIR="$(cd "$(dirname "$OUT_DIR")" 2>/dev/null && pwd)/$(basename "$OUT_DIR")"
fi

STAGE_DIR="$BUILD_DIR/stage_web_dist"

# Verify CMake exists
if [ ! -x "$CMAKE_CMD" ]; then
    echo "ERROR: CMake command not found or not executable at '$CMAKE_CMD'"
    echo "Please ensure you have configured your environment and run setup first."
    exit 1
fi

# The apps announce releases.json's newest release (the first) to older
# builds, so it has to be the version being packaged.
RELEASES_JSON="$REPO_ROOT/examples/releases.json"
# Zips go in a folder per version; releases.json sits at the root, where
# kReleasesURL in examples/common/objc/MagentaUpdateChecker.mm points.
RELEASE_ROOT="gs://magenta-rt-public/magenta-rt-apps"
BUILD_VERSION=$(sed -n 's/^set(MAGENTART_VERSION "\(.*\)")$/\1/p' "$REPO_ROOT/CMakeLists.txt")
RELEASES_VERSION=$(plutil -extract releases.0.version raw -o - "$RELEASES_JSON")
if [ "$BUILD_VERSION" != "$RELEASES_VERSION" ]; then
    echo "ERROR: MAGENTART_VERSION ($BUILD_VERSION) doesn't match the first release in examples/releases.json ($RELEASES_VERSION)."
    echo "Add this release, with its notes, at the top of releases.json before packaging."
    exit 1
fi

echo "================================================================================"
echo "Building, Notarizing, and packaging MRT2 for web distribution..."
echo "Build directory:  $BUILD_DIR"
echo "Output directory: $OUT_DIR"
echo "Parallel jobs:    $CORES"
echo "================================================================================"

# Ensure clean output and staging directories
mkdir -p "$OUT_DIR"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

# Ensure deployment parent directories exist before trying to write to them
mkdir -p "$HOME/Documents/Max 9/Library"
mkdir -p "$HOME/Documents/Pd/externals"
mkdir -p "$HOME/Library/Application Support/SuperCollider/Extensions"

# 1. Build and notarize all required targets via notarize-all.sh
if [ -n "$KEYCHAIN_PROFILE" ]; then
    echo "--------------------------------------------------------------------------------"
    echo "Running notarization for all targets..."
    echo "--------------------------------------------------------------------------------"
    bash "$SCRIPT_DIR/notarize-all.sh" --keychain-profile "$KEYCHAIN_PROFILE"
    echo "✓ Notarization completed successfully!"
else
    echo "--------------------------------------------------------------------------------"
    echo "No keychain profile provided. Running unnotarized build..."
    echo "--------------------------------------------------------------------------------"
    bash "$SCRIPT_DIR/build-all.sh" all
    echo "✓ Unnotarized build completed successfully!"
fi
echo ""

# Source paths of built/deployed files
APP_DIR="$HOME/Applications"
COLLIDER_APP="$APP_DIR/MRT2 - Collider.app"
JAM_APP="$APP_DIR/MRT2 - Jam.app"
STANDALONE_APP="$APP_DIR/MRT2.app"
AU_APP="$APP_DIR/MRT2 (AU).app"
HELLO_A2A_APP="$APP_DIR/MRT3 - Hello A2A.app"
HELLO_A2A_AU_APP="$APP_DIR/MRT3 - Hello A2A (AU).app"

MAX_EXTERNAL="$HOME/Documents/Max 9/Library/mrt2~.mxo"
PD_EXTERNAL="$HOME/Documents/Pd/externals/mrt2~"
SC_EXTERNAL="$HOME/Library/Application Support/SuperCollider/Extensions/MRT2"

# Helper to verify files exist before zipping
verify_exists() {
    local path=$1
    local name=$2
    if [ ! -e "$path" ]; then
        echo "ERROR: $name not found at '$path'."
        echo "Did the build target run successfully?"
        exit 1
    fi
}

echo "================================================================================"
echo "Creating ZIP files..."
echo "================================================================================"

# --- 1. MRT2 - Collider.zip ---
echo "Creating: MRT2 - Collider.zip..."
verify_exists "$COLLIDER_APP" "MRT2 - Collider App"
rm -f "$OUT_DIR/MRT2 - Collider.zip"
ditto -c -k --keepParent "$COLLIDER_APP" "$OUT_DIR/MRT2 - Collider.zip"
echo "✓ Created MRT2 - Collider.zip"

# --- 2. MRT2 - Jam.zip ---
echo "Creating: MRT2 - Jam.zip..."
verify_exists "$JAM_APP" "MRT2 - Jam App"
rm -f "$OUT_DIR/MRT2 - Jam.zip"
ditto -c -k --keepParent "$JAM_APP" "$OUT_DIR/MRT2 - Jam.zip"
echo "✓ Created MRT2 - Jam.zip"

# --- 3. MRT2 (Plugin & App).zip ---
echo "Creating: MRT2 (Plugin & App).zip..."
verify_exists "$STANDALONE_APP" "MRT2 Standalone App"
verify_exists "$AU_APP" "MRT2 AU Host App"

STAGE_PLUGIN_APP="$STAGE_DIR/plugin_app"
mkdir -p "$STAGE_PLUGIN_APP"
ditto "$STANDALONE_APP" "$STAGE_PLUGIN_APP/MRT2.app"
ditto "$AU_APP" "$STAGE_PLUGIN_APP/MRT2 (AU).app"

rm -f "$OUT_DIR/MRT2 (Plugin & App).zip"
ditto -c -k "$STAGE_PLUGIN_APP" "$OUT_DIR/MRT2 (Plugin & App).zip"
echo "✓ Created MRT2 (Plugin & App).zip"

# --- 4. MRT2 Bundle.zip ---
echo "Creating: MRT2 Bundle.zip..."
verify_exists "$JAM_APP" "MRT2 - Jam App"
verify_exists "$COLLIDER_APP" "MRT2 - Collider App"
verify_exists "$AU_APP" "MRT2 AU Host App"

STAGE_BUNDLE="$STAGE_DIR/bundle"
mkdir -p "$STAGE_BUNDLE/AudioUnit"
ditto "$JAM_APP" "$STAGE_BUNDLE/MRT2 - Jam.app"
ditto "$COLLIDER_APP" "$STAGE_BUNDLE/MRT2 - Collider.app"
ditto "$AU_APP" "$STAGE_BUNDLE/AudioUnit/MRT2 (AU).app"

rm -f "$OUT_DIR/MRT2 Bundle.zip"
ditto -c -k "$STAGE_BUNDLE" "$OUT_DIR/MRT2 Bundle.zip"
echo "✓ Created MRT2 Bundle.zip"

# --- 5. CreativeCodeExternals.zip ---
echo "Creating: CreativeCodeExternals.zip..."
verify_exists "$MAX_EXTERNAL" "Max MSP External"
verify_exists "$PD_EXTERNAL" "Pure Data External"
verify_exists "$SC_EXTERNAL" "SuperCollider UGen"

STAGE_EXTERNALS="$STAGE_DIR/CreativeCodeExternals"
mkdir -p "$STAGE_EXTERNALS/max"
mkdir -p "$STAGE_EXTERNALS/pd"
mkdir -p "$STAGE_EXTERNALS/sc"

# Copy externals directly instead of zipping them individually
echo "  Staging Max files..."
verify_exists "$REPO_ROOT/examples/max/mrt2~.maxhelp" "Max Help Patch"
verify_exists "$REPO_ROOT/examples/max/README.md" "Max README"
ditto "$MAX_EXTERNAL" "$STAGE_EXTERNALS/max/mrt2~.mxo"
cp "$REPO_ROOT/examples/max/mrt2~.maxhelp" "$STAGE_EXTERNALS/max/mrt2~.maxhelp"
cp "$REPO_ROOT/examples/max/README.md" "$STAGE_EXTERNALS/max/README.md"

echo "  Staging Pd files..."
verify_exists "$REPO_ROOT/examples/pd/README.md" "Pd README"
ditto "$PD_EXTERNAL" "$STAGE_EXTERNALS/pd"
cp "$REPO_ROOT/examples/pd/README.md" "$STAGE_EXTERNALS/pd/README.md"

echo "  Staging SuperCollider files..."
verify_exists "$REPO_ROOT/examples/sc/README.md" "SC README"
ditto "$SC_EXTERNAL" "$STAGE_EXTERNALS/sc"
cp "$REPO_ROOT/examples/sc/README.md" "$STAGE_EXTERNALS/sc/README.md"

echo "  Staging root INSTALL.md..."
verify_exists "$REPO_ROOT/examples/max/INSTALL.md" "Max INSTALL.md"
cp "$REPO_ROOT/examples/max/INSTALL.md" "$STAGE_EXTERNALS/INSTALL.md"

rm -f "$OUT_DIR/CreativeCodeExternals.zip"
ditto -c -k --keepParent "$STAGE_EXTERNALS" "$OUT_DIR/CreativeCodeExternals.zip"
echo "✓ Created CreativeCodeExternals.zip"

# --- 6. MRT3 - Hello A2A.zip ---
echo "Creating: MRT3 - Hello A2A.zip..."
verify_exists "$HELLO_A2A_APP" "MRT3 - Hello A2A App"
rm -f "$OUT_DIR/MRT3 - Hello A2A.zip"
ditto -c -k --keepParent "$HELLO_A2A_APP" "$OUT_DIR/MRT3 - Hello A2A.zip"
echo "✓ Created MRT3 - Hello A2A.zip"

# --- 7. MRT3 - Hello A2A (AU).zip ---
echo "Creating: MRT3 - Hello A2A (AU).zip..."
verify_exists "$HELLO_A2A_AU_APP" "MRT3 - Hello A2A (AU) Host App"
verify_exists "$REPO_ROOT/examples/hello_a2a/auv3/INSTALL.md" "Hello A2A AU INSTALL.md"

STAGE_HELLO_A2A_AU="$STAGE_DIR/hello_a2a_au"
mkdir -p "$STAGE_HELLO_A2A_AU"
ditto "$HELLO_A2A_AU_APP" "$STAGE_HELLO_A2A_AU/MRT3 - Hello A2A (AU).app"
cp "$REPO_ROOT/examples/hello_a2a/auv3/INSTALL.md" "$STAGE_HELLO_A2A_AU/INSTALL.md"

rm -f "$OUT_DIR/MRT3 - Hello A2A (AU).zip"
ditto -c -k "$STAGE_HELLO_A2A_AU" "$OUT_DIR/MRT3 - Hello A2A (AU).zip"
echo "✓ Created MRT3 - Hello A2A (AU).zip"

# Clean up staging
rm -rf "$STAGE_DIR"

echo "================================================================================"
echo "✓ All 7 ZIP packages successfully created in: $OUT_DIR"
ls -la "$OUT_DIR"/*.zip
echo ""
echo "Next step: Upload these ZIP files to Google Cloud Storage:"
echo "  gcloud storage cp \"$OUT_DIR\"/*.zip $RELEASE_ROOT/$BUILD_VERSION/"
echo ""
echo "Then, once the ZIPs are up, tell existing installs about the release:"
echo "  gcloud storage cp --cache-control=\"no-cache\" \"$RELEASES_JSON\" $RELEASE_ROOT/releases.json"
echo "================================================================================"
