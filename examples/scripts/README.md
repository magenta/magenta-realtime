# Example Build and Distribution Scripts

This directory contains shell scripts to automate building, signing, and notarizing the MRT projects on macOS.

For full details on the distribution guidelines, ad-hoc signing vs Developer ID signing, and manual Gatekeeper troubleshooting, see [docs/apps/distributing.md](../../docs/apps/distributing.md).

---

## 1. Local Development Build: `build-all.sh`

This script compiles, codesigns, and deploys all projects, audio host externals, and CLI programs to their respective local folders.

Use this script during local development to quickly compile changes and test them.

### Usage

```bash
bash examples/scripts/build-all.sh [all|mrt2|jam|collider|a2a]
```

The default, `all`, builds everything below; the other modes build only that app (`mrt2` builds both MRT2 apps).

### Targets Built & Deployed

* **macOS Applications** (deployed to `~/Applications`):
  * `MRT2.app` (Standalone)
  * `MRT2 (AU).app` (AUv3 Plugin Host)
  * `MRT2 - Jam.app`
  * `MRT2 - Collider.app`
  * `MRT3 - Hello A2A.app`
* **Audio Host Externals**:
  * **Max MSP**: `mrt~.mxo` (deployed to `~/Documents/Max 9/Library`)
  * **Pure Data**: `mrt~.pd_darwin` (deployed to `~/Documents/Pd/externals/mrt~`)
  * **SuperCollider**: `MRT2.scx` (deployed to `~/Library/Application Support/SuperCollider/Extensions/MRT2`)
* **CLI Executables** (built inside `build/examples/`):
  * `hello_mrt2`

---

## 2. UI Development: `dev-all.sh`

This script starts each app's Vite dev server, then opens the installed app from `~/Applications`. The app loads its UI from the dev server, so UI changes appear live without rebuilding. Native changes still need `build-all.sh`. Press Ctrl+C to stop the servers and quit the apps.

### Usage

```bash
bash examples/scripts/dev-all.sh [all|mrt2|jam|collider|a2a] [--log] [--servers-only]
```

* `all` *(default)*: Launches the apps without loading a model, to save memory.
* `--log`: Runs the app's binary directly so its console output shows. Pick one app; it can't be used with `all`.
* `--servers-only`: Starts the dev servers without launching the apps.

---

## 3. Release Distribution & Notarization: `notarize-all.sh`

This script builds, signs with Hardened Runtime, and submits all projects to Apple's Notary service to prepare them for distribution to other macOS users. Once notarization is complete, it packages them into ready-to-distribute `.zip` archives.

For prerequisites, usage, and outputs, see [docs/apps/distributing.md](../../docs/apps/distributing.md).
