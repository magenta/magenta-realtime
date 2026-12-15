# Installing the MRT3 - Hello A2A Audio Unit (AUv3)

Follow these steps to register the plugin with macOS and load it in your DAW.

---

## 1. Installation & Registration

macOS records where the plugin extension (`.appex`) is the first time its host app, `MRT3 - Hello A2A (AU).app`, is opened. If you move the app *after* opening it, macOS loses track of the plugin or registers it twice, and the plugin fails to load in your DAW.

### Step-by-Step Installation:
1. **Move `MRT3 - Hello A2A (AU).app` to a permanent location** (we recommend `/Applications` or your user's `~/Applications` folder). **Do this first**, before opening the app.
2. **Open `MRT3 - Hello A2A (AU).app` once** to register the Audio Unit extension inside it.
3. **Important for updates:** whenever you update the plugin, replace the old app at the exact same path, then open the new app once to refresh the registration.

### Troubleshooting Registration (`pluginkit`)

If the plugin doesn't appear in your DAW, the macOS registration database may be stale or point to an old location. You can inspect and clean it from the terminal:

1. **List the registered plugin paths:**
   ```bash
   pluginkit -mAv | grep -i hello_a2a
   ```
2. **Remove stale or incorrect paths:**
   If you see duplicate or old paths, unregister each one by its path:
   ```bash
   pluginkit -r "/path/to/old/stale/HelloA2A_AU.appex"
   ```
3. **Register the new path manually:**
   ```bash
   pluginkit -a "/Applications/MRT3 - Hello A2A (AU).app/Contents/PlugIns/HelloA2A_AU.appex"
   ```

---

## 2. Using the Plugin

* **Finding it:** MRT3 - Hello A2A is an **audio effect**, listed under **Audio Units → Google → MRT3 - Hello A2A**. Make sure your DAW scans for **Audio Unit v3 (AUv3)** plugins.
  * *Ableton Live:* you may need to turn on "Use Audio Units v3" in Settings → Plug-ins.
* **Models:** the plugin uses the same models and resources as the MRT3 - Hello A2A app (in `~/Documents/Magenta/magenta-rt-v3`). If none are downloaded yet, it offers to download them, as the app does.
* **Input and output:** the track's audio is what the model hears, and the plugin outputs only the generated audio. Your DAW does the routing, so the app's device and channel menus are hidden. To keep hearing your own part, put the plugin on an aux or return track fed by a send.
* **Play:** the plugin plays when your DAW plays and stops when it stops. You can also start it with its own Play button, e.g. to jam with input monitoring while the DAW is stopped.
* **MIDI and automation:** the controls you can MIDI-map in the app are plugin parameters, so map MIDI to them, or automate them, in your DAW. The MIDI Map button is hidden.
  * *Ableton Live:* to add a control to the plugin's parameters, click **Configure** in the plugin's title bar, then move or click that control in the plugin's window.
  * **Knobs:** Temperature, Top-K, Coherence, Style strength, Input strength, Role strength, Input gain and Output gain, with the same values and ranges as in the app. **Mirror** goes from 0 to 100, as on its knob. **Coarse Style** and **Fine Style** go from 1 (the prompt) to 0 (the input), as on their knobs, and take effect while Mirror steers them (Improved Mirror, with a model that supports it).
  * **Play:** on plays and off stops, so a momentary button plays while held, and a Live note mapping plays and stops on alternate presses. It also shows whether the plugin is playing.
  * **Auto, Drums, Bass and Other roles** are on while their Active Roles button is lit: turning one on or off sets that role, and they follow the buttons however the roles change. As in the app, Auto is on when no other role is.
  * **Reset, Next preset and Previous preset** act each time they turn on. A momentary MIDI button acts on every press; a Live note mapping turns them on and off on alternate presses, so it acts on every other one. Next and Previous preset step through the presets in the tab the plugin shows (the built-in presets or **Custom**), round from either end.
  * *Ableton Live:* to add Next preset or Previous preset in Configure mode, select the preset just below or above the selected one.
* **Timing:**
  * **Live playing through the DAW:** calibrate as in the app, or tune **Offset** by ear. A calibration needs the plugin's output to reach its input, e.g. speakers and a mic on a monitored track.
  * **Pre-recorded tracks:** set **Offset** to 112 ms or more (up to 240 ms). The plugin then reports its latency, and your DAW's delay compensation keeps the output in time with the other tracks.
* **Bypass:** bypassing the plugin passes the track's dry audio straight through while keeping the model listening in the background so it picks up in context when un-bypassed. Note that the model still uses GPU while bypassed, and at Offset > 112 ms the dry pass-through is undelayed relative to the DAW's delay compensation.
* **Sample rate and buffer size:** any sample rate works; the plugin converts to and from the model's 48 kHz. Use a buffer size of 1024 samples or less. Larger buffers need a larger virtual capacity (Developer Drawer, ⌘⇧D), which is saved with your project.
* **Saving with your project:** the model, prompt (presets and text prompts), preset tab, Mirror, virtual capacity and settings are saved with your DAW project. Audio-file prompts are not; load them again after reopening a project.
* **Recording and bouncing:** record or bounce the output with your DAW, in real time; the app's Save Audio button is hidden. Offline (faster than real time) bounces aren't supported.

---

## 3. Reporting Issues

If you run into bugs, performance problems or crashes, please report them at:
👉 https://github.com/magenta/magenta-realtime/issues
