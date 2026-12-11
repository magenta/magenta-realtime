# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Play MRT2 live from a computer or MIDI keyboard with the PyTorch backend.

Runs on any GPU PyTorch supports (tested on Windows 11 + AMD RX 9060 XT via
ROCm 7.2), not just Apple Silicon. A small window lets you type a style
prompt, play notes, and steer the music while it streams.

Usage:

    pip install "magenta-rt[torch]" sounddevice mido python-rtmidi
    mrt models init && mrt checkpoints download mrt2_small
    python examples/python/torch_jam.py          # add --fp32 for float32

Controls (click the window first):

    A W S E D F T G Y H U J K O L P ;   piano keys (C up to E)
    Z / X                              octave down / up
    Esc                                release all notes

Any connected MIDI keyboard is picked up automatically. Separate prompts with
';' to blend them (e.g. "techno; ambient pads"). Defaults (temperature 1.1,
top-k 50, guidance 1.6 / 2.4 / 4.0) follow the macOS apps.
"""
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import sounddevice as sd
import torch

from magenta_rt.torch import MagentaRTTorch, StreamingEngine, build_conditioning

BUFFER_CHUNKS = 3  # 40 ms chunks queued ahead of playback (latency vs. safety)
KEYMAP = {k: i for i, k in enumerate("awsedftgyhujkolp;")}
IDLE, ONSET, SUSTAIN, ONSET_RELEASED = 0, 1, 2, 3


class NoteTracker:
  """Latching note states, as in magenta-realtime core/src/midi_note_tracker."""

  def __init__(self):
    self.s = [IDLE] * 128
    self.lock = threading.Lock()

  def on(self, p):
    with self.lock:
      self.s[p] = ONSET

  def off(self, p):
    with self.lock:
      if self.s[p] == ONSET:
        self.s[p] = ONSET_RELEASED
      elif self.s[p] == SUSTAIN:
        self.s[p] = IDLE

  def all_off(self):
    with self.lock:
      self.s = [IDLE] * 128

  def frame_tokens(self, follow, onset_mode=False, unmask_width=0):
    """Advance once per frame; returns 128 pianoroll tokens (-1 = free)."""
    with self.lock:
      states = list(self.s)
      for i, st in enumerate(self.s):
        if st == ONSET:
          self.s[i] = SUSTAIN
        elif st == ONSET_RELEASED:
          self.s[i] = IDLE
    if not follow:
      return None
    toks = [-1] * 128
    active = [i for i, st in enumerate(states) if st != IDLE]
    for i in active:
      for j in range(max(0, i - unmask_width), min(128, i + unmask_width + 1)):
        toks[j] = 0
    for i in active:
      if onset_mode:
        toks[i] = 2 if states[i] in (ONSET, ONSET_RELEASED) else 1
      else:
        toks[i] = 3
    return toks


class Jam:

  def __init__(self, dtype):
    self.params = dict(cfg_musiccoca=1.6, cfg_notes=2.4, cfg_drums=4.0,
                       temperature=1.1, follow_notes=True, drums=True,
                       onset_mode=False)
    self.notes = NoteTracker()
    self.style = None
    self.q = queue.Queue(maxsize=BUFFER_CHUNKS)
    self.running = True
    self.ms = 0.0
    self.underruns = 0
    print("Loading model...")
    self.mrt = MagentaRTTorch("mrt2_small", dtype=dtype)
    self.eng = StreamingEngine(self.mrt, top_k=50)
    self.set_style("lofi hip hop, warm piano")

  # ------------------------------------------------------------ style
  def set_style(self, text, done=None):
    """Prompt; 'a ; b' blends several prompts equally."""
    def work():
      parts = [p.strip() for p in text.split(";") if p.strip()]
      self.style = self.mrt.style_tokens(parts)
      if done:
        done(text)
    threading.Thread(target=work, daemon=True).start()

  # ------------------------------------------------------------ engine
  def gen_loop(self):
    while self.style is None and self.running:
      time.sleep(0.05)
    self.eng.warmup()  # GPU graph capture
    self.eng.reset()
    self.underruns = 0
    while self.running:
      p = self.params
      notes = self.notes.frame_tokens(p["follow_notes"], p["onset_mode"])
      cond = build_conditioning(
          self.style, notes, None if p["drums"] else 0,
          p["cfg_musiccoca"], p["cfg_notes"], p["cfg_drums"])
      self.eng.set_conditioning(cond, p["temperature"])
      t = time.perf_counter()
      chunk = self.eng.next_chunk()
      self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t) * 1000
      chunk = np.clip(chunk * 0.5, -1, 1).astype(np.float32)
      while self.running:
        try:
          self.q.put(chunk, timeout=0.1)
          break
        except queue.Full:
          pass
    if torch.cuda.is_available():
      torch.cuda.synchronize()

  def audio_cb(self, out, frames, t, status):
    try:
      out[:] = self.q.get_nowait()
    except queue.Empty:
      out[:] = 0
      self.underruns += 1


class App:

  def __init__(self, jam):
    self.j = jam
    self.octave = 60
    self.held = {}
    self.release_jobs = {}
    r = self.root = tk.Tk()
    r.title("Magenta RT Jam (PyTorch)")
    r.geometry("560x430")
    f = ttk.Frame(r, padding=12)
    f.pack(fill="both", expand=True)

    ttk.Label(f, text="Style prompt (use ';' to blend):").pack(anchor="w")
    row = ttk.Frame(f)
    row.pack(fill="x", pady=(2, 8))
    self.prompt = ttk.Entry(row)
    self.prompt.insert(0, "lofi hip hop, warm piano")
    self.prompt.pack(side="left", fill="x", expand=True)
    self.prompt.bind("<Return>", lambda e: self.apply_style())
    ttk.Button(row, text="Set style", command=self.apply_style).pack(
        side="left", padx=4)

    for key, label, lo, hi in [
        ("cfg_musiccoca", "Style strength", 0, 5),
        ("cfg_notes", "Note strength", 0, 5),
        ("cfg_drums", "Drum strength", 0, 8),
        ("temperature", "Temperature", 0.5, 2.0)]:
      self.slider(f, key, label, lo, hi)

    opts = ttk.Frame(f)
    opts.pack(fill="x", pady=6)
    self.check(opts, "follow_notes", "Follow my notes")
    self.check(opts, "drums", "Drums")
    self.check(opts, "onset_mode", "Strict onsets")

    self.status = ttk.Label(f, text="", foreground="#555")
    self.status.pack(anchor="w", pady=(8, 0))
    self.keys = ttk.Label(f, text="", font=("Consolas", 10))
    self.keys.pack(anchor="w")
    ttk.Label(f, text="Keys: A W S E D F T G Y H U J K O L P ;   "
              "Z/X octave   Esc all off   (click here first)",
              foreground="#555").pack(anchor="w", pady=(6, 0))

    r.bind("<KeyPress>", self.key_down)
    r.bind("<KeyRelease>", self.key_up)
    r.protocol("WM_DELETE_WINDOW", self.quit)
    self.tick()

  def slider(self, parent, key, label, lo, hi):
    row = ttk.Frame(parent)
    row.pack(fill="x")
    ttk.Label(row, text=label, width=15).pack(side="left")
    val = ttk.Label(row, text=f"{self.j.params[key]:.1f}", width=5)
    var = tk.DoubleVar(value=self.j.params[key])

    def changed(_):
      self.j.params[key] = var.get()
      val.config(text=f"{var.get():.1f}")
    ttk.Scale(row, from_=lo, to=hi, variable=var, command=changed).pack(
        side="left", fill="x", expand=True)
    val.pack(side="left")

  def check(self, parent, key, label):
    var = tk.BooleanVar(value=self.j.params[key])
    ttk.Checkbutton(parent, text=label, variable=var, command=lambda: (
        self.j.params.__setitem__(key, var.get()))).pack(side="left", padx=6)

  def apply_style(self):
    text = self.prompt.get()
    self.status.config(text=f"Embedding '{text}'...")
    self.j.set_style(text, lambda t: print(f"style -> {t}"))
    self.root.focus_set()

  # Windows auto-repeat sends press/release pairs; debounce the release.
  def key_down(self, e):
    if self.root.focus_get() is self.prompt:
      return
    k = e.keysym.lower() if len(e.keysym) == 1 else e.char
    if e.keysym == "Escape":
      self.j.notes.all_off()
      self.held.clear()
      return
    if k in ("z", "x"):
      self.octave = max(24, min(96, self.octave + (12 if k == "x" else -12)))
      return
    if k in KEYMAP:
      job = self.release_jobs.pop(k, None)
      if job:
        self.root.after_cancel(job)
      if k not in self.held:
        p = self.octave + KEYMAP[k]
        self.held[k] = p
        self.j.notes.on(p)

  def key_up(self, e):
    k = e.keysym.lower() if len(e.keysym) == 1 else e.char
    if k in self.held:
      self.release_jobs[k] = self.root.after(30, lambda: self.release(k))

  def release(self, k):
    self.release_jobs.pop(k, None)
    p = self.held.pop(k, None)
    if p is not None:
      self.j.notes.off(p)

  def tick(self):
    names = "C C# D D# E F F# G G# A A# B".split()
    held = " ".join(f"{names[p % 12]}{p // 12 - 1}"
                    for p in sorted(self.held.values()))
    self.keys.config(text=f"Octave C{self.octave // 12 - 1}   Held: {held}")
    if self.j.style is not None:
      self.status.config(
          text=f"GPU {self.j.ms:4.1f} ms / 40 ms frame   "
               f"buffer {self.j.q.qsize()}/{BUFFER_CHUNKS}   "
               f"underruns {self.j.underruns}")
    self.root.after(100, self.tick)

  def quit(self):
    self.j.running = False
    self.root.destroy()


def poll_midi(jam):
  try:
    import mido
  except ImportError:
    return
  opened = {}
  while jam.running:
    for name in mido.get_input_names():
      if name not in opened:
        try:
          opened[name] = mido.open_input(name)
          print("MIDI connected:", name)
        except Exception as e:  # device busy etc.
          print("MIDI open failed:", name, e)
          opened[name] = None
    for port in opened.values():
      if port is None:
        continue
      for msg in port.iter_pending():
        if msg.type == "note_on" and msg.velocity > 0:
          jam.notes.on(msg.note)
        elif msg.type in ("note_off", "note_on"):
          jam.notes.off(msg.note)
    time.sleep(0.002)


def main():
  dtype = torch.bfloat16 if "--fp32" not in sys.argv else torch.float32
  jam = Jam(dtype)
  gen = threading.Thread(target=jam.gen_loop, daemon=True)
  gen.start()
  threading.Thread(target=poll_midi, args=(jam,), daemon=True).start()
  stream = sd.OutputStream(samplerate=48000, channels=2, blocksize=1920,
                           dtype="float32", callback=jam.audio_cb)
  app = App(jam)
  with stream:
    app.root.mainloop()
  jam.running = False
  gen.join(timeout=3)
  # Hard exit: avoids a GPU-runtime teardown hang seen on ROCm/Windows when
  # interpreter shutdown races background threads.
  os._exit(0)


if __name__ == "__main__":
  main()
