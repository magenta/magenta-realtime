# Magenta RealTime model cards

Magenta RealTime is a family of open-weights models for real-time music generation. Each model has its own card:

| Model | Registry name | What it does | Card |
| :--- | :--- | :--- | :--- |
| Magenta RealTime 2 (MIDI) | `mrt2_base`, `mrt2_small` | Generates music continuously, steered by text or audio style prompts and MIDI | [MODEL-MRT2.md](MODEL-MRT2.md) |
| Magenta RealTime 3 (audio-to-audio) | `mrt3_base` | Listens to an input track and generates an accompaniment for it in real time, steered by a style prompt and a target role | [MODEL-MRT3.md](MODEL-MRT3.md) |

Both models share the SpectroStream audio codec and the MusicCoCa style model.
