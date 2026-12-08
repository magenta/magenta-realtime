# Audio-to-audio (A2A)

The `mrt3_base` model listens to an input track and generates an accompaniment for it in real time, one 40 ms frame of output per 40 ms of input. You steer it with a text (or audio) style prompt, a target role and classifier-free guidance (CFG) scales.

## Setup

```bash
mrt models init --a2a            # MusicCoCa and SpectroStream resources
mrt models download mrt3_base --a2a  # exported .mlxfn model
```

## Command line

```bash
mrt mlx generate --input-audio song.wav --prompt "flute" --role bass -o out.wav
```

`--input-audio` implies `--use-a2a`. Without `--duration` the whole track is used. Options:

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--prompt` | `disco funk` | Text style prompt (MusicCoCa) |
| `--role` | masked | Target role: `bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other`, `bass+drums+other` |
| `--temperature` | 1.0 | Sampling temperature |
| `--top-k` | 30 | Top-k sampling threshold |
| `--cfg-musiccoca` | 1.4 | Style guidance |
| `--cfg-audio` | 0.6 | Input-audio guidance |
| `--cfg-role` | 3.6 | Role guidance |

## Python

```python
from magenta_rt import MagentaRTA2AMlxfn, audio
from magenta_rt.mlx.spectrostream.encode import SAMPLE_RATE, load_audio

mrt = MagentaRTA2AMlxfn(
    size="mrt3_base",
    temperature=1.0,
    top_k=30,
    cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
)
style = mrt.embed_style("flute", use_mapper=True)

track = audio.Waveform(load_audio("song.wav"), SAMPLE_RATE)  # 48 kHz stereo
output, state = mrt.generate(track, style=style, role="bass")
output.write("out.wav")
```

`generate()` takes the input as a 48 kHz `audio.Waveform` (encoded to SpectroStream tokens on the fly) or as pre-encoded tokens of shape `(num_frames, num_rvq)`. It returns the output waveform and an `A2AStreamState`.

### Streaming

Pass the returned state back in to continue the stream. Chunks can have any length; leftover samples carry over to the next call. Prompt, role and CFG scales can change between calls:

```python
state = None
for chunk in chunks:  # audio.Waveform chunks at 48 kHz
    out, state = mrt.generate(chunk, style=style, role="drums", state=state)
```

Feeding a track in chunks gives the same output as one call on the whole track. With waveform input, the output is one frame (40 ms) behind the input, the SpectroStream encoder's delay.

### Other arguments

- `forced_silence_sec` (default 0.0): the output is forced to silence at the start of a stream.
- `style_rvq_levels` (default 6): style tokens beyond this RVQ level are masked, as in the evaluation setup. `None` keeps all 12.
- `style` also accepts MusicCoCa tokens, and `embed_style` accepts an audio clip (`audio.Waveform`) as well as text.
- `frames=N` without `input_audio` generates with the audio input masked.

## Encoding input tracks ahead of time

```bash
python scripts/encode_input_audio.py song.wav -o song_ss_tokens.npy
```

The tokens can be passed to `generate()` instead of the waveform.

## Examples

- [`notebooks/mrt3_inference_demo.ipynb`](https://github.com/magenta/magenta-realtime/blob/main/notebooks/mrt3_inference_demo.ipynb): whole track and chunked streaming with a role change.
- [`examples/python/a2a_file_to_file.py`](https://github.com/magenta/magenta-realtime/blob/main/examples/python/a2a_file_to_file.py): WAV in, WAV out.
- [`examples/python/a2a_live.py`](https://github.com/magenta/magenta-realtime/blob/main/examples/python/a2a_live.py): live accompaniment of an audio input, with an input level meter and `--input-gain-db` (needs `pip install sounddevice` and headphones).
