# Voice AI Studio

Speech-generation and voice-conversion experiments with XTTS-v2, CosyVoice 3,
and an experimental RVC pipeline. The repository contains the wrapper code and
notes; model checkpoints, reference recordings, generated audio, and upstream
source checkouts are not included.

## What is here

- `generate_tts.py` / `tts_module.py`: XTTS-v2 inference.
- `generate_cosyvoice.py`: CosyVoice 3 inference with optional audio effects
  and experimental speaker-embedding interpolation.
- `main.py` / `v2v_module.py`: FastAPI endpoints and RVC inference components.
- `audio_effects.py` / `speaker_blend.py`: post-processing and experimental
  embedding interpolation.
- `models/ASSET_SOURCES.md`: provenance and licensing notes for model assets.

## Requirements and assets

The GPU libraries and model frameworks are large and hardware-dependent.
Install PyTorch for your platform first, then use the relevant dependency
manifest. CosyVoice uses its own upstream source checkout and environment; see
[COSYVOICE.md](COSYVOICE.md) before running that workflow.

The code expects model files under `models/` and an upstream CosyVoice checkout
under `cosyvoice_src/`. These are deliberately excluded from Git. Follow
[models/ASSET_SOURCES.md](models/ASSET_SOURCES.md) and each upstream model card
to obtain permitted assets. Do not commit model weights, voice recordings,
credentials, or generated audio.

## Examples

XTTS-v2:

```bash
python generate_tts.py \
  --text "Hello there." \
  --reference voices/authorized-reference.wav \
  --output outputs/tts.wav
```

CosyVoice 3 (after preparing its separate environment and model assets):

```bash
cosyvoice_src/.cosyvoice-venv/bin/python generate_cosyvoice.py \
  --text "Hello there." \
  --reference voices/authorized-reference.wav \
  --output outputs/cosyvoice.wav
```

The reference recording must be yours or used with the speaker's explicit
permission. Review the model terms before use; model licenses are separate from
the original code in this repository. No license has been selected for the
original files.

## Scope

These are research and local-inference examples, not a production-ready hosted
service. Protect any API instance, model files, and voice data appropriately.
