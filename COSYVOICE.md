# CosyVoice 3 inference

CosyVoice runs in its own environment; it does not replace or modify the working XTTS environment. The source checkout is `cosyvoice_src/`, the inference environment is `cosyvoice_src/.cosyvoice-venv/`, and the selected checkpoint is `models/cosyvoice3/`.

## Download model assets

XTTS-v2 downloads its model the first time `generate_tts.py` runs. Review and
accept the model terms when prompted. For CosyVoice 3, first prepare the
separate environment described below, then download the pinned upstream
checkpoint (about 5.1 GiB) into the path expected by the inference script:

```bash
cosyvoice_src/.cosyvoice-venv/bin/python -m pip install huggingface_hub
HF_HOME=.hf_cache cosyvoice_src/.cosyvoice-venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    revision="29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
    local_dir="models/cosyvoice3",
)
PY
```

The optional HuBERT checkpoint used by RVC can be downloaded from its pinned
source:

```bash
mkdir -p models
curl --fail --location --retry 3 \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/hubert_base.pt \
  --output models/hubert_base.pt
```

Model files are excluded from Git. Check their licenses and provenance in
[models/ASSET_SOURCES.md](models/ASSET_SOURCES.md) before downloading or using
them; use only authorized reference recordings.

## Generate speech

From the project root, run:

```bash
cosyvoice_src/.cosyvoice-venv/bin/python generate_cosyvoice.py \
  --text "Sí, capitán. Estamos listos." \
  --reference voices/voice.wav \
  --instruct "You are a helpful assistant. Speak Spanish warmly and clearly, with an upbeat, expressive tone." \
  --speed 1.0 \
  --output cosyvoice_spanish.wav
```

Use a short, clear reference recording of a voice you own or have permission to use. `--instruct` controls delivery in natural language; the CLI wraps it in CosyVoice 3's required chat-style assistant prefix and prompt-end marker. Try descriptions such as “Speak slowly and calmly, with a gentle tone” or “Speak excitedly and quickly.” `--speed` is a numeric generation-rate factor (`1.0` normal; accepted range `0.5–2.0`). The model's language coverage includes English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean, and Chinese. Output is mono PCM WAV at 24 kHz.

## Post-generation audio effects

These are signal-processing controls, separate from the natural-language delivery instruction:

- `--pitch 3`: shift pitch up 3 semitones; negative values lower it. Range is `-12` to `+12`. This preserves duration, unlike changing playback sample rate.
- `--tone warm|bright|dark|telephone`: apply broad EQ. This changes frequency balance/timbre, not who the voice sounds like.
- `--distortion 0.25`: add soft-clipping distortion. Range is `0` (off) to `1` (strong).

Example:

```bash
cosyvoice_src/.cosyvoice-venv/bin/python generate_cosyvoice.py \
  --text "Sí, capitán. Estamos listos." \
  --reference voices/voice.wav \
  --instruct "Speak Spanish clearly, with an upbeat and energetic delivery." \
  --speed 1.1 --pitch 2 --tone bright --distortion 0.15 \
  --output edited_voice.wav
```

Start with subtle changes and listen between runs. Pitch shifting and EQ can introduce artifacts, especially at large settings; distortion changes the sound but does not improve intelligibility. Keep `--tone neutral`, `--pitch 0`, and `--distortion 0` for the unprocessed default.

## Experimental one-voice blend

CosyVoice does not expose a supported voice-morphing control. The CLI offers an experimental approximation by linearly interpolating the two extracted speaker embeddings:

```bash
cosyvoice_src/.cosyvoice-venv/bin/python generate_cosyvoice.py \
  --text "Hello from the blended voice." \
  --reference voices/person_a.wav \
  --reference-2 voices/person_b.wav \
  --blend 0.5 \
  --instruct "Speak clearly and naturally." \
  --output blended.wav
```

`--blend 0` uses the first embedding; `--blend 1` uses the second; values between them interpolate. This is experimental and may not sound like a perceptual midpoint. The first reference still supplies the speech tokens, acoustic prompt, and prosody context, so use similar language/content/recording quality for both samples. Only use recordings you own or have permission to use. For consistency, keep each sample clean, single-speaker, and a few seconds long.

Cycle-to-cycle vocal jitter is not currently implemented. It is a low-level phonation feature, not equivalent to ordinary pitch shifting or vibrato; a convincing, controllable jitter effect requires a dedicated source-filter/vocal-synthesis stage. Avoid claiming exact control over jitter from natural-language instructions. The embedding blend was smoke-tested using the same reference for both inputs; perceptual results with two different speakers are experimental and should be listened to and adjusted.

The CLI is standalone, so it reloads the model on each run. It currently selects visible CUDA device 0. Performance and supported GPU architectures depend on the PyTorch build, driver, and hardware.

## Environment setup record

- Python 3.10
- PyTorch/torchaudio 2.3.1 with CUDA 12.1 was used for the tested setup.
- Minimal pinned inference dependencies: `cosyvoice-requirements.txt`; DeepSpeed, TensorRT, training, and web-demo dependencies are intentionally excluded.
- CosyVoice source and Matcha-TTS submodule are checked out under `cosyvoice_src/`.
- Checkpoint source, revision, and license are recorded in [models/ASSET_SOURCES.md](models/ASSET_SOURCES.md).
- Hugging Face, ModelScope, PyTorch, and general caches are configured under the project tree.

To recreate this environment from the project root, first clone the source checkout with its Matcha-TTS submodule, then create a separate Python 3.10 venv at `cosyvoice_src/.cosyvoice-venv`. Install `torch==2.3.1+cu121` and `torchaudio==2.3.1+cu121` from the PyTorch CUDA 12.1 wheel index before installing the rest. Preinstall `setuptools==80.9.0` and `numpy==1.26.4`, then install `cosyvoice-requirements.txt` with build isolation disabled; this is needed because the upstream pinned Whisper and pyworld releases omit build-time declarations. These pins describe one tested setup and may need adjustment for other platforms.

CosyVoice's optional WeText text-normalization assets may not be available in every environment. If the frontend cannot be loaded, the model may use a fallback; verify number and abbreviation handling for your language and setup.

## License and data handling

The model card and source code declare Apache-2.0; review the linked notices before redistribution or commercial deployment. Use only authorized reference recordings. Local audio, model weights, caches, and generated WAV files are ignored by Git. Keep backups of any local assets you need.
