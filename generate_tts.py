"""Generate a WAV with XTTS-v2 using an authorized reference voice clip.

First run downloads XTTS-v2 weights. Coqui's model license prompt is left enabled.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / ".cache"
os.environ.setdefault("TTS_HOME", str(CACHE_DIR / "coqui"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(CACHE_DIR / "huggingface" / "hub"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR / "xdg"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.pop("TRANSFORMERS_CACHE", None)

import soundfile as sf
from tts_module import TTSModule


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="3–22 second recording of a voice you own or have permission to use",
    )
    parser.add_argument("--language", default="en", help="XTTS language code (default: en)")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech rate: 1.0 is normal, below 1 is slower, above 1 is faster (0.5–2.0)",
    )
    parser.add_argument("--output", type=Path, default=Path("tts_output.wav"))
    parser.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0)")
    args = parser.parse_args()

    if not args.reference.is_file():
        parser.error(f"Reference recording not found: {args.reference}")

    try:
        tts = TTSModule(device=args.device)
        tts.initialize()
        audio, sample_rate = tts.synthesize(
            text=args.text,
            reference_audio_path=args.reference,
            language=args.language,
            speed=args.speed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, audio, sample_rate, subtype="PCM_16")
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"TTS failed: {type(exc).__name__}: {exc}\n")

    print(f"Wrote {args.output} ({len(audio) / sample_rate:.2f}s at {sample_rate} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
