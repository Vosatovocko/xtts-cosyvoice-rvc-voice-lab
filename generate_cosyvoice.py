"""Generate speech with CosyVoice 3 using an authorized reference voice.

Run this script with the separate cosyvoice_src/.cosyvoice-venv environment.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "cosyvoice3"
COSYVOICE_SRC = ROOT / "cosyvoice_src"

# Keep model/tokenizer downloads and caches on the requested project mount.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".hf_cache" / "hub"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / ".modelscope_cache"))
os.environ.pop("TRANSFORMERS_CACHE", None)

# CosyVoice uses source-tree imports plus the Matcha-TTS submodule.
sys.path.insert(0, str(COSYVOICE_SRC))
sys.path.insert(0, str(COSYVOICE_SRC / "third_party" / "Matcha-TTS"))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from audio_effects import apply_audio_effects  # noqa: E402
from speaker_blend import interpolate_speaker_embeddings  # noqa: E402
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
from modelscope.hub.api import ModelScopeConfig  # noqa: E402

# ModelScope keeps credentials separately from its model cache; redirect that
# per-user path too because the server account's home quota is exhausted.
ModelScopeConfig.path_credential = str(ROOT / ".modelscope_cache" / "credentials")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Short clear reference recording of a voice you own or may use",
    )
    parser.add_argument(
        "--reference-2",
        type=Path,
        help="Optional second authorized voice sample for experimental timbre blending",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=0.5,
        help="Secondary speaker weight when --reference-2 is set (0=first voice, 1=second)",
    )
    parser.add_argument(
        "--instruct",
        default="You are a helpful assistant. Speak naturally and clearly.",
        help="Natural-language delivery instruction (emotion, style, speed, volume, etc.)",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Rate factor; 1.0 is normal")
    parser.add_argument(
        "--pitch",
        type=float,
        default=0.0,
        help="Post-process pitch shift in semitones (-12 to 12; does not change duration)",
    )
    parser.add_argument(
        "--tone",
        choices=("neutral", "warm", "bright", "dark", "telephone"),
        default="neutral",
        help="Broad EQ tone preset (does not change speaker identity)",
    )
    parser.add_argument(
        "--distortion",
        type=float,
        default=0.0,
        help="Soft-clipping amount from 0 (off) to 1 (strong effect)",
    )
    parser.add_argument("--output", type=Path, default=Path("cosyvoice_output.wav"))
    args = parser.parse_args()

    if not args.reference.is_file():
        parser.error(f"Reference recording not found: {args.reference}")
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0")
    if not 0.0 <= args.blend <= 1.0:
        parser.error("--blend must be between 0 and 1")
    if args.reference_2 is not None and not args.reference_2.is_file():
        parser.error(f"Second reference recording not found: {args.reference_2}")
    for required in ("cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx"):
        if not (MODEL_DIR / required).is_file():
            parser.error(f"CosyVoice model asset is missing: {MODEL_DIR / required}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; this server setup expects a CUDA-capable GPU.")

    instruct = args.instruct.strip()
    # CosyVoice 3's instruct2 prompts are chat-style. Without the assistant
    # prefix and boundary token, the model may read the instruction aloud as
    # ordinary prompt text instead of treating it as delivery guidance.
    if not instruct.lower().startswith("you are a helpful assistant."):
        instruct = f"You are a helpful assistant. {instruct}"
    if not instruct.endswith("<|endofprompt|>"):
        instruct += "<|endofprompt|>"

    try:
        model = AutoModel(model_dir=str(MODEL_DIR))
        if args.reference_2 is not None:
            embedding_a = model.frontend._extract_spk_embedding(str(args.reference))
            embedding_b = model.frontend._extract_spk_embedding(str(args.reference_2))
            embedding_mix = interpolate_speaker_embeddings(
                embedding_a,
                embedding_b,
                args.blend,
            )
            chunks = []
            text_chunks = model.frontend.text_normalize(args.text, split=True)
            for text_chunk in text_chunks:
                model_input = model.frontend.frontend_zero_shot(
                    text_chunk,
                    instruct,
                    str(args.reference),
                    model.sample_rate,
                    "",
                )
                model_input["llm_embedding"] = embedding_mix
                model_input["flow_embedding"] = embedding_mix
                # CosyVoice instruct2 conditions the LLM on instruction text,
                # not on the reference transcript tokens.
                del model_input["llm_prompt_speech_token"]
                del model_input["llm_prompt_speech_token_len"]
                for item in model.model.tts(**model_input, stream=False, speed=args.speed):
                    chunks.append(item["tts_speech"].detach().cpu())
        else:
            chunks = [
                item["tts_speech"].detach().cpu()
                for item in model.inference_instruct2(
                    tts_text=args.text,
                    instruct_text=instruct,
                    prompt_wav=str(args.reference),
                    stream=False,
                    speed=args.speed,
                )
            ]
        if not chunks:
            raise RuntimeError("CosyVoice returned no audio chunks")
        audio = torch.cat(chunks, dim=-1).squeeze().numpy()
        audio = apply_audio_effects(
            audio,
            model.sample_rate,
            pitch_semitones=args.pitch,
            tone=args.tone,
            distortion=args.distortion,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, audio, model.sample_rate, subtype="PCM_16")
    except Exception as exc:
        parser.exit(1, f"CosyVoice synthesis failed: {type(exc).__name__}: {exc}\n")

    duration = len(audio) / model.sample_rate
    print(f"Wrote {args.output} ({duration:.2f}s at {model.sample_rate} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
