"""
TTS Module — Zero-shot voice cloning via Coqui XTTS-v2.

Loaded on cuda:0 (GTX TITAN X, 12 GB) to keep VRAM isolated
from the V2V module which runs on cuda:1.

XTTS-v2 supports 17 languages and requires only a 3–22 second
reference audio clip of the target speaker for zero-shot cloning.
"""

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)


class TTSModule:
    """
    Wraps Coqui XTTS-v2 for zero-shot multilingual voice cloning.

    Architecture:  XTTS-v2  (GPT-style audio token prediction + HiFi-GAN vocoder)
    Device:        cuda:0   (GTX TITAN X, 12 GB VRAM)
    Output SR:     24 000 Hz PCM

    Usage:
        tts = TTSModule(device="cuda:0")
        tts.initialize()                  # call once at startup
        audio, sr = tts.synthesize(
            text="Hello world",
            reference_audio_path="ref.wav",
            language="en",
        )
    """

    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
    OUTPUT_SR = 24_000  # XTTS-v2 native output sample rate

    # ISO 639-1 codes supported by XTTS-v2 (as of v2.0.3)
    SUPPORTED_LANGUAGES = frozenset({
        "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
        "nl", "cs", "ar", "zh-cn", "hu", "ko", "ja", "hi",
    })

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = device
        self._model = None          # TTS object; None until initialize() is called
        self._initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Download (first run) and load XTTS-v2 weights into GPU memory.
        ~1.8 GB VRAM. Takes 20–60 s on first call; fast on subsequent runs.
        Must be called before synthesize().
        """
        if self._initialized:
            logger.warning("TTSModule.initialize() called more than once — skipping.")
            return

        logger.info(f"[TTS] Loading XTTS-v2 on {self.device} ...")
        try:
            from TTS.api import TTS

            # agree_to_license=True suppresses the interactive prompt in CI/server envs.
            # By using this you accept the Coqui Public Model License.
            self._model = TTS(
                model_name=self.MODEL_NAME,
                progress_bar=True,
            ).to(self.device)

            self._initialized = True
            logger.info("[TTS] XTTS-v2 ready.")
        except ImportError as exc:
            raise ImportError(
                "Coqui TTS is not installed. Run: pip install TTS>=0.22.0"
            ) from exc
        except Exception as exc:
            logger.error(f"[TTS] Failed to load XTTS-v2: {exc}")
            raise RuntimeError(f"XTTS-v2 init failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        reference_audio_path: Union[str, Path],
        language: str = "en",
        speed: float = 1.0,
        output_path: Optional[Union[str, Path]] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Generate speech in the target speaker's voice (zero-shot cloning).

        Args:
            text:                 Text to read aloud.
            reference_audio_path: 3–22 s WAV/MP3 clip of the target speaker.
            language:             ISO 639-1 language code of the text content.
            speed:                Speech-rate factor. Values below 1.0 are slower;
                                  values above 1.0 are faster. Supported range: 0.5–2.0.
            output_path:          Optional path to write the output WAV file.

        Returns:
            (audio_float32, sample_rate)  — 24 kHz mono float32 numpy array.

        Raises:
            RuntimeError:  Module not initialized, or CUDA OOM.
            ValueError:    Unsupported language or empty text.
            FileNotFoundError: Reference audio path does not exist.
        """
        self._assert_ready()
        language = language.lower().strip()
        self._validate_inputs(text, language, reference_audio_path)
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be in [0.5, 2.0].")

        ref_path = str(reference_audio_path)
        logger.info(
            f"[TTS] Synthesizing | lang={language} | chars={len(text)} "
            f"| ref={Path(ref_path).name}"
        )

        try:
            if output_path:
                self._model.tts_to_file(
                    text=text,
                    speaker_wav=ref_path,
                    language=language,
                    file_path=str(output_path),
                    speed=speed,
                )
                audio, sr = sf.read(str(output_path), dtype="float32")
            else:
                wav_list = self._model.tts(
                    text=text,
                    speaker_wav=ref_path,
                    language=language,
                    speed=speed,
                )
                audio = np.array(wav_list, dtype=np.float32)
                sr = self.OUTPUT_SR

            duration = len(audio) / sr
            logger.info(f"[TTS] Done — {duration:.2f} s generated.")
            return audio, sr

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA OOM on {self.device}. Shorten the input text and retry."
            )
        except Exception as exc:
            logger.error(f"[TTS] Synthesis error: {exc}")
            raise RuntimeError(f"TTS synthesis failed: {exc}") from exc

    def synthesize_to_bytes(
        self,
        text: str,
        reference_audio_path: Union[str, Path],
        language: str = "en",
    ) -> bytes:
        """
        Synthesize and return raw 16-bit PCM WAV bytes.
        Convenience wrapper for HTTP streaming responses.
        """
        audio, sr = self.synthesize(text, reference_audio_path, language)
        return _audio_to_wav_bytes(audio, sr)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _assert_ready(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                "TTSModule is not initialized. Call tts.initialize() first."
            )

    def _validate_inputs(
        self,
        text: str,
        language: str,
        reference_audio_path: Union[str, Path],
    ) -> None:
        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        # XTTS-v2 has an internal token limit (~400 tokens ≈ ~1600 chars).
        # Long texts should be split externally before calling synthesize().
        if len(text) > 4_000:
            raise ValueError(
                f"Text too long ({len(text)} chars). "
                "Split into chunks of ≤ 4 000 characters."
            )

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Language '{language}' not supported by XTTS-v2. "
                f"Supported codes: {sorted(self.SUPPORTED_LANGUAGES)}"
            )

        ref = Path(reference_audio_path)
        if not ref.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref}")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "uninitialized"
        return (
            f"TTSModule("
            f"model='{self.MODEL_NAME}', "
            f"device='{self.device}', "
            f"status={status})"
        )


# ---------------------------------------------------------------------------
# Shared utility (also imported by main.py)
# ---------------------------------------------------------------------------

def _audio_to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Encode a float32 audio array to 16-bit PCM WAV bytes in memory."""
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()
