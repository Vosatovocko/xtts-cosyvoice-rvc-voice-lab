"""
V2V Module — Voice-to-Voice conversion via RVC (Retrieval-based Voice Conversion).

Pipeline overview:
    ┌─────────────────────────────────────────────────────┐
    │  Input audio  →  16 kHz mono                        │
    │       │                                             │
    │  HuBERT (fairseq SSL)  →  soft features [T, 256]   │
    │       │                                             │
    │  FAISS index  →  blend toward target-speaker dist.  │
    │       │                                             │
    │  pyworld  →  F0 contour  →  pitch-shift N semitones │
    │       │                                             │
    │  RVC VITS synthesis net  →  waveform                │
    └─────────────────────────────────────────────────────┘

Device: cuda:1 (RTX 2080 Ti, 11 GB VRAM)

Required assets:
    hubert_base.pt   — HuBERT base checkpoint (fairseq format)
                       Download: https://huggingface.co/lj1995/VoiceConversionWebUI
    *.pth            — RVC voice model checkpoint
    *.index          — FAISS index of target speaker features (optional but strongly recommended)

RVC synthesis model definitions:
    Option A (recommended): pip install rvc-python
    Option B: Clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
              and add it to PYTHONPATH. The loader below tries both.
"""

import io
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import librosa
import soundfile as sf
import faiss

logger = logging.getLogger(__name__)


# ============================================================
# 1. HuBERT Feature Extractor
# ============================================================

class HuBERTFeatureExtractor:
    """
    Extracts soft speech representations using the HuBERT-base SSL model.

    HuBERT encodes 16 kHz mono audio at 50 frames/s (320-sample hop).
    Layer 9 hidden states are used, matching the standard RVC convention.

    Args:
        model_path: Path to hubert_base.pt (fairseq checkpoint format).
        device:     CUDA device, e.g. 'cuda:1'.
    """

    TARGET_SR = 16_000
    EXTRACT_LAYER = 9       # Layer used by RVC; gives strong phonetic content
    MIN_SAMPLES = 400       # HuBERT receptive field lower bound

    def __init__(self, model_path: Union[str, Path], device: str) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"HuBERT checkpoint not found: {model_path}\n"
                "Download from: "
                "https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/hubert_base.pt"
            )

        self.device = device
        logger.info(f"[HuBERT] Loading {model_path.name} on {device} ...")

        try:
            import fairseq
        except ImportError:
            raise ImportError(
                "fairseq is required for HuBERT. "
                "Install: pip install fairseq  (or from GitHub for latest fixes)"
            )

        models, _cfg, _task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
            [str(model_path)]
        )
        self.model = models[0].to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        logger.info("[HuBERT] Ready.")

    @torch.no_grad()
    def extract(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """
        Extract layer-9 features from raw audio.

        Args:
            audio: Float32 mono waveform.
            sr:    Sample rate of `audio`.

        Returns:
            Tensor of shape [1, T, 256] on self.device.
        """
        if sr != self.TARGET_SR:
            audio = librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=self.TARGET_SR
            )

        audio = librosa.util.normalize(audio.astype(np.float32))
        x = torch.FloatTensor(audio).unsqueeze(0).to(self.device)  # [1, T_wav]

        if x.shape[1] < self.MIN_SAMPLES:
            x = F.pad(x, (0, self.MIN_SAMPLES - x.shape[1]))

        feats, _ = self.model.extract_features(
            source=x,
            padding_mask=None,
            mask=False,
            output_layer=self.EXTRACT_LAYER,
        )
        return feats  # [1, T_feat, 256]


# ============================================================
# 2. Pitch Extraction & Manipulation
# ============================================================

def _extract_f0_harvest(audio: np.ndarray, sr: int, frame_period_ms: float = 10.0) -> np.ndarray:
    """
    Extract F0 (fundamental frequency) using the WORLD Harvest algorithm.

    Returns float32 array in Hz; 0.0 marks unvoiced frames.
    Frame rate: 1000 / frame_period_ms  (default 100 fps at 10 ms).
    """
    try:
        import pyworld as pw
    except ImportError:
        raise ImportError("pyworld required for F0 extraction: pip install pyworld")

    audio_d = audio.astype(np.float64)
    f0, t = pw.harvest(audio_d, sr, f0_floor=50.0, f0_ceil=1100.0, frame_period=frame_period_ms)
    f0 = pw.stonemask(audio_d, f0, t, sr)   # Refine with StoneMask
    return f0.astype(np.float32)


def _shift_f0(f0: np.ndarray, semitones: float) -> np.ndarray:
    """Multiply voiced F0 by 2^(semitones/12). Unvoiced frames (f0==0) are unchanged."""
    shifted = f0.copy()
    voiced = f0 > 0
    shifted[voiced] = f0[voiced] * (2.0 ** (semitones / 12.0))
    return shifted


def _quantize_f0(f0: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """
    Map continuous F0 (Hz) to integer bins for RVC's F0 embedding layer.

    Mel-scale mapping over [50, 1100] Hz → bins [1, n_bins-1].
    Bin 0 is reserved for unvoiced frames.
    """
    f0_mel = np.zeros_like(f0, dtype=np.float32)
    voiced = f0 > 0
    f0_mel[voiced] = 1127.0 * np.log1p(f0[voiced] / 700.0)

    mel_min = 1127.0 * np.log1p(50.0 / 700.0)
    mel_max = 1127.0 * np.log1p(1100.0 / 700.0)

    f0_mel[voiced] = (
        (f0_mel[voiced] - mel_min) / (mel_max - mel_min) * (n_bins - 2) + 1.0
    )
    f0_mel = np.clip(f0_mel, 1, n_bins - 1)
    f0_mel[~voiced] = 0
    return np.rint(f0_mel).astype(np.int64)


def _align_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 1-D array to target_len via numpy interpolation."""
    src_len = len(arr)
    if src_len == target_len:
        return arr
    return np.interp(
        np.linspace(0, src_len - 1, target_len),
        np.arange(src_len),
        arr,
    ).astype(arr.dtype)


# ============================================================
# 3. FAISS Feature Retrieval
# ============================================================

def _retrieve_with_faiss(
    features: np.ndarray,
    index: faiss.Index,
    n_neighbors: int = 8,
    index_ratio: float = 0.75,
) -> np.ndarray:
    """
    Blend raw HuBERT features with their k-nearest neighbors from the FAISS index.

    This is the "Retrieval" step in RVC — it pulls the features toward the
    target speaker's voice distribution, improving speaker similarity.

    Args:
        features:     Float32 array [T, D].
        index:        FAISS index trained on target speaker HuBERT features.
        n_neighbors:  k for k-NN search.
        index_ratio:  Weight of retrieved features vs. raw features [0, 1].

    Returns:
        Blended float32 array [T, D].
    """
    if index_ratio <= 0.0:
        return features

    feats_f32 = features.astype(np.float32).copy()
    faiss.normalize_L2(feats_f32)                              # Cosine similarity

    distances, indices = index.search(feats_f32, n_neighbors)  # [T, k]

    # Inverse-distance weights (closer neighbors contribute more)
    inv_dist = 1.0 / (distances + 1e-8)
    weights = inv_dist / inv_dist.sum(axis=1, keepdims=True)   # [T, k]

    # Weighted sum of neighbor feature vectors
    retrieved = np.zeros_like(features, dtype=np.float32)
    for t in range(len(features)):
        neighbor_vecs = np.stack(
            [index.reconstruct(int(idx)) for idx in indices[t]], axis=0
        )                                                       # [k, D]
        retrieved[t] = (weights[t, :, np.newaxis] * neighbor_vecs).sum(axis=0)

    return ((1.0 - index_ratio) * features + index_ratio * retrieved).astype(np.float32)


# ============================================================
# 4. RVC Synthesis Model Loader
# ============================================================

def _load_rvc_model(model_path: str, device: str):
    """
    Load an RVC checkpoint and return the synthesis network ready for inference.

    The SynthesizerTrn class is sourced from rvc-python or a local RVC repo clone.
    Both paths are tried automatically.

    Returns:
        (net_g, f0_enabled: bool, model_sr: int)
    """
    logger.info(f"[RVC] Loading checkpoint: {Path(model_path).name}")

    # weights_only=False is required because RVC checkpoints store arbitrary objects.
    cpt = torch.load(model_path, map_location="cpu", weights_only=False)

    config: list = cpt.get("config", [])
    f0_enabled: bool = bool(cpt.get("f0", 1))
    version: str = str(cpt.get("version", "v1"))
    model_sr: int = int(cpt.get("sr", 40_000))

    logger.info(f"[RVC] version={version}, f0={f0_enabled}, sr={model_sr} Hz")

    # --- Resolve synthesis model class ---
    SynthClass = None
    SynthClassNoF0 = None

    # Strategy A: local RVC WebUI clone added to PYTHONPATH
    try:
        if version == "v1":
            from infer_pack.models import (           # type: ignore[import]
                SynthesizerTrnMs256NSFsid as _S,
                SynthesizerTrnMs256NSFsid_nono as _SnoF0,
            )
        else:
            from infer_pack.models import (           # type: ignore[import]
                SynthesizerTrnMs768NSFsid as _S,
                SynthesizerTrnMs768NSFsid_nono as _SnoF0,
            )
        SynthClass, SynthClassNoF0 = _S, _SnoF0
        logger.info("[RVC] Using local infer_pack model definitions.")
    except ImportError:
        pass

    # Strategy B: rvc-python bundled definitions
    if SynthClass is None:
        try:
            if version == "v1":
                from rvc_python.lib.infer_pack.models import (   # type: ignore[import]
                    SynthesizerTrnMs256NSFsid as _S,
                    SynthesizerTrnMs256NSFsid_nono as _SnoF0,
                )
            else:
                from rvc_python.lib.infer_pack.models import (   # type: ignore[import]
                    SynthesizerTrnMs768NSFsid as _S,
                    SynthesizerTrnMs768NSFsid_nono as _SnoF0,
                )
            SynthClass, SynthClassNoF0 = _S, _SnoF0
            logger.info("[RVC] Using rvc-python bundled model definitions.")
        except ImportError:
            pass

    if SynthClass is None:
        raise ImportError(
            "RVC synthesis model definition not found.\n"
            "Fix with one of:\n"
            "  A) pip install rvc-python\n"
            "  B) Clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI\n"
            "     and add it to PYTHONPATH so `infer_pack.models` is importable."
        )

    # --- Instantiate ---
    # config is unpacked as positional args matching the SynthesizerTrn __init__ signature.
    if f0_enabled:
        net_g = SynthClass(*config, is_half=False)
    else:
        net_g = SynthClassNoF0(*config)

    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.float().eval().to(device)

    for p in net_g.parameters():
        p.requires_grad = False

    return net_g, f0_enabled, model_sr


# ============================================================
# 5. Single RVC Voice Model
# ============================================================

class RVCVoiceModel:
    """
    One loaded RVC model: synthesis net + optional FAISS index.
    Managed by V2VModule; not instantiated directly by the user.
    """

    def __init__(
        self,
        model_path: str,
        index_path: Optional[str],
        hubert: HuBERTFeatureExtractor,
        device: str,
    ) -> None:
        self.device = device
        self.hubert = hubert

        self.net_g, self.f0_enabled, self.model_sr = _load_rvc_model(model_path, device)

        self.index: Optional[faiss.Index] = None
        if index_path and Path(index_path).exists():
            logger.info(f"[RVC] Loading FAISS index: {Path(index_path).name}")
            idx = faiss.read_index(index_path)

            # Optionally move the index to GPU for faster retrieval
            try:
                res = faiss.StandardGpuResources()
                gpu_id = int(device.rsplit(":", 1)[-1])
                self.index = faiss.index_cpu_to_gpu(res, gpu_id, idx)
                logger.info("[RVC] FAISS index on GPU.")
            except Exception:
                self.index = idx        # Fall back to CPU FAISS
                logger.info("[RVC] FAISS index on CPU.")
        else:
            logger.warning(
                "[RVC] No FAISS index — conversion uses raw HuBERT features only. "
                "Speaker similarity may be reduced."
            )

    @torch.no_grad()
    def convert(
        self,
        audio: np.ndarray,
        sr: int,
        pitch_shift: float = 0.0,
        index_ratio: float = 0.75,
        speaker_id: int = 0,
        protect: float = 0.33,
    ) -> Tuple[np.ndarray, int]:
        """
        Run full RVC inference pipeline.

        Args:
            audio:       Float32 mono waveform.
            sr:          Input sample rate.
            pitch_shift: Semitones to shift (positive = up, negative = down).
            index_ratio: FAISS blend weight [0 = off, 1 = fully retrieved].
            speaker_id:  Target speaker index (0 for single-speaker models).
            protect:     Protect voiceless consonant ratio [0, 0.5];
                         0.33 is the RVC WebUI default.

        Returns:
            (converted_float32_audio, output_sample_rate)
        """
        # ── Step 1: HuBERT features ──────────────────────────────────────
        feats = self.hubert.extract(audio, sr)          # [1, T_feat, 256]
        feats_np = feats.squeeze(0).cpu().numpy()       # [T_feat, 256]

        # ── Step 2: FAISS retrieval ───────────────────────────────────────
        if self.index is not None and index_ratio > 0.0:
            feats_np = _retrieve_with_faiss(feats_np, self.index, index_ratio=index_ratio)

        # Transpose to [1, 256, T_feat] — VITS encoder expects [B, C, T]
        feats_t = torch.FloatTensor(feats_np).unsqueeze(0).transpose(1, 2).to(self.device)
        feat_len = torch.LongTensor([feats_t.shape[2]]).to(self.device)

        # ── Step 3: F0 extraction & pitch shift ──────────────────────────
        f0_hz = np.zeros(feats_np.shape[0], dtype=np.float32)
        f0_coarse = np.zeros_like(f0_hz, dtype=np.int64)

        if self.f0_enabled:
            audio_16k = librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=16_000
            )
            # Extract at 100 fps (10 ms frame), then align to HuBERT frame count
            f0_raw = _extract_f0_harvest(audio_16k, 16_000, frame_period_ms=10.0)
            f0_raw = _align_to_length(f0_raw, feats_np.shape[0])

            f0_hz = _shift_f0(f0_raw, pitch_shift)
            f0_coarse = _quantize_f0(f0_hz)

        f0_t = torch.FloatTensor(f0_hz).unsqueeze(0).to(self.device)         # [1, T]
        f0_coarse_t = torch.LongTensor(f0_coarse).unsqueeze(0).to(self.device)  # [1, T]

        # ── Step 4: Speaker ID ────────────────────────────────────────────
        sid_t = torch.LongTensor([speaker_id]).to(self.device)

        # ── Step 5: Synthesis ─────────────────────────────────────────────
        # net_g.infer signature (RVC convention):
        #   feats [1, C, T], feat_len [1], f0_coarse [1, T], f0_hz [1, T], sid [1], protect
        # Returns: (audio_out [1, 1, T_wav], mask, ...)
        output = self.net_g.infer(
            feats_t,
            feat_len,
            f0_coarse_t,
            f0_t,
            sid_t,
            protect=protect,
        )
        audio_out = output[0][0, 0].cpu().float().numpy()

        # Normalize to prevent clipping
        peak = np.abs(audio_out).max()
        if peak > 0:
            audio_out = audio_out / peak * 0.95

        return audio_out, self.model_sr


# ============================================================
# 6. V2VModule — public API used by FastAPI
# ============================================================

class V2VModule:
    """
    Manages multiple RVC voice models on a single GPU device.

    Models are loaded on demand and cached in memory across requests.
    HuBERT is shared across all models (loaded once at initialize()).

    Usage:
        v2v = V2VModule(hubert_path="models/hubert_base.pt", device="cuda:1")
        v2v.initialize()

        v2v.register_model("alice", "models/alice.pth", "models/alice.index")
        v2v.register_model("bob",   "models/bob.pth")   # no index

        audio_out, sr = v2v.convert(audio_in, sr=44100, model_id="alice", pitch_shift=0)
    """

    def __init__(
        self,
        hubert_path: Union[str, Path],
        device: str = "cuda:1",
    ) -> None:
        self.device = device
        self.hubert_path = Path(hubert_path)
        self._hubert: Optional[HuBERTFeatureExtractor] = None
        self._models: Dict[str, RVCVoiceModel] = {}
        self._initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load HuBERT onto the GPU. Must be called before register_model / convert."""
        if self._initialized:
            logger.warning("V2VModule.initialize() called more than once — skipping.")
            return

        logger.info(f"[V2V] Initializing on {self.device} ...")
        self._hubert = HuBERTFeatureExtractor(self.hubert_path, self.device)
        self._initialized = True
        logger.info("[V2V] Ready.")

    def register_model(
        self,
        model_id: str,
        model_path: Union[str, Path],
        index_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Load an RVC model and cache it under model_id.

        Args:
            model_id:   Unique name used to reference this voice in /v2v requests.
            model_path: Path to the RVC .pth checkpoint.
            index_path: Path to the matching FAISS .index file (optional).
        """
        self._assert_ready()
        logger.info(f"[V2V] Registering model '{model_id}' ...")
        self._models[model_id] = RVCVoiceModel(
            model_path=str(model_path),
            index_path=str(index_path) if index_path else None,
            hubert=self._hubert,
            device=self.device,
        )
        logger.info(f"[V2V] Model '{model_id}' registered.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def convert(
        self,
        audio: np.ndarray,
        sr: int,
        model_id: str,
        pitch_shift: float = 0.0,
        index_ratio: float = 0.75,
    ) -> Tuple[np.ndarray, int]:
        """
        Convert the voice in `audio` to the target voice defined by model_id.

        Args:
            audio:       Float32 mono waveform.
            sr:          Sample rate of `audio`.
            model_id:    ID of a previously registered RVC model.
            pitch_shift: Semitones to shift pitch (e.g. -12 to +12).
            index_ratio: FAISS retrieval blend weight [0.0–1.0].

        Returns:
            (converted_float32_audio, output_sample_rate)
        """
        self._assert_ready()

        if model_id not in self._models:
            raise ValueError(
                f"Model '{model_id}' not registered. "
                f"Available: {self.registered_models}"
            )

        try:
            return self._models[model_id].convert(
                audio=audio,
                sr=sr,
                pitch_shift=pitch_shift,
                index_ratio=index_ratio,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA OOM on {self.device}. "
                "Use a shorter audio clip or reduce index_ratio."
            )

    def convert_to_bytes(
        self,
        audio: np.ndarray,
        sr: int,
        model_id: str,
        pitch_shift: float = 0.0,
        index_ratio: float = 0.75,
    ) -> bytes:
        """Convert voice and return 16-bit PCM WAV bytes. Convenience wrapper."""
        audio_out, out_sr = self.convert(audio, sr, model_id, pitch_shift, index_ratio)
        buf = io.BytesIO()
        sf.write(buf, audio_out, out_sr, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.read()

    # ------------------------------------------------------------------
    # Internals / properties
    # ------------------------------------------------------------------

    def _assert_ready(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                "V2VModule not initialized. Call v2v.initialize() first."
            )

    @property
    def registered_models(self) -> list[str]:
        return list(self._models.keys())

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def __repr__(self) -> str:
        return (
            f"V2VModule("
            f"device='{self.device}', "
            f"models={self.registered_models}, "
            f"ready={self._initialized})"
        )
