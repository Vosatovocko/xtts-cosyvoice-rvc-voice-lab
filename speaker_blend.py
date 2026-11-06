"""Experimental speaker-embedding interpolation for CosyVoice inference."""

from __future__ import annotations

import torch


def interpolate_speaker_embeddings(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    secondary_weight: float,
) -> torch.Tensor:
    """Interpolate speaker embeddings, keeping the primary embedding norm.

    `secondary_weight=0` selects the primary embedding; `1` selects the
    secondary embedding. This is experimental and does not guarantee a
    perceptually linear voice/timbre blend.
    """
    if not 0.0 <= secondary_weight <= 1.0:
        raise ValueError("secondary_weight must be in [0, 1].")
    if primary.shape != secondary.shape:
        raise ValueError("Speaker embeddings must have identical shapes.")

    secondary = secondary.to(device=primary.device, dtype=primary.dtype)
    mixed = torch.lerp(primary, secondary, secondary_weight)
    primary_norm = torch.linalg.vector_norm(primary, dim=-1, keepdim=True)
    mixed_norm = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True).clamp_min(1e-8)
    return mixed * (primary_norm / mixed_norm)
