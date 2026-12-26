"""Faster CPU inference for the real-mode models."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def fast_inference():  # pragma: no cover - requires torch
    """No gradients, plus bfloat16 on CPUs with AMX (3-4x faster; scores move by far less than any threshold margin)."""
    import torch

    amx = bool(getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)())
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=amx):
        yield
