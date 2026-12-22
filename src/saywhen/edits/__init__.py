"""Controlled audio edits for probing end-of-turn models."""

from .base import REGISTRY, Edit, Word, make_edit, register
from .prosody import CompressFinal, FlattenPitch, Resynth
from .spectral import AddNoise, LowPass
from .temporal import AppendSilence, ContextMask, Identity, TruncateAt

__all__ = [
    "REGISTRY",
    "AddNoise",
    "AppendSilence",
    "CompressFinal",
    "ContextMask",
    "Edit",
    "FlattenPitch",
    "Identity",
    "LowPass",
    "Resynth",
    "TruncateAt",
    "Word",
    "make_edit",
    "register",
]
