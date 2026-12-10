"""
KacheDB SGLang RadixAttention KV-cache connector module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .connector import KacheDBSGLangConnector
from .radix_adapter import KacheDBRadixAdapter, RadixNodeDescriptor

if TYPE_CHECKING:
    from .hicache import SglangHiCacheConnector

__all__ = [
    "KacheDBRadixAdapter",
    "KacheDBSGLangConnector",
    "RadixNodeDescriptor",
    "SglangHiCacheConnector",
]


def __getattr__(name: str) -> type[SglangHiCacheConnector]:
    if name == "SglangHiCacheConnector":
        from .hicache import SglangHiCacheConnector

        return SglangHiCacheConnector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
