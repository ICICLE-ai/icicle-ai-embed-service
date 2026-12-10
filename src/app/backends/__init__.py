from __future__ import annotations

from ..settings import Settings
from .base import BackendResult, EmbeddingBackend


def build_backend(s: Settings) -> EmbeddingBackend:
    if s.embed_backend == "remote":
        from .remote import RemoteBackend

        return RemoteBackend(s)
    from .onnx import OnnxBackend

    return OnnxBackend(s)


__all__ = ["BackendResult", "EmbeddingBackend", "build_backend"]
