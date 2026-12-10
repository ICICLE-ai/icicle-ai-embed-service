"""Test doubles shared across test modules."""

from __future__ import annotations

import hashlib

import numpy as np

from src.app.backends.base import BackendResult, EmbeddingBackend


class FakeBackend(EmbeddingBackend):
    """Deterministic vectors derived from the text; records what it was sent."""

    name = "fake"

    def __init__(self, dim: int = 8, model: str = "test-model") -> None:
        self._dim = dim
        self._model = model
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dim(self) -> int | None:
        return self._dim

    async def start(self) -> None:
        return None

    async def embed(self, texts: list[str], token: str | None = None) -> BackendResult:
        self.calls.append(list(texts))
        rows = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little")
            rows.append(np.random.default_rng(seed).normal(size=self._dim))
        return BackendResult(
            vectors=np.asarray(rows, dtype=np.float32),
            prompt_tokens=sum(len(t.split()) for t in texts),
        )

    async def count_tokens(self, texts: list[str]) -> int | None:
        return sum(len(t.split()) for t in texts)
