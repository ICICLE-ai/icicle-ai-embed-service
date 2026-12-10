from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class BackendResult:
    # (n, dim) float32, raw model output (not normalized), in input order.
    vectors: np.ndarray
    # Tokens actually processed for these texts (0 if the backend can't tell).
    prompt_tokens: int


class EmbeddingBackend(ABC):
    """Turns already-formatted texts into raw vectors.

    Query instructions, normalization, `dimensions` truncation, caching and
    concurrency limits live above this layer (see embedder.py / service.py), so
    every backend behaves identically from the API's point of view.
    """

    name: str

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    def fingerprint(self) -> str:
        """Everything about this backend that changes the vectors (cache key input)."""
        return self.model_name

    @property
    @abstractmethod
    def dim(self) -> int | None:
        """Vector size, or None if not known yet (remote not reachable)."""

    @abstractmethod
    async def start(self) -> None:
        """Load / connect. Called once from the app lifespan."""

    async def close(self) -> None:  # optional hook
        return None

    @abstractmethod
    async def embed(self, texts: list[str], token: str | None = None) -> BackendResult: ...

    async def count_tokens(self, texts: list[str]) -> int | None:
        """Token count without running the model; None if unsupported."""
        return None

    async def ready(self) -> bool:
        return self.dim is not None
