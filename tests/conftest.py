"""Shared test bootstrap.

Tests are hermetic: no model, no network, no Redis, no MLflow, and they don't
depend on a developer's local `.env`. Real env vars take precedence over `.env`
in pydantic-settings, so pin the few that change behaviour before any
`src.app` import.
"""

from __future__ import annotations

import os

os.environ["AUTH_PRESET"] = "none"
os.environ["APP_ENV"] = "dev"
os.environ["ALLOWED_ORIGINS"] = "[]"
os.environ["MAX_REQUEST_BYTES"] = "16000000"
os.environ["MAX_TOKENS_PER_REQUEST"] = "131072"
os.environ["CACHE_ENABLED"] = "false"
os.environ["MLFLOW_ENABLED"] = "false"
os.environ["EMBED_BACKEND"] = "onnx"
os.environ["MAX_INPUTS_PER_REQUEST"] = "256"
os.environ["MAX_CHARS_PER_INPUT"] = "200000"
# Pin the default (EmbeddingGemma 2) model settings so a local .env can't leak in.
os.environ["MODEL_REPO"] = "onnx-community/embeddinggemma-2-ONNX"
os.environ["MODEL_REVISION"] = ""
os.environ["QUERY_TEMPLATE"] = "task: {instruction} | query: {text}"
os.environ["DEFAULT_QUERY_INSTRUCTION"] = "search result"
os.environ["DOCUMENT_TEMPLATE"] = "title: {title} | text: {text}"
os.environ["POOLING"] = "mean"
os.environ["PADDING_SIDE"] = "right"
os.environ["DEFAULT_DIMENSIONS"] = "0"
