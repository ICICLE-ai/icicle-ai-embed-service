"""In-process CPU backend: onnxruntime + Hugging Face `tokenizers` (no PyTorch).

Works with:
- exports that output a pooled `sentence_embedding` (EmbeddingGemma 2, the
  default). Optional multimodal inputs (`image_features`, ...) are fed empty,
  so only the text path runs;
- encoder (BERT-style) and decoder (Qwen3-Embedding-style) exports that output
  `last_hidden_state`, pooled here (POOLING). Decoder exports that declare
  KV-cache inputs are fed empty `past_key_values`.

Quantization: the int8/"quantized" exports published on the Hub use *dynamic*
activation quantization, which measurably degrades vectors (Qwen3-Embedding:
~0.85 cosine vs the reference) and makes results depend on batch padding. With
ONNX_QUANTIZE=int8 we instead apply *weight-only* int8 (MatMulNBits) to the fp32
export once on first boot, plus 4-bit token embeddings unless
ONNX_QUANTIZE_EMBEDDINGS=false. This is deterministic and close to fp32
(EmbeddingGemma 2: 0.848 vs 0.851 NDCG@10 on SciFact, ~240 MB on disk). Only
the result is kept on the model volume.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from anyio.to_thread import run_sync
from fastapi import HTTPException, status

from ..settings import Settings
from .base import BackendResult, EmbeddingBackend

logger = logging.getLogger(__name__)

_TOKENIZER_FILES = ("tokenizer.json", "config.json", "tokenizer_config.json")

# Tested models, pinned to the exact commits this release was validated with, so
# an upstream change can't silently change vectors or what code-free files we load.
DEFAULT_REPO = "onnx-community/embeddinggemma-2-ONNX"
PINNED_REVISIONS = {
    DEFAULT_REPO: "daa72c51243991dfcaf9f9137d2c573d8f7790c0",
    "onnx-community/Qwen3-Embedding-0.6B-ONNX": "c25a394dd583836952667c12f008335071b3f43d",
}


def _revision(s: Settings) -> str | None:
    if s.model_revision:
        return s.model_revision
    return PINNED_REVISIONS.get(s.model_repo)


def _models_root(s: Settings) -> Path:
    if s.onnx_cache_dir:
        return Path(s.onnx_cache_dir).expanduser()
    hf_home = os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface"
    )
    return Path(hf_home) / "onnx-models"


def _download(
    repo: str,
    filename: str,
    local_dir: Path,
    revision: str | None,
    required: bool = True,
) -> Path | None:
    from huggingface_hub import hf_hub_download

    target = local_dir / filename
    if target.exists():
        return target
    try:
        # local_dir writes real files (not cache symlinks), which onnx needs for
        # external weight data.
        return Path(
            hf_hub_download(
                repo_id=repo, filename=filename, local_dir=local_dir, revision=revision
            )
        )
    except Exception:
        if required:
            raise
        return None


class OnnxBackend(EmbeddingBackend):
    name = "onnx"

    def __init__(self, s: Settings) -> None:
        self._s = s
        self._session: Any = None
        self._tokenizer: Any = None
        self._dim: int | None = None
        self._pad_id = 0
        self._padding_side = s.padding_side
        self._input_names: set[str] = set()
        self._past_specs: list[tuple[str, int, int, Any]] = []
        self._empty_inputs: dict[str, np.ndarray] = {}
        self._output_name = ""

    # ---- metadata ------------------------------------------------------------

    @property
    def model_name(self) -> str:
        if self._s.model_name:
            return self._s.model_name
        if self._s.model_path:
            return Path(self._s.model_path).name
        return self._s.model_repo

    @property
    def fingerprint(self) -> str:
        s = self._s
        source = s.model_path or f"{s.model_repo}@{_revision(s) or 'main'}"
        return "|".join(
            (
                "onnx",
                source,
                s.model_file,
                s.onnx_quantize,
                str(s.onnx_quantize_embeddings),
                s.pooling,
                s.padding_side,
                str(s.max_seq_len),
            )
        )

    @property
    def dim(self) -> int | None:
        return self._dim

    # ---- loading -------------------------------------------------------------

    async def start(self) -> None:
        # Download, quantize and session creation are all blocking.
        await run_sync(self._load)

    def _resolve_files(self) -> tuple[Path, Path]:
        """Return (model_dir with tokenizer files, path to the .onnx to run)."""
        s = self._s
        if s.model_path:
            model_dir = Path(s.model_path).expanduser().resolve()
            src = model_dir / s.model_file
            if not src.exists():
                raise FileNotFoundError(f"MODEL_PATH/MODEL_FILE '{src}' does not exist.")
        else:
            rev = _revision(s)
            model_dir = _models_root(s) / s.model_repo.replace("/", "--") / (rev or "main")
            logger.info("Model %s @ %s", s.model_repo, rev or "main")
            for f in _TOKENIZER_FILES:
                _download(s.model_repo, f, model_dir, rev, required=(f == "tokenizer.json"))
            src = model_dir / s.model_file

        if s.onnx_quantize == "none":
            if not src.exists():
                self._fetch_source(model_dir)
            return model_dir, src

        emb = "e4" if s.onnx_quantize_embeddings else "e32"
        digest = hashlib.sha256(
            f"{s.model_path or s.model_repo}\x1f{_revision(s) or 'main'}\x1f{s.model_file}".encode()
        ).hexdigest()[:12]
        quantized = _models_root(s) / "quantized" / f"{digest}.{s.onnx_quantize}-{emb}.onnx"
        if quantized.exists():
            logger.info("Using cached quantized model %s", quantized)
            return model_dir, quantized

        if src.exists():
            self._quantize(src, quantized)
            return model_dir, quantized

        # The fp32 source is only needed to produce the quantized file, so it is
        # downloaded to scratch space (not the model volume) and deleted after.
        with tempfile.TemporaryDirectory(dir=s.onnx_source_dir or None) as scratch:
            src_dir = Path(scratch)
            self._fetch_source(src_dir)
            self._quantize(src_dir / s.model_file, quantized)
        return model_dir, quantized

    def _fetch_source(self, target_dir: Path) -> None:
        s = self._s
        logger.info("Downloading %s / %s to %s", s.model_repo, s.model_file, target_dir)
        rev = _revision(s)
        _download(s.model_repo, s.model_file, target_dir, rev)
        _download(s.model_repo, s.model_file + "_data", target_dir, rev, required=False)

    def _quantize(self, src: Path, dst: Path) -> None:
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        s = self._s
        bits = 8 if s.onnx_quantize == "int8" else 4
        logger.info(
            "Quantizing %s: weights int%d, token embeddings %s (one-time; peaks at "
            "~2x the fp32 model size in RAM) ...",
            src.name,
            bits,
            "int4" if s.onnx_quantize_embeddings else "fp32",
        )
        started = time.monotonic()
        # The quantizer logs one INFO line per layer; keep boot logs readable.
        logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
        model = onnx.load(str(src))
        q = MatMulNBitsQuantizer(
            model,
            bits=bits,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            op_types_to_quantize=("MatMul",),
        )
        q.process()
        model = q.model.model
        if s.onnx_quantize_embeddings:
            # The token-embedding table is a large share of a small model (about
            # half of EmbeddingGemma 2). onnxruntime only supports 4-bit for it;
            # measured impact is ~0.001 cosine / ~0.003 NDCG@10.
            q2 = MatMulNBitsQuantizer(
                model,
                bits=4,
                block_size=32,
                is_symmetric=True,
                op_types_to_quantize=("Gather",),
                quant_axes=(("Gather", 1),),
            )
            q2.process()
            model = q2.model.model
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        onnx.save_model(model, str(tmp), save_as_external_data=False)
        tmp.replace(dst)  # atomic: a crash never leaves a half-written model
        logger.info(
            "Quantized model cached at %s (%.0f MB) in %.1fs",
            dst,
            dst.stat().st_size / 1e6,
            time.monotonic() - started,
        )

    def _load(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        s = self._s
        model_dir, model_file = self._resolve_files()

        tok_cfg: dict[str, Any] = {}
        tok_cfg_path = model_dir / "tokenizer_config.json"
        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text())

        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=s.max_seq_len)
        pad_token = tok_cfg.get("pad_token")
        if isinstance(pad_token, dict):
            pad_token = pad_token.get("content")
        pad_id = tokenizer.token_to_id(pad_token) if pad_token else None
        self._pad_id = pad_id if pad_id is not None else 0
        self._tokenizer = tokenizer

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        if s.n_threads > 0:
            so.intra_op_num_threads = s.n_threads
        logger.info("Loading ONNX model %s (threads=%s)", model_file, s.n_threads or "auto")
        self._session = ort.InferenceSession(
            str(model_file), so, providers=["CPUExecutionProvider"]
        )

        inputs = self._session.get_inputs()
        self._input_names = {i.name for i in inputs}
        self._past_specs = []
        for i in inputs:
            if i.name.startswith("past_key_values"):
                dtype = np.float16 if "float16" in i.type else np.float32
                self._past_specs.append((i.name, int(i.shape[1]), int(i.shape[3]), dtype))
        # Optional non-text inputs (multimodal exports): feed empty tensors so
        # only the text path runs, e.g. image_features of shape (0, 512).
        self._empty_inputs = {}
        for i in inputs:
            if i.name.endswith("_features"):
                width = i.shape[-1] if isinstance(i.shape[-1], int) else 0
                dtype = np.float16 if "float16" in i.type else np.float32
                self._empty_inputs[i.name] = np.zeros((0, width), dtype=dtype)
        outputs = [o.name for o in self._session.get_outputs()]
        if "sentence_embedding" in outputs:  # pooled by the export
            self._output_name = "sentence_embedding"
        elif "last_hidden_state" in outputs:
            self._output_name = "last_hidden_state"
        else:
            self._output_name = outputs[0]

        self._dim = int(self._run(["dimension probe"])[0].shape[1])
        logger.info(
            "ONNX model ready (dim=%d, max_seq_len=%d, pooling=%s, batch_size=%d)",
            self._dim,
            s.max_seq_len,
            "in-model" if self._output_name == "sentence_embedding" else s.pooling,
            s.batch_size,
        )

    # ---- inference -----------------------------------------------------------

    def _run(self, texts: list[str]) -> tuple[np.ndarray, int]:
        """Embed texts (blocking). Length-sorted micro-batches, original order kept."""
        encs = self._tokenizer.encode_batch(texts, add_special_tokens=True)
        lengths = np.array([len(e.ids) for e in encs])
        total = int(lengths.sum())
        limit = self._s.max_tokens_per_request
        if limit > 0 and total > limit:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Request has {total} tokens; the limit is {limit} "
                    "(MAX_TOKENS_PER_REQUEST). Split it into smaller requests."
                ),
            )
        order = np.argsort(-lengths, kind="stable")
        out: np.ndarray | None = None
        bs = max(1, self._s.batch_size)
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            pooled = self._forward([encs[i].ids for i in idx])
            if out is None:
                out = np.empty((len(texts), pooled.shape[1]), dtype=np.float32)
            out[idx] = pooled
        assert out is not None
        return out, total

    def _forward(self, batch_ids: list[list[int]]) -> np.ndarray:
        n = max(len(ids) for ids in batch_ids)
        b = len(batch_ids)
        input_ids = np.full((b, n), self._pad_id, dtype=np.int64)
        mask = np.zeros((b, n), dtype=np.int64)
        left = self._padding_side == "left"
        for row, ids in enumerate(batch_ids):
            k = len(ids)
            if left:
                input_ids[row, n - k :] = ids
                mask[row, n - k :] = 1
            else:
                input_ids[row, :k] = ids
                mask[row, :k] = 1

        feed: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = mask
        if "position_ids" in self._input_names:
            feed["position_ids"] = np.clip(np.cumsum(mask, axis=1) - 1, 0, None)
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        for name, heads, head_dim, dtype in self._past_specs:
            feed[name] = np.zeros((b, heads, 0, head_dim), dtype=dtype)
        feed.update(self._empty_inputs)

        hidden = self._session.run([self._output_name], feed)[0]
        if hidden.ndim == 2:  # already pooled by the export
            return hidden.astype(np.float32, copy=False)
        hidden = hidden.astype(np.float32, copy=False)

        pooling = self._s.pooling
        if pooling == "mean":
            m = mask[:, :, None].astype(np.float32)
            return (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
        if pooling == "cls":
            first = (n - mask.sum(axis=1)) if left else np.zeros(b, dtype=np.int64)
            return hidden[np.arange(b), first]
        # last-token pooling
        if left:
            return hidden[:, -1]
        return hidden[np.arange(b), mask.sum(axis=1) - 1]

    async def embed(self, texts: list[str], token: str | None = None) -> BackendResult:
        vectors, tokens = await run_sync(self._run, texts)
        return BackendResult(vectors=vectors, prompt_tokens=tokens)

    async def count_tokens(self, texts: list[str]) -> int | None:
        if not texts:
            return 0

        def _count() -> int:
            return sum(len(e.ids) for e in self._tokenizer.encode_batch(texts))

        return await run_sync(_count)
