from __future__ import annotations

from typing import Any

import orjson
from anyio.to_thread import run_sync
from fastapi.responses import Response


def _dumps(content: Any) -> bytes:
    # OPT_SERIALIZE_NUMPY writes float32 arrays directly (no per-float Python work).
    return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY)


async def json_response(
    content: Any, status_code: int = 200, headers: dict[str, str] | None = None
) -> Response:
    """Serialize off the event loop: large batches are megabytes of floats."""
    body = await run_sync(_dumps, content)
    return Response(
        content=body, status_code=status_code, headers=headers, media_type="application/json"
    )
