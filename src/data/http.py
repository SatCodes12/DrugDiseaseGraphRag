"""HTTP client factory.

Same call sites as ``DrugDiseasePrevImpl/src/data/http.py``
(``cached_async_client(settings, **kwargs)``), minus the hishel/SQLite disk
cache -- this repo runs each drug once for graph inspection rather than
across a repeated experiment matrix, so the extra dependency isn't earned
yet. Swap this out for the baseline's cached client if/when this becomes a
persistent pipeline.
"""

from __future__ import annotations

import httpx

from src.config.settings import Settings


def cached_async_client(
    settings: Settings | None = None,
    **kwargs: object,
) -> httpx.AsyncClient:
    settings = settings or Settings()
    kwargs.setdefault("timeout", httpx.Timeout(settings.http_timeout_seconds))
    return httpx.AsyncClient(**kwargs)
