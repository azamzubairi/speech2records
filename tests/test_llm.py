"""The model backend: what is pinned, and what has to be said where.

Two things in `s2r.llm` are knowledge rather than code — that qwen3.5 returns
nothing useful with thinking on, and that Ollama's OpenAI-compatible endpoint
silently ignores `keep_alive`. Both were found the hard way and neither is
visible in the output when it regresses, so they are asserted here.
"""

from __future__ import annotations

from typing import Any

import pytest

from s2r.config import Settings
from s2r.llm import build_model_settings, preload


def test_reasoning_stays_disabled() -> None:
    """With thinking on, a structured-output request comes back empty.

    qwen3.5 spends the whole token budget reasoning and then emits nothing, so
    the call fails as retry exhaustion rather than as the budget problem it is.
    """
    assert Settings().llm.reasoning_effort == "none"
    assert build_model_settings(Settings())["openai_reasoning_effort"] == "none"


def test_decoding_is_deterministic() -> None:
    settings = build_model_settings(Settings())
    assert settings["temperature"] == 0.0
    assert settings["seed"] == 0


class _Response:
    def raise_for_status(self) -> None:
        return None


def test_preload_asks_the_native_endpoint_to_hold_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`keep_alive` is accepted and ignored on `/v1`; only the native path works.

    A future refactor that routes this through the OpenAI-compatible endpoint
    would still return 200 and still leave the model evicted after five
    minutes, so the endpoint is what this asserts.
    """
    import httpx

    sent: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        sent["url"] = url
        sent["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr(httpx, "post", fake_post)
    settings = Settings()

    assert preload(settings) is True
    assert sent["url"].endswith("/api/generate")
    assert "/v1/" not in sent["url"]
    assert sent["json"]["keep_alive"] == settings.llm.keep_alive
    # No prompt: this loads the weights, it does not generate.
    assert "prompt" not in sent["json"]


def test_preload_failure_is_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that is not up yet costs a slow first turn, nothing more."""
    import httpx

    def fake_post(url: str, **kwargs: Any) -> _Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", fake_post)
    assert preload(Settings()) is False
