"""The local model backend, built once and shared.

Ollama is reached through Pydantic AI's `OllamaProvider`. Nothing here may point
at a hosted endpoint. The system's privacy property is that no hosted call is
possible, and this module is the single place where that could be violated.

Decoding settings are pinned here, from `config/settings.yaml`, rather than at
each call site: the model's shipped defaults are `temperature 1` / `top_p 0.95`
/ `presence_penalty 1.5`, and a forgotten override is invisible in the output.
"""

from __future__ import annotations

import logging
from functools import cache

from pydantic import BaseModel
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.ollama import OllamaProvider

from s2r.config import Settings

log = logging.getLogger(__name__)


@cache
def _model_for(base_url: str, model_name: str) -> OpenAIChatModel:
    log.info("Connecting to Ollama at %s (model=%s)", base_url, model_name)
    return OpenAIChatModel(model_name, provider=OllamaProvider(base_url=base_url))


def build_model(settings: Settings) -> OpenAIChatModel:
    """The chat model every agent runs against."""
    return _model_for(settings.ollama_openai_url, settings.llm.model)


def build_model_settings(settings: Settings) -> OpenAIChatModelSettings:
    """Deterministic decoding with reasoning disabled.

    `openai_reasoning_effort="none"` is load-bearing, not a tuning knob.
    qwen3.5 has thinking on by default, and for a structured-output request it
    spends the entire output budget reasoning and then emits nothing: the call
    fails with `finish_reason: length` and an empty message, which Pydantic AI
    surfaces as a retry exhaustion rather than as the token-budget problem it
    actually is. Extraction is simply non-functional with thinking enabled.

    Ollama's native `think: false` does **not** work through the
    OpenAI-compatible `/v1` endpoint — nor does
    `chat_template_kwargs: {"enable_thinking": false}`. Both are accepted and
    silently ignored. Only `reasoning_effort` takes effect on this path.

    `max_tokens` is a second line of defence: if a future model tag re-enables
    reasoning, the failure is a clean truncation rather than a mystery.

    Model residency is not settable here either — see `preload`.
    """
    llm = settings.llm
    return OpenAIChatModelSettings(
        temperature=llm.temperature,
        seed=llm.seed,
        timeout=llm.request_timeout_s,
        max_tokens=llm.max_tokens,
        openai_reasoning_effort=llm.reasoning_effort,
    )


def preload(settings: Settings) -> bool:
    """Load the model and hold it in memory. Returns whether it is resident.

    Ollama evicts a model five minutes after its last request. That default is
    reasonable for a shared server and wrong for this system: the speaker
    pauses between utterances, and the pause is exactly what costs them. A
    reload of the 9B weights was measured at 34 s against 0.28 s warm, so the
    turn after a break takes two orders of magnitude longer than the turn
    before it — which also puts a 34 s outlier into any latency figure measured
    over a real session.

    This is done over Ollama's native endpoint because the OpenAI-compatible
    `/v1` path accepts `keep_alive` in the request body and silently ignores
    it; the same is true of `chat_template_kwargs`. Verified by watching
    `ollama ps`: the residency deadline moves for `/api/generate` and does not
    move for `/v1/chat/completions`. `OLLAMA_KEEP_ALIVE` on the server does the
    same job, but it has to be remembered at every launch, and an evaluation
    run should not depend on how the server happened to be started.

    A request with no prompt loads the weights and returns; it generates
    nothing. Failure is not fatal — the model will simply load on first use, as
    before — so this reports rather than raises.
    """
    import httpx

    llm = settings.llm
    try:
        response = httpx.post(
            f"{settings.ollama_native_url}/api/generate",
            json={"model": llm.model, "keep_alive": llm.keep_alive},
            timeout=llm.load_timeout_s,
        )
        response.raise_for_status()
    except Exception as exc:
        log.warning(
            "Could not preload %s (%s); it will load on first use", llm.model, exc
        )
        return False
    log.info("Model %s resident for %s", llm.model, llm.keep_alive)
    return True


def build_agent[T: BaseModel](
    settings: Settings,
    output_model: type[T],
    system_prompt: str,
) -> Agent[None, T]:
    """One construction path for every agent.

    `PromptedOutput` rather than tool-calling, and this is measured rather than
    preferred: over four runs of one full German utterance, tool-calling failed
    4/4 with an Ollama-side HTTP 500 (`XML syntax error … element <function>
    closed by </parameter>`, Qwen's tool-call template breaking on a schema of
    realistic size) while prompted JSON succeeded 4/4 and was three times
    faster, 4.3 s against 13.6 s. Constrained JSON-schema decoding was ignored
    outright by Ollama 0.30.9 on both its endpoints.
    """
    agent: Agent[None, T] = Agent(
        build_model(settings),
        output_type=PromptedOutput(output_model),
        model_settings=build_model_settings(settings),
        retries=settings.llm.output_retries,
        system_prompt=system_prompt,
    )
    return agent
