"""Runtime settings, loaded once from `config/settings.yaml`.

Precedence, lowest to highest: the settings file, then environment variables of
the form ``S2R_<SECTION>_<KEY>``, then CLI flags applied by the caller.

Reproducible runs depend on values that are easy to leave at a default and
impossible to notice afterwards — the model's shipped sampling settings, its
thinking mode, Whisper's compute type. All of them are declared in the file
with a comment explaining the consequence, and every stage reads them from
this object rather than carrying its own literal.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

log = logging.getLogger(__name__)

DEFAULT_SETTINGS_FILE = Path("config/settings.yaml")
ENV_PREFIX = "S2R_"

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]


class SettingsError(Exception):
    """The settings file is missing, malformed, or fails validation."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsSettings(_Section):
    schema_file: Path = Path("config/schema.yaml")
    prompts_dir: Path = Path("prompts")
    data_dir: Path = Path("data")
    gold_dir: Path = Path("data/gold")


class LLMSettings(_Section):
    model: str = "qwen3.5:9b"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 2048
    reasoning_effort: ReasoningEffort = "none"
    output_retries: int = 3
    request_timeout_s: float = 120.0
    health_timeout_s: float = 5.0
    keep_alive: str = "30m"
    load_timeout_s: float = 300.0


class WhisperSettings(_Section):
    model: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "float16"
    beam_size: int = 5
    vad_filter: bool = True
    silence_peak: float = Field(default=0.01, ge=0.0, le=1.0)
    sample_rate: int = 16_000


class RoutingSettings(_Section):
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    abstain_token: str = "unknown"
    name_token_min_length: int = Field(default=4, ge=1)


class UISettings(_Section):
    port: int = 7860
    records_shown: int = 25


class Settings(_Section):
    """Everything the pipeline needs to know that is not in the schema."""

    paths: PathsSettings = Field(default_factory=PathsSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    whisper: WhisperSettings = Field(default_factory=WhisperSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    ui: UISettings = Field(default_factory=UISettings)

    @property
    def database_path(self) -> Path:
        return self.paths.data_dir / "records.db"

    @property
    def ollama_openai_url(self) -> str:
        """Ollama's OpenAI-compatible endpoint, which OllamaProvider expects."""
        return self.llm.base_url.rstrip("/") + "/v1"

    @property
    def ollama_native_url(self) -> str:
        """Ollama's own endpoint, for the few controls `/v1` does not carry."""
        return self.llm.base_url.rstrip("/")

    def describe(self) -> dict[str, str]:
        """Flat ``section.key = value`` snapshot for logs and experiment files."""
        flat: dict[str, str] = {}
        for section, values in self.model_dump(mode="json").items():
            for key, value in values.items():
                flat[f"{section}.{key}"] = str(value)
        return flat


def _read_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SettingsError(f"{path}: settings file not found")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SettingsError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SettingsError(f"{path}: expected a mapping at the top level")
    return raw


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Overlay ``S2R_<SECTION>_<KEY>`` variables. Sections are single words."""
    sections = set(Settings.model_fields)
    for name, value in os.environ.items():
        if not name.startswith(ENV_PREFIX) or name == "S2R_SETTINGS":
            continue
        section, _, key = name[len(ENV_PREFIX) :].lower().partition("_")
        if section not in sections or not key:
            log.warning("Ignoring unknown settings override %s", name)
            continue
        data.setdefault(section, {})[key] = value
    return data


def load_settings(path: Path | None = None) -> Settings:
    """Load the settings file and apply environment overrides."""
    chosen = path or Path(os.environ.get("S2R_SETTINGS") or DEFAULT_SETTINGS_FILE)
    data = _apply_env_overrides(_read_file(chosen))
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise SettingsError(f"{chosen}: {exc}") from exc
