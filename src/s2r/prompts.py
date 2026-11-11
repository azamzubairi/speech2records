"""Agent instructions and user-facing strings, loaded once from `prompts/`.

Layout::

    prompts/
      routing.md, extraction.md, extraction_repeat.md, clarification.md,
      clarification_answer.md
      messages/<language>.yaml

Each `.md` file may open with ``<!-- placeholders: a, b -->``; the set is checked
against the ``{tokens}`` actually used in the file at load time, so a typo in a
prompt fails at startup rather than at the first inference. Messages are chosen
by the schema's ``language`` and may be overridden per schema.

Nothing in `src/s2r/` contains prompt text or a user-facing sentence in any
language; this module is the only way either reaches the code.
"""

from __future__ import annotations

import logging
import re
import string
from pathlib import Path
from typing import Any

import yaml

from s2r.config import Settings
from s2r.schema import Domain

log = logging.getLogger(__name__)

_PLACEHOLDER_HEADER = re.compile(
    r"^<!--\s*placeholders:\s*(?P<names>[^>]*?)\s*-->\s*\n"
)
_HTML_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)


class PromptError(Exception):
    """A prompt or message file is missing, malformed, or used incorrectly."""


def _placeholders_in(template: str) -> set[str]:
    return {
        field
        for _, field, _, _ in string.Formatter().parse(template)
        if field is not None and field != ""
    }


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = str(value)
    return flat


class Prompts:
    """The rendered-text side of the pipeline, for one language."""

    def __init__(
        self, directory: Path, language: str, overrides: dict[str, str]
    ) -> None:
        self.directory = Path(directory)
        self.language = language
        self._templates = self._load_templates()
        self._messages = self._load_messages(overrides)

    # -- loading ---------------------------------------------------------

    def _load_templates(self) -> dict[str, str]:
        if not self.directory.is_dir():
            raise PromptError(f"{self.directory}: prompts directory not found")
        templates: dict[str, str] = {}
        for path in sorted(self.directory.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            declared: set[str] | None = None
            header = _PLACEHOLDER_HEADER.match(text)
            if header:
                names = header.group("names").strip()
                declared = {n.strip() for n in names.split(",") if n.strip()}
            body = _HTML_COMMENT.sub("", text).strip() + "\n"
            used = _placeholders_in(body)
            if declared is not None and declared != used:
                raise PromptError(
                    f"{path}: declares placeholders {sorted(declared)} "
                    f"but uses {sorted(used)}"
                )
            templates[path.stem] = body
        if not templates:
            raise PromptError(f"{self.directory}: no .md prompt files")
        return templates

    def _load_messages(self, overrides: dict[str, str]) -> dict[str, str]:
        path = self.directory / "messages" / f"{self.language}.yaml"
        if not path.is_file():
            raise PromptError(
                f"{path}: no messages for language {self.language!r}; "
                "add the file or change the schema's `language`"
            )
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise PromptError(f"{path}: invalid YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise PromptError(f"{path}: expected a mapping at the top level")
        messages = _flatten(raw)
        unknown = set(overrides) - set(messages)
        if unknown:
            raise PromptError(
                f"schema `messages:` overrides unknown keys: {sorted(unknown)}"
            )
        messages.update(overrides)
        return messages

    # -- use -------------------------------------------------------------

    @property
    def template_names(self) -> list[str]:
        return sorted(self._templates)

    def render(self, name: str, **placeholders: Any) -> str:
        """Render an agent prompt. A missing placeholder is a hard error."""
        try:
            template = self._templates[name]
        except KeyError:
            raise PromptError(
                f"no prompt {name!r}; have {self.template_names}"
            ) from None
        try:
            return template.format(**placeholders)
        except KeyError as exc:
            raise PromptError(f"prompt {name!r} needs placeholder {exc}") from None

    def message(self, key: str, **placeholders: Any) -> str:
        """A user-facing string in the schema's language."""
        try:
            template = self._messages[key]
        except KeyError:
            raise PromptError(
                f"no message {key!r} for language {self.language!r}"
            ) from None
        try:
            return template.format(**placeholders)
        except KeyError as exc:
            raise PromptError(f"message {key!r} needs placeholder {exc}") from None

    def weekday_names(self) -> list[str]:
        """Weekday names in the speech language, Monday first.

        A spoken weekday is matched against these to compute its date.
        """
        return [self.message(f"weekday.{n}") for n in range(1, 8)]

    def schema_hints(self) -> dict[str, str]:
        """Type-keyed suffixes for field descriptions in the extraction schema."""
        prefix = "schema."
        return {
            key[len(prefix) :]: value
            for key, value in self._messages.items()
            if key.startswith(prefix)
        }


def load_prompts(settings: Settings, domain: Domain) -> Prompts:
    """Prompts and messages for the given schema's language."""
    return Prompts(settings.paths.prompts_dir, domain.language, dict(domain.messages))
