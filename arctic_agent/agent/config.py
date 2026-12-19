"""Configuration and freezing for the shipping decision agent.

All deployment-specific values are read from environment variables so that no
secrets are hard-coded. The LLM defaults target DeepSeek's OpenAI-compatible
endpoint, but any compatible chat provider (including Doubao) can be used by
overriding the base URL, key and model.

Freezing implements the W9 discipline: once the calibration configuration is
frozen, no prompt, temperature, model, tool set or solver parameter may be
changed before the zero-shot validation run. A frozen object raises
:class:`FrozenError` on any attempted mutation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


class FrozenError(RuntimeError):
    """Raished when a frozen configuration is mutated."""


class Freezable:
    """Base class providing one-way freezing with recursive propagation."""

    _frozen: bool = False

    def freeze(self) -> None:
        for value in self.__dict__.values():
            if isinstance(value, Freezable):
                value.freeze()
        object.__setattr__(self, "_frozen", True)

    def is_frozen(self) -> bool:
        return self._frozen

    def __setattr__(self, name: str, value) -> None:
        if getattr(self, "_frozen", False):
            raise FrozenError(
                f"Cannot set {name}: the configuration is frozen (W9)."
            )
        object.__setattr__(self, name, value)


@dataclass
class LLMConfig(Freezable):
    """Chat-model configuration for the agent's reasoning steps."""

    base_url: str = field(
        default_factory=lambda: os.getenv(
            "LLM_BASE_URL", "https://api.deepseek.com"
        )
    )
    api_key: str = field(
        default_factory=lambda: os.getenv(
            "LLM_API_KEY",
            os.getenv("DEEPSEEK_API_KEY", os.getenv("OPENAI_API_KEY", "")),
        )
    )
    model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-flash")
    )
    # Low temperature is part of the reproducibility setup.
    temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "8192"))
    )
    # DeepSeek thinking is disabled by default for stable, reproducible tool
    # runs and to reserve the output budget for the visible decision. Set
    # LLM_DISABLE_THINKING=0 to re-enable reasoning_content.
    disable_thinking: bool = field(
        default_factory=lambda: os.getenv("LLM_DISABLE_THINKING", "1")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )


@dataclass
class AgentConfig(Freezable):
    """Top-level agent configuration bound to one event's information boundary."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    # Hard information cutoff; the RAG only exposes policy knowable by this year.
    cutoff_year: int = 2019
    event_key: str = "imo2020"
    max_iterations: int = 8
    enable_rag: bool = True

    @classmethod
    def for_event1(cls) -> "AgentConfig":
        return cls(cutoff_year=2019, event_key="imo2020")

    @classmethod
    def for_event2(cls) -> "AgentConfig":
        return cls(cutoff_year=2023, event_key="hfo2024")
