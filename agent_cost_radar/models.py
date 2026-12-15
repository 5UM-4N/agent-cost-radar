"""Model pricing (USD per 1M tokens) and throughput estimates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    tokens_per_sec: float


MODELS: dict[str, ModelSpec] = {
    "claude-opus-4": ModelSpec("claude-opus-4", "Anthropic", 15.00, 1.50, 75.00, 50.0),
    "claude-sonnet-4": ModelSpec("claude-sonnet-4", "Anthropic", 3.00, 0.30, 15.00, 75.0),
    "claude-3.5-haiku": ModelSpec("claude-3.5-haiku", "Anthropic", 0.80, 0.08, 4.00, 130.0),
    "gpt-4o": ModelSpec("gpt-4o", "OpenAI", 2.50, 1.25, 10.00, 95.0),
    "o3-mini": ModelSpec("o3-mini", "OpenAI", 1.10, 0.55, 4.40, 80.0),
    "gpt-4o-mini": ModelSpec("gpt-4o-mini", "OpenAI", 0.15, 0.075, 0.60, 150.0),
    "gemini-2.5-pro": ModelSpec("gemini-2.5-pro", "Google", 1.25, 0.31, 10.00, 85.0),
    "gemini-2.5-flash": ModelSpec("gemini-2.5-flash", "Google", 0.15, 0.0375, 0.60, 190.0),
    "gemini-2.5-flash-lite": ModelSpec("gemini-2.5-flash-lite", "Google", 0.075, 0.01875, 0.30, 240.0),
    "deepseek-chat": ModelSpec("deepseek-chat", "DeepSeek", 0.27, 0.07, 1.10, 65.0),
    "deepseek-reasoner": ModelSpec("deepseek-reasoner", "DeepSeek", 0.55, 0.14, 2.19, 45.0),
    "qwen-2.5-72b": ModelSpec("qwen-2.5-72b", "Qwen", 0.35, 0.09, 0.40, 90.0),
}
