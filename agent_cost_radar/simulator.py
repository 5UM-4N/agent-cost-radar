"""Multi-turn AI agent loop token, latency, and cost simulator."""

from __future__ import annotations

from dataclasses import dataclass

from .models import ModelSpec


@dataclass
class SimulationConfig:
    turns: int = 12
    system_tokens: int = 3500
    tool_tokens_per_turn: int = 1200
    output_tokens_per_turn: int = 450
    cache_hit_rate: float = 0.70
    compaction_threshold: int = 0
    subagents: int = 0
    subagent_turns: int = 4
    retry_rate: float = 0.0
    spike_factor: float = 1.0


@dataclass
class SimulationResult:
    model: str
    provider: str
    uncached_input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int
    peak_context_tokens: int
    compactions: int
    latency_sec: float
    cost_usd: float
    p95_cost_usd: float


def _simulate_loop(
    turns: int,
    system_tokens: int,
    tool_tokens_per_turn: int,
    output_tokens_per_turn: int,
    cache_hit_rate: float,
    compaction_threshold: int,
) -> tuple[int, int, int, int, int]:
    """Return (uncached_in, cached_in, out_tok, peak_ctx, compactions)."""
    ctx = system_tokens
    uncached_in = 0
    cached_in = 0
    out_tok = 0
    peak_ctx = ctx
    compactions = 0

    for turn_idx in range(turns):
        if compaction_threshold > 0 and ctx > compaction_threshold:
            ctx = max(system_tokens, int(compaction_threshold * 0.35))
            compactions += 1

        # Turn 0 has no prior conversation cache; subsequent turns cache prefix.
        effective_cache = cache_hit_rate if turn_idx > 0 else 0.0
        cached = int(ctx * effective_cache)
        uncached = ctx - cached

        cached_in += cached
        uncached_in += uncached
        out_tok += output_tokens_per_turn
        peak_ctx = max(peak_ctx, ctx)

        ctx += tool_tokens_per_turn + output_tokens_per_turn

    return uncached_in, cached_in, out_tok, peak_ctx, compactions


def simulate(model: ModelSpec, cfg: SimulationConfig) -> SimulationResult:
    """Simulate a full agent task including optional subagent fan-out."""
    u_in, c_in, out, peak, compactions = _simulate_loop(
        cfg.turns,
        cfg.system_tokens,
        cfg.tool_tokens_per_turn,
        cfg.output_tokens_per_turn,
        cfg.cache_hit_rate,
        cfg.compaction_threshold,
    )

    if cfg.subagents > 0 and cfg.subagent_turns > 0:
        su_in, sc_in, sout, speak, scomp = _simulate_loop(
            cfg.subagent_turns,
            max(1500, cfg.system_tokens // 2),
            cfg.tool_tokens_per_turn,
            cfg.output_tokens_per_turn,
            cfg.cache_hit_rate,
            cfg.compaction_threshold,
        )
        u_in += su_in * cfg.subagents
        c_in += sc_in * cfg.subagents
        out += sout * cfg.subagents
        peak = max(peak, speak)
        compactions += scomp * cfg.subagents

    cost = (
        (u_in * model.input_per_1m)
        + (c_in * model.cached_input_per_1m)
        + (out * model.output_per_1m)
    ) / 1_000_000.0

    # Latency: output generation time + ~0.35s network/prefill overhead per turn.
    total_turns = cfg.turns + (cfg.subagent_turns if cfg.subagents > 0 else 0)
    latency_sec = (out / model.tokens_per_sec) + (total_turns * 0.35)

    # Retry & tool-spike tail modeling (p95): extra turns + occasional large tool dumps.
    retry_mult = 1.0 + (cfg.retry_rate * 1.8)
    spike_mult = 1.0 + max(0.0, cfg.spike_factor - 1.0) * 0.25
    p95_cost = cost * retry_mult * spike_mult

    return SimulationResult(
        model=model.id,
        provider=model.provider,
        uncached_input_tokens=u_in,
        cached_input_tokens=c_in,
        output_tokens=out,
        total_tokens=u_in + c_in + out,
        peak_context_tokens=peak,
        compactions=compactions,
        latency_sec=latency_sec,
        cost_usd=cost,
        p95_cost_usd=p95_cost,
    )
