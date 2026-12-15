"""CLI entrypoint for agent-cost-radar."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .models import MODELS
from .simulator import SimulationConfig, simulate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-cost-radar",
        description="Simulate multi-turn AI agent token burn, latency, and $ cost before running.",
    )
    parser.add_argument("--model", default="claude-sonnet-4", choices=sorted(MODELS.keys()), help="Model ID to simulate")
    parser.add_argument("--compare-all", action="store_true", help="Compare all supported models side by side")
    parser.add_argument("--turns", type=int, default=12, help="Agent loop turns (default: 12)")
    parser.add_argument("--system-tokens", type=int, default=3500, help="Initial system + tool schema tokens (default: 3500)")
    parser.add_argument("--tool-tokens", type=int, default=1200, help="Tool output tokens added per turn (default: 1200)")
    parser.add_argument("--output-tokens", type=int, default=450, help="Model output tokens per turn (default: 450)")
    parser.add_argument("--cache-hit", type=float, default=0.70, help="Prompt cache hit rate 0.0-1.0 (default: 0.70)")
    parser.add_argument("--compact-at", type=int, default=0, help="Compaction threshold in tokens (0 = off)")
    parser.add_argument("--subagents", type=int, default=0, help="Number of fan-out subagents (default: 0)")
    parser.add_argument("--subagent-turns", type=int, default=4, help="Turns per subagent (default: 4)")
    parser.add_argument("--retry-rate", type=float, default=0.0, help="Tool/turn retry rate 0.0-1.0 (default: 0.0)")
    parser.add_argument("--spike-factor", type=float, default=1.0, help="Tool output spike multiplier >=1.0 (default: 1.0)")
    parser.add_argument("--runs", type=int, default=1, help="Number of tasks to budget for (default: 1)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (0.0 <= args.cache_hit <= 1.0):
        print("Error: --cache-hit must be between 0.0 and 1.0", file=sys.stderr)
        return 2

    cfg = SimulationConfig(
        turns=args.turns,
        system_tokens=args.system_tokens,
        tool_tokens_per_turn=args.tool_tokens,
        output_tokens_per_turn=args.output_tokens,
        cache_hit_rate=args.cache_hit,
        compaction_threshold=args.compact_at,
        subagents=args.subagents,
        subagent_turns=args.subagent_turns,
        retry_rate=args.retry_rate,
        spike_factor=args.spike_factor,
    )

    targets = list(MODELS.values()) if args.compare_all else [MODELS[args.model]]
    results = [simulate(m, cfg) for m in targets]

    if args.as_json:
        payload = [
            {**asdict(r), "runs": args.runs, "total_cost_usd": round(r.cost_usd * args.runs, 6)}
            for r in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Agent Cost Radar | turns={cfg.turns} sys={cfg.system_tokens} tool={cfg.tool_tokens_per_turn} "
        f"out={cfg.output_tokens_per_turn} cache={int(cfg.cache_hit_rate * 100)}% "
        f"compact={cfg.compaction_threshold or 'off'} subagents={cfg.subagents} runs={args.runs}"
    )
    print("-" * 104)
    print(f"{'Model':<22} {'Provider':<10} {'Total Tok':>11} {'Peak Ctx':>10} {'Latency':>9} {'$/Task':>10} {'p95 $':>10} {'Total $':>10}")
    print("-" * 104)
    for r in sorted(results, key=lambda x: x.cost_usd):
        print(
            f"{r.model:<22} {r.provider:<10} {r.total_tokens:>11,} {r.peak_context_tokens:>10,} "
            f"{r.latency_sec:>7.1f}s ${r.cost_usd:>9.4f} ${r.p95_cost_usd:>9.4f} ${r.cost_usd * args.runs:>9.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
