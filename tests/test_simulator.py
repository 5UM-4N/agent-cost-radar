"""Unit tests for agent-cost-radar."""

from __future__ import annotations

import json
import unittest
from io import StringIO
from unittest.mock import patch

from agent_cost_radar.cli import main
from agent_cost_radar.models import MODELS
from agent_cost_radar.simulator import SimulationConfig, simulate


class TestSimulator(unittest.TestCase):
    def test_compaction_reduces_peak_context(self) -> None:
        no_compact = simulate(MODELS["claude-sonnet-4"], SimulationConfig(turns=20, compaction_threshold=0))
        with_compact = simulate(MODELS["claude-sonnet-4"], SimulationConfig(turns=20, compaction_threshold=12000))
        self.assertLess(with_compact.peak_context_tokens, no_compact.peak_context_tokens)
        self.assertGreater(with_compact.compactions, 0)

    def test_subagent_fanout_increases_tokens_and_cost(self) -> None:
        base = simulate(MODELS["gpt-4o"], SimulationConfig(turns=10, subagents=0))
        fanout = simulate(MODELS["gpt-4o"], SimulationConfig(turns=10, subagents=3, subagent_turns=4))
        self.assertGreater(fanout.total_tokens, base.total_tokens)
        self.assertGreater(fanout.cost_usd, base.cost_usd)

    def test_retry_and_spike_increase_p95_tail_cost(self) -> None:
        res = simulate(MODELS["claude-opus-4"], SimulationConfig(turns=10, retry_rate=0.2, spike_factor=2.0))
        self.assertGreater(res.p95_cost_usd, res.cost_usd)

    def test_cli_json_compare_all(self) -> None:
        buf = StringIO()
        with patch("sys.stdout", buf):
            rc = main(["--compare-all", "--turns", "8", "--runs", "50", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data), len(MODELS))
        self.assertEqual(data[0]["runs"], 50)


if __name__ == "__main__":
    unittest.main()
