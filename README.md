# agent-cost-radar

Interactive AI Agent Token, Context & Pricing Simulator (single-page Web App + zero-dependency Python CLI).

Model multi-turn AI agent loops—tool calls, prompt caching hit rates, context compaction, and subagent fan-out—across **Claude, GPT, Gemini, and DeepSeek** before running overnight loops.

## Quickstart (CLI)

```bash
pip install -e .
agent-cost-radar --compare-all --turns 15 --cache-hit 0.75 --subagents 3 --runs 100
```

## Web App

Open `index.html` directly in any browser (or host on GitHub Pages—zero build step, zero dependencies).
