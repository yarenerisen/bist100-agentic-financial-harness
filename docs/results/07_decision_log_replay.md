# Decision log and replay

Every question answered by the harness (`harness/run_agent.py`, level E) is written to `bist_llm/logs/<time>-<id>.json`
and to the episodic memory (`harness/memory.py`, SQLite). The same record is what `release/execution_traces.json`,
`release/live_check_traces.json` and the live demo (`release/demo.py`, `release/ui.py`, one file per answer in
`release/live_traces/`) contain.

## What a decision log records
Example: reference scenario 2, Turkish question (`logs/20261127-211124-7373d01b.json`, v5 adapter).

| Field | Content |
|---|---|
| `question`, `system_prompt`, `user_prompt` | exact inputs |
| `model` | backend, base model, adapter path and SHA-256 (`e2b2f84c…a104`), LoRA config, decoding (temperature 0, no sampling, seed 0, max 3,000 new tokens), library versions |
| `code_version` | git commit of the code that produced the answer |
| `workflow` | the 17 harness states in order, the agent role that owns each, what happened in it, timestamps |
| `model_turns` | every model output (tool calls and the answer) |
| `tool_calls` | tool, arguments, full result, start/end time, latency |
| `quality_gate`, `risk_gate` | gate decisions (`PASS_WITH_WARNINGS`: airlines peer group has fewer than 3 stocks) |
| `evidence_bundle` | observed context (tools, 74 numeric fields) and committed evidence: each number in the answer with the tool field it comes from |
| `answer_validation`, `answer_retries`, `answer_source` | validator result (`ok`), retries (0), `model` |
| `answer`, `state` | final answer and analytical state (`REJECT_SIGNAL`) |

Workflow of this example:

| State | Agent | Action |
|---|---|---|
| START | Harness | mode E: D + episodic memory + human review + decision log |
| SELECT_UNIVERSE | Financial Orchestrator | frozen universe: 79 series, data cut at 2026-09-10 |
| CHECK_DATA_QUALITY | Risk & Data Quality | quality gate PASS_WITH_WARNINGS for THYAO |
| RUN_PATTERN_AND_REVERSAL_ANALYSIS | Market & Relative-Value | `test_weekday_pattern` (2024–2025), `test_weekday_pattern` (2026) |
| BUILD_EVIDENCE | Financial Orchestrator | observed context: 2 tool outputs |
| RUN_BACKTEST | Strategy & Backtest | historical verification from `test_weekday_pattern` |
| RISK_GATE | Risk & Data Quality | PASS_WITH_WARNINGS |
| GENERATE_EXPLANATION | Financial Orchestrator | answer drafted by the model; validation ok |
| HUMAN_REVIEW | Human reviewer | skipped (run with `--review` to record a human decision and reason) |
| LOG_AND_CLOSE | Harness | decision log + episodic memory |

States without work for this question are logged as skipped (LOAD_MARKET_DATA, CALCULATE_TECHNICALS,
RUN_SECTOR_RELATIVE_ANALYSIS, LOAD_FUNDAMENTALS, LOAD_MACRO_CONTEXT, LOAD_NEWS_AND_SPEECH_CONTEXT, PREVIEW_STRATEGIES).

Evidence bundle, first committed evidence line:
> E1: Örneklem içi 2024-01-01 – 2025-12-31: 87 tam haftada 6 kez (%6.9); günler bağımsız olsaydı beklenen %5.9; tek yönlü binom p = 0.4059.

| Number | Tool field |
|---|---|
| 87 | `test_weekday_pattern:complete_weeks` |
| 6 | `test_weekday_pattern:pattern_occurrences` |
| 6.9 | `test_weekday_pattern:pattern_frequency_pct` |
| 5.9 | `test_weekday_pattern:expected_frequency_if_independent_pct` |
| 0.4059 | `test_weekday_pattern:binomial_p_value_one_sided` |

## Replay
`python -m harness.run_agent --replay logs/<file>.json` re-executes every logged tool call and compares the outputs
with the logged ones. All 10 reference-scenario logs of the v5 run reproduce exactly:

| Log | State | Tool outputs reproduced |
|---|---|---|
| 23c40dab (S1 TR) | WATCH | true |
| 148dea0b (S1 EN) | WATCH | true |
| 7373d01b (S2 TR) | REJECT_SIGNAL | true |
| 2decb362 (S2 EN) | REJECT_SIGNAL | true |
| b48867e5 (S3 TR) | WATCH | true |
| e448d01d (S3 EN) | WATCH | true |
| 3437a4b2 (S4 TR) | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | true |
| 8a038d17 (S4 EN) | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | true |
| 55922b4b (S5 TR) | INVESTIGATE | true |
| 889d7944 (S5 EN) | INVESTIGATE | true |

`python -m harness.run_agent --bundle logs/<file>.json` prints the evidence bundle of a log.
Model-side reproducibility (the same question answered again gives the same state, tool calls and answer at
temperature 0) is measured in the report (section 8.3: 15 questions × 3 runs, 100%).
