# SPT System — Synthetic Peer Tutoring

Dual-agent framework for factual accuracy and pedagogical accessibility.
Rebuilt clean from the paper with all Phase 1 fixes applied.

## Architecture

```
spt_system/
├── agents/
│   ├── agent_a.py          # Peer generator (mistral-small-latest)
│   └── agent_b.py          # Expert verifier (llama-3.1-8b via Groq)
├── core/
│   ├── models.py           # All Pydantic data models
│   ├── loop.py             # Generate-Critique-Refine loop (Algorithm 1)
│   ├── mops.py             # Multi-Objective Pedagogical Scoring (MOPS)
│   ├── style_metrics.py    # PPS and SDI computation
│   ├── zpd_controller.py   # ZPD phase transition gating
│   └── session_manager.py  # Top-level orchestrator
├── evaluation/
│   ├── reference_bank.py   # Expert answer bank (replaces synthetic BERTScore ref)
│   ├── novice_proxy.py     # Simulated student (Study 1)
│   ├── human_study.py      # Pre/post-test protocol (Study 2)
│   ├── simulation_runner.py # 5-condition experiment runner
│   └── stats_analysis.py   # All statistical tests
├── utils/
│   └── logger.py           # JSONL turn-by-turn telemetry
└── tests/
    └── test_core.py        # Unit tests (no API keys needed)
```

## Setup

```bash
# 1. Copy and fill in environment variables
cp .env.example .env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run tests (no API keys needed)
cd spt_system
pytest tests/ -v

# 4. Run a live chat session
python main.py --mode chat --topic derivatives

# 5. Run the full simulation experiment
python main.py --mode experiment --turns 10 --topics 10

# 6. Print human study protocol
python main.py --mode human-study --topic derivatives
```

## Key Design Changes from Original

| Original                      | Rebuilt                                                              |
| ----------------------------- | -------------------------------------------------------------------- |
| RLPF                          | MOPS (Multi-Objective Pedagogical Scoring) — honest label, same math |
| Synthetic BERTScore reference | Expert-curated ReferenceBank (textbook citations)                    |
| 5-turn sessions               | Configurable, default 10 turns                                       |
| Simulation only               | Simulation (Study 1) + Human study module (Study 2)                  |
| No reproducibility guarantee  | Full JSONL telemetry, seeded proxies, power analysis                 |

## Experimental Conditions

| Condition    | Generator                      | Critic | MOPS |
| ------------ | ------------------------------ | ------ | ---- |
| control      | mistral-small (expert persona) | No     | No   |
| baseline_a   | mistral-small (peer)           | No     | No   |
| baseline_b   | mistral-small (peer)           | Yes    | No   |
| spt_full     | mistral-small (peer)           | Yes    | Yes  |
| ext_baseline | llama-3.1-8b (single)          | No     | No   |

## API Keys Required

- `MISTRAL_API_KEY` — Agent A (mistral-small-latest)
- `GROQ_API_KEY` — Agent B (llama-3.1-8b-instant, fast + free tier)

## Human Study (Study 2 — addresses editor's core objection)

See `evaluation/human_study.py` for the full pre/post-test protocol.
Run `python main.py --mode human-study --topic derivatives` for the TA guide.

Target: 30 participants × 3 conditions (SPT Full, Expert-only, No-AI control).
Pre-test + post-test + optional 1-week retention test.
TA grades blindly to condition.
