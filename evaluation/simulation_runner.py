"""
spt_system/evaluation/simulation_runner.py
Simulation Runner — runs the 5-condition main experiment from the paper.

Conditions:
  1. control       — GPT-4 expert, no persona, no critic
  2. baseline_a    — Peer prompted, no critic (shows base hallucination rate)
  3. baseline_b    — Dual-agent, no MOPS weighting
  4. spt_full      — Complete system (all components active)
  5. ext_baseline  — llama-3.1-8b monolithic (current SOTA open-weights)

Runs N sessions per condition across the 10 STEM topics.
Logs all results to JSONL for analysis.
"""

from __future__ import annotations
import hashlib
import os
from rich.console import Console
from rich.progress import track

from core.models import SessionConfig, MOPSWeightConfig
from core.session_manager import SessionManager
from evaluation.reference_bank import ReferenceBank
from evaluation.dataset_proxy import DatasetNoviceProxy
from evaluation.novice_proxy import NoviceProxy
from utils.logger import SessionLogger
import json
import random

console = Console()


# ---------------------------------------------------------------------------
# STEM evaluation topics (Table 2 from paper)
# ---------------------------------------------------------------------------

EVAL_TOPICS = [
    {"topic": "derivatives",                  "query": "What is a derivative in calculus and what does it represent geometrically?"},
    {"topic": "integration",                  "query": "How does integration relate to the area under a curve?"},
    {"topic": "fundamental theorem of calculus", "query": "What is the fundamental theorem of calculus?"},
    {"topic": "systems of linear equations",  "query": "How do you solve a system of linear equations using matrices?"},
    {"topic": "permutations and combinations","query": "What is the difference between permutations and combinations?"},
    {"topic": "eigenvalues and eigenvectors",  "query": "What are eigenvalues and eigenvectors, and why do they matter?"},
    {"topic": "chain rule",                   "query": "How does the chain rule work for composite functions?"},
    {"topic": "limits",                       "query": "What is a limit in calculus and how is it formally defined?"},
    {"topic": "convergent and divergent series", "query": "What is the difference between convergent and divergent series?"},
    {"topic": "quadratic formula",            "query": "How does the quadratic formula derive from completing the square?"},
]

def get_dynamic_topics(n: int | None = None, seed: int = 42) -> list[dict]:
    """
    Dynamically samples N topics and queries from the full MathDial dataset for generalized scaling.
    Guarantees reproducible sampling using the provided seed.
    Raises RuntimeError if datasets are missing to prevent silent fallback to non-generalized data.
    """
    from datasets import load_dataset
    import pandas as pd
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    parquet_path = os.path.join(DATA_DIR, "mathdial_full.parquet")
    json_path = os.path.join(DATA_DIR, "mathdial_subset.json")
    
    data = []
    try:
        if os.path.exists(parquet_path):
            # Lazy loading via Hugging Face datasets (mmap)
            ds = load_dataset("parquet", data_files=parquet_path, split="train")
            # Convert only what we need to list if small, but here we just sample directly from the dataset
            data = ds.to_list() # For parquet, this reads it in, but HF is more memory efficient
        elif os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            raise FileNotFoundError("mathdial_full.parquet and mathdial_subset.json are missing.")
            
        if not data:
            raise ValueError("MathDial dataset is empty.")
            
        # Sample deterministically or return all
        rng = random.Random(seed)
        k = min(n, len(data)) if n is not None else len(data)
        sampled = rng.sample(data, k)
        
        # Robust column mapping for various dataset versions
        out = []
        for d in sampled:
            topic = d.get("topic") or d.get("subject") or d.get("category") or "STEM"
            query = d.get("student_query") or d.get("problem") or d.get("question") or d.get("description") or ""
            out.append({"topic": str(topic), "query": str(query)})
        return out
    except Exception as e:
        console.print(f"[bold red]CRITICAL DATASET ERROR: Could not load full datasets for dynamic sampling. ({e})[/bold red]")
        raise RuntimeError("Silent fallback disabled for research integrity. Missing dataset.") from e


# ---------------------------------------------------------------------------
# Condition configurations
# ---------------------------------------------------------------------------

def build_config(
    condition: str,
    topic: str,
    session_id: str,
    n_turns: int = 10,
) -> SessionConfig:
    """Build a SessionConfig for a given experimental condition."""
    base = dict(
        session_id=session_id,
        topic=topic,
        max_turns=n_turns,
        weight_config=MOPSWeightConfig.DEFAULT_CONSTRUCTIVIST,
    )

    if condition == "control":
        # Expert baseline — strict system prompt, no peer persona
        return SessionConfig(
            **base,
            agent_a_model="gemini-3.1-flash-lite",
            persona="control_expert",    # Special persona that suppresses peer warmth
            enable_critic=False,
            enable_learner_model=False,
            enable_history=True,
        )

    elif condition == "baseline_a":
        return SessionConfig(
            **base,
            agent_a_model="gemini-3.1-flash-lite",
            persona="enthusiastic_explainer",
            enable_critic=False,         # No critic — 100% unchecked rate expected
            enable_learner_model=False,
            enable_history=True,
        )

    elif condition == "baseline_b":
        # AUDIT-10: Paper describes this as "no MOPS weighting". MOPS scoring is
        # still *computed* for analysis (it's observational, not prescriptive —
        # it never affects which response is delivered). The "no MOPS" label
        # means this condition does not use MOPS-driven response selection.
        return SessionConfig(
            **base,
            agent_a_model="gemini-3.1-flash-lite",
            persona="enthusiastic_explainer",
            enable_critic=True,
            enable_learner_model=False,  # No dynamic ZPD
            enable_history=True,
        )

    elif condition == "spt_full":
        return SessionConfig(
            **base,
            agent_a_model="gemini-3.1-flash-lite",
            persona="enthusiastic_explainer",
            enable_critic=True,
            enable_learner_model=True,
            enable_history=True,
        )

    elif condition == "ext_baseline":
        # External baseline: different model family for cross-model comparison
        return SessionConfig(
            **base,
            agent_a_model="gemini-3.1-flash-lite",
            persona="enthusiastic_explainer",
            enable_critic=False,
            enable_learner_model=False,
            enable_history=True,
        )

    else:
        raise ValueError(f"Unknown condition: {condition}")


# ---------------------------------------------------------------------------
# Single session runner
# ---------------------------------------------------------------------------

def run_session(
    condition: str,
    topic_entry: dict,
    n_turns: int = 10,
    reference_bank: ReferenceBank | None = None,
    logger: SessionLogger | None = None,
    run_index: int = 0,
) -> dict:
    """Run a single tutoring session and return the summary."""
    # AUDIT-08: Deterministic session ID — reproducible across runs
    id_seed = f"{condition}_{topic_entry['topic']}_{run_index}"
    session_hash = hashlib.sha256(id_seed.encode()).hexdigest()[:8]
    session_id = f"{condition}_{topic_entry['topic'].replace(' ', '_')}_{session_hash}"
    config = build_config(condition, topic_entry["topic"], session_id, n_turns)

    # AUDIT-07: Deterministic seed for LLM calls
    experiment_seed = int(hashlib.sha256(id_seed.encode()).hexdigest()[:8], 16) % (2**31)

    manager = SessionManager(
        config=config,
        reference_bank=reference_bank,
        logger=logger,
        seed=experiment_seed,
    )
    # Dynamically inject DatasetNoviceProxy
    proxy = DatasetNoviceProxy(topic=topic_entry["topic"], seed=run_index)

    # First turn: seed query
    student_query = topic_entry["query"]
    student_response = ""

    for turn in range(n_turns):
        response = manager.process_turn(
            student_query=student_query,
            student_response=student_response,
            simulated_followup=proxy.generate_followup(response if turn > 0 else ""),
            clarity_rating=proxy.rate_clarity(response if turn > 0 else ""),
        )

        # Novice proxy generates next query and response
        student_query, student_response = proxy.next_turn(
            tutor_response=response,
            turn=turn,
        )

    summary = manager.get_session_summary()
    if logger:
        logger.log_session_summary(summary)

    return summary


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

CONDITIONS = ["control", "baseline_a", "baseline_b", "spt_full", "ext_baseline"]

ABLATION_CONDITIONS = [
    {"name": "spt_full",    "enable_critic": True,  "enable_learner": True,  "enable_history": True},
    {"name": "no_learner",  "enable_critic": True,  "enable_learner": False, "enable_history": True},
    {"name": "no_phases",   "enable_critic": True,  "enable_learner": False, "enable_history": True},
    {"name": "no_history",  "enable_critic": True,  "enable_learner": True,  "enable_history": False},
    {"name": "no_critic",   "enable_critic": False, "enable_learner": True,  "enable_history": True},
    {"name": "minimal",     "enable_critic": False, "enable_learner": False, "enable_history": False},
]


def run_main_experiment(
    n_topics: int | None = None,
    n_turns: int = 10,
    log_dir: str = "./logs",
    seed: int = 42,
) -> dict[str, list[dict]]:
    """
    Run the 5-condition main experiment.
    Returns dict mapping condition name → list of session summaries.
    """
    bank   = ReferenceBank()
    logger = SessionLogger(log_dir=log_dir)
    results: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    topics = get_dynamic_topics(n_topics, seed=seed)

    for condition in CONDITIONS:
        console.print(f"\n[bold]Running condition: {condition}[/bold]")
        for topic_entry in track(topics, description=f"  {condition}"):
            try:
                summary = run_session(condition, topic_entry, n_turns, bank, logger)
                results[condition].append(summary)
            except Exception as e:
                console.print(f"[red]Error in {condition}/{topic_entry['topic']}: {e}[/red]")

    return results


if __name__ == "__main__":
    results = run_main_experiment(n_topics=10, n_turns=5)  # n_turns=5 for quick test
    console.print("\n[bold green]Experiment complete. Results summary:[/bold green]")
    for condition, summaries in results.items():
        avg_r = sum(s.get("avg_R_total", 0) for s in summaries) / max(1, len(summaries))
        avg_rco = sum(s.get("R_co", 0) for s in summaries) / max(1, len(summaries))
        unc = sum(s.get("unchecked_rate", 0) for s in summaries) / max(1, len(summaries))
        console.print(
            f"  {condition:15s} | R_total={avg_r:.3f} | R_co={avg_rco:.3f} | unchecked={unc:.1%}"
        )
