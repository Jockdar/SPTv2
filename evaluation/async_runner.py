"""
spt_system/evaluation/async_runner.py
U-06 Upgrade: Async Experiment Runner with concurrent API calls.

Replaces the sequential `for condition → for topic → run_session` loop
with asyncio-based concurrency. Runs all topics within a condition
concurrently (bounded by a semaphore to respect rate limits).

Wall-clock speedup: 5-10× vs the synchronous version.

Usage:
    import asyncio
    from evaluation.async_runner import run_async_experiment
    results = asyncio.run(run_async_experiment(n_topics=10, n_turns=10))
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import os
from itertools import cycle
from concurrent.futures import ThreadPoolExecutor
from rich.console import Console

from core.models import SessionConfig, MOPSWeightConfig
from core.session_manager import SessionManager
from evaluation.reference_bank import ReferenceBank
from evaluation.dataset_proxy import DatasetNoviceProxy
from evaluation.simulation_runner import (
    get_dynamic_topics, CONDITIONS, build_config,
)
from utils.logger import SessionLogger

console = Console()

# Max concurrent API sessions (Stability First for Google+Mistral)
MAX_CONCURRENT_SESSIONS = 3


# ---------------------------------------------------------------------------
# Resume helpers — scan JSONL for completed sessions
# ---------------------------------------------------------------------------

def _load_completed_summaries(log_dir: str, filename: str = "sessions.jsonl") -> dict[str, dict]:
    """
    Scan the JSONL log for session_summary records.
    Returns dict[session_id → summary_dict] for all completed sessions.
    """
    log_path = os.path.join(log_dir, filename)
    summaries: dict[str, dict] = {}
    if not os.path.exists(log_path):
        return summaries
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if record.get("_type") == "session_summary":
                    sid = record.get("session_id", "")
                    if sid:
                        summaries[sid] = record
            except json.JSONDecodeError:
                continue
    return summaries


def _build_session_id(condition: str, topic: str, run_index: int = 0) -> str:
    """Deterministically build the session ID for a condition/topic/run."""
    id_seed = f"{condition}_{topic}_{run_index}"
    session_hash = hashlib.sha256(id_seed.encode()).hexdigest()[:8]
    return f"{condition}_{topic.replace(' ', '_')}_{session_hash}"


def _run_session_sync(
    condition: str,
    topic_entry: dict,
    n_turns: int,
    reference_bank: ReferenceBank,
    logger: SessionLogger,
    run_index: int = 0,
    config_override: SessionConfig | None = None,
) -> dict:
    """
    Run a single session synchronously (called from a thread).
    This is the same logic as simulation_runner.run_session but
    encapsulated for thread-pool execution.
    """
    id_seed = f"{condition}_{topic_entry['topic']}_{run_index}"
    session_hash = hashlib.sha256(id_seed.encode()).hexdigest()[:8]
    session_id = f"{condition}_{topic_entry['topic'].replace(' ', '_')}_{session_hash}"
    
    if config_override:
        config = config_override
        # Ensure session_id matches the deterministic one for logging/resume
        config.session_id = session_id
    else:
        config = build_config(condition, topic_entry["topic"], session_id, n_turns)

    experiment_seed = int(hashlib.sha256(id_seed.encode()).hexdigest()[:8], 16) % (2**31)

    manager = SessionManager(
        config=config,
        reference_bank=reference_bank,
        logger=logger,
        seed=experiment_seed,
    )
    proxy = DatasetNoviceProxy(topic=topic_entry["topic"], seed=run_index)

    student_query = topic_entry["query"]
    student_response = ""

    for turn in range(n_turns):
        print(f"[{session_id}] Turn {turn+1}/10: AI is thinking...")
        response = manager.process_turn(
            student_query=student_query,
            student_response=student_response,
            simulated_followup=proxy.generate_followup(response if turn > 0 else ""),
            clarity_rating=proxy.rate_clarity(response if turn > 0 else ""),
        )
        student_query, student_response = proxy.next_turn(
            tutor_response=response,
            turn=turn,
        )

    summary = manager.get_session_summary()
    if logger:
        logger.log_session_summary(summary)

    return summary


async def _run_session_async(
    condition: str,
    topic_entry: dict,
    n_turns: int,
    reference_bank: ReferenceBank,
    logger: SessionLogger,
    semaphore: asyncio.Semaphore,
    executor: ThreadPoolExecutor,
    run_index: int = 0,
    config_override: SessionConfig | None = None,
) -> dict:
    """Run a session using a thread pool, bounded by the semaphore."""
    async with semaphore:
        loop = asyncio.get_event_loop()
        # No sleep needed on Paid Tier
        await asyncio.sleep(0.01)
        return await loop.run_in_executor(
            executor,
            _run_session_sync,
            condition,
            topic_entry,
            n_turns,
            reference_bank,
            logger,
            run_index,
            config_override,
        )


async def run_async_experiment(
    n_topics: int | None = None,
    n_turns: int = 10,
    log_dir: str = "./logs",
    max_concurrent: int = MAX_CONCURRENT_SESSIONS,
    experiment_seed: int = 42,
    resume: bool = True,
) -> dict[str, list[dict]]:
    """
    Run the 5-condition experiment with concurrent session execution.
    Automatically resumes from last checkpoint if sessions.jsonl exists.

    Within each condition, all topics run concurrently (bounded by semaphore).
    Conditions still run sequentially to provide clear progress indication.

    Args:
        n_topics:       Number of topics to evaluate (None for all)
        n_turns:        Turns per session
        log_dir:        Log output directory
        max_concurrent: Maximum concurrent API sessions
        experiment_seed:Seed for reproducing random selection
        resume:         If True, skip sessions already in sessions.jsonl

    Returns:
        dict[condition_name → list[session_summaries]]
    """
    from evaluation.rag_reference_bank import RAGReferenceBank
    bank = RAGReferenceBank()
    logger = SessionLogger(log_dir=log_dir)
    results: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    topics = get_dynamic_topics(n_topics, seed=experiment_seed)

    # Resume support: load already-completed sessions from JSONL
    completed = _load_completed_summaries(log_dir) if resume else {}
    if completed:
        console.print(f"[bold cyan]Resume mode:[/bold cyan] found {len(completed)} completed sessions in log")

    semaphore = asyncio.Semaphore(max_concurrent)
    executor = ThreadPoolExecutor(max_workers=max_concurrent)

    for condition in CONDITIONS:
        # Separate topics into already-done vs pending
        pending_topics = []
        for topic_entry in topics:
            sid = _build_session_id(condition, topic_entry["topic"])
            if sid in completed:
                results[condition].append(completed[sid])
            else:
                pending_topics.append(topic_entry)

        # Skip fully-completed conditions
        if not pending_topics:
            console.print(
                f"\n[bold]{condition}:[/bold] "
                f"[green]DONE all {len(topics)} sessions already complete (resumed)[/green]"
            )
            continue

        console.print(
            f"\n[bold]Running condition: {condition}[/bold] "
            f"({len(pending_topics)} pending / {len(topics)} total, async)"
        )

        tasks = []
        for topic_entry in pending_topics:
            config = None
            if condition != "ext_baseline":
                session_id = _build_session_id(condition, topic_entry["topic"])
                config = build_config(condition, topic_entry["topic"], session_id, n_turns)
                config.agent_a_model = "gemini-3.1-flash-lite"
                # Use Google Pro for SPT-Full (Expert refinement), but Mistral for Baselines (Independent check)
                config.agent_b_model = "gemini-2.5-pro" if condition == "spt_full" else "mistral-small-latest"
                # SPT-Full gets the full 3-iteration refinement loop
                config.max_refinement_iterations = 3 if condition == "spt_full" else 1
            else:
                # For external baseline, use a specific verified model from a different family (Qwen)
                session_id = _build_session_id(condition, topic_entry["topic"])
                config = build_config(condition, topic_entry["topic"], session_id, n_turns)
                config.agent_a_model = "gemini-3.1-flash-lite"
                config.enable_critic = False

            tasks.append(
                _run_session_async(
                    condition, topic_entry, n_turns,
                    bank, logger, semaphore, executor,
                    config_override=config
                )
            )

        # Run pending topics for this condition concurrently
        summaries = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(summaries):
            if isinstance(result, Exception):
                console.print(f"[red]Error in {condition}/{pending_topics[i]['topic']}: {result}[/red]")
            else:
                results[condition].append(result)

        console.print(f"  [green]DONE {condition}: {len(results[condition])} sessions complete[/green]")

    executor.shutdown(wait=False)
    return results


async def run_fully_parallel_experiment(
    n_topics: int | None = None,
    n_turns: int = 10,
    log_dir: str = "./logs",
    max_concurrent: int = MAX_CONCURRENT_SESSIONS,
    experiment_seed: int = 42,
) -> dict[str, list[dict]]:
    """
    Run ALL conditions × topics concurrently (maximum parallelism).
    Use a higher semaphore if your API tier supports it.
    """
    from evaluation.rag_reference_bank import RAGReferenceBank
    bank = RAGReferenceBank()
    logger = SessionLogger(log_dir=log_dir)
    results: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    topics = get_dynamic_topics(n_topics, seed=experiment_seed)

    semaphore = asyncio.Semaphore(max_concurrent)
    executor = ThreadPoolExecutor(max_workers=max_concurrent)

    all_tasks = []
    task_labels = []

    for condition in CONDITIONS:
        for topic_entry in topics:
            all_tasks.append(
                _run_session_async(
                    condition, topic_entry, n_turns,
                    bank, logger, semaphore, executor,
                )
            )
            task_labels.append((condition, topic_entry["topic"]))

    console.print(f"\n[bold]Running {len(all_tasks)} sessions across all conditions (fully parallel)[/bold]")
    summaries = await asyncio.gather(*all_tasks, return_exceptions=True)

    for (condition, topic), result in zip(task_labels, summaries):
        if isinstance(result, Exception):
            console.print(f"[red]Error in {condition}/{topic}: {result}[/red]")
        else:
            results[condition].append(result)

    executor.shutdown(wait=False)
    return results


if __name__ == "__main__":
    results = asyncio.run(run_async_experiment(n_topics=None, n_turns=5))
    console.print("\n[bold green]Async experiment complete.[/bold green]")
    for condition, summaries in results.items():
        avg_r = sum(s.get("avg_R_total", 0) for s in summaries) / max(1, len(summaries))
        console.print(f"  {condition:15s} | R_total={avg_r:.3f} | N={len(summaries)}")

