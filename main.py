"""
spt_system/main.py
Entry point for running a live SPT tutoring session or the full experiment.

Usage:
  python main.py --mode chat --topic derivatives
  python main.py --mode experiment --turns 10
  python main.py --mode human-study --topic derivatives
"""

import argparse
import uuid
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt

load_dotenv()
console = Console()


def run_chat(topic: str, condition: str = "spt_full", turns: int = 10):
    """Run an interactive tutoring session."""
    from core.models import SessionConfig, MOPSWeightConfig
    from core.session_manager import SessionManager
    from evaluation.reference_bank import ReferenceBank
    from utils.logger import SessionLogger

    config = SessionConfig(
        session_id=f"live_{uuid.uuid4().hex[:8]}",
        topic=topic,
        max_turns=turns,
        persona="enthusiastic_explainer",
        enable_critic=True,
        enable_learner_model=True,
        enable_history=True,
    )

    bank    = ReferenceBank()
    logger  = SessionLogger()
    manager = SessionManager(config, bank, logger)

    console.print(f"\n[bold green]SPT Tutoring Session[/bold green]")
    console.print(f"Topic: [cyan]{topic}[/cyan] | Max turns: {turns}")
    console.print(f"Type your question. Type 'quit' to end.\n")

    query = Prompt.ask("[bold]You[/bold]")
    while query.lower() not in ("quit", "exit", "q"):
        response = manager.process_turn(student_query=query)
        console.print(f"\n[bold blue]Tutor:[/bold blue] {response}\n")
        summary = manager.get_session_summary()
        if summary["turns_completed"] >= turns:
            console.print("[dim]Session complete.[/dim]")
            break
        query = Prompt.ask("[bold]You[/bold]")

    console.print("\n[bold]Session Summary:[/bold]")
    import json
    console.print(json.dumps(manager.get_session_summary(), indent=2))


def run_experiment(n_turns: int = 5, n_topics: int = 10):
    """Run the full 5-condition experiment."""
    from evaluation.simulation_runner import run_main_experiment
    results = run_main_experiment(n_topics=n_topics, n_turns=n_turns)
    console.print("\n[bold green]Experiment complete![/bold green]")
    console.print("Results saved to ./logs/sessions.jsonl")


def run_human_study_setup(topic: str):
    """Print the human study protocol for a topic."""
    from evaluation.human_study import HumanStudyManager
    manager = HumanStudyManager()
    manager.print_protocol(topic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPT System")
    parser.add_argument("--mode", choices=["chat", "experiment", "human-study"], default="chat")
    parser.add_argument("--topic", default="derivatives")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--topics", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "chat":
        run_chat(args.topic, turns=args.turns)
    elif args.mode == "experiment":
        run_experiment(n_turns=args.turns, n_topics=args.topics)
    elif args.mode == "human-study":
        run_human_study_setup(args.topic)
