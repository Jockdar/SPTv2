"""
spt_system/core/session_manager.py
Session Manager — the top-level orchestrator.

Coordinates:
  - Agent A (peer generator)
  - Agent B (expert critic)
  - Generate-Critique-Refine loop
  - MOPS reward computation
  - PPS/SDI style metrics
  - ZPD phase transitions
  - Full turn-by-turn telemetry logging
"""

from __future__ import annotations
import uuid
import time
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from agents.agent_a import AgentA
from agents.agent_b import AgentB
from core.loop import generate_critique_refine
from core.mops import compute_mops
from core.style_metrics import compute_style_metrics
from core.zpd_controller import update_session_state
from core.models import (
    SessionConfig,
    SessionState,
    TurnLog,
    ZPDPhase,
    MOPSWeightConfig,
)
from utils.logger import SessionLogger
from evaluation.reference_bank import ReferenceBank

console = Console()


class SessionManager:
    """
    Manages a complete SPT tutoring session.

    Usage:
        config = SessionConfig(session_id="s001", topic="derivatives")
        manager = SessionManager(config)
        response = manager.process_turn("What is a derivative?", student_response="")
        print(response)
    """

    def __init__(
        self,
        config: SessionConfig,
        reference_bank: ReferenceBank | None = None,
        logger: SessionLogger | None = None,
        seed: int | None = None,
    ):
        self.config = config
        self.state  = SessionState(config=config)
        self.logger = logger or SessionLogger()
        self.reference_bank = reference_bank or ReferenceBank()

        # AUDIT-07: Propagate seed for reproducible LLM outputs
        self.agent_a = AgentA(model=config.agent_a_model, seed=seed)
        self.agent_b = AgentB(model=config.agent_b_model, seed=seed)

    def process_turn(
        self,
        student_query: str,
        student_response: str = "",
        simulated_followup: str = "",
        clarity_rating: float = 3.0,
    ) -> str:
        """
        Process one conversational turn.

        Args:
            student_query:       What the student just said / asked
            student_response:    Student's answer if they answered a question
            simulated_followup:  Simulated follow-up for engagement scoring
            clarity_rating:      1-5 clarity rating from student/simulation

        Returns:
            The final accepted response to deliver to the student
        """
        if self.state.turn_count >= self.config.max_turns:
            return "We've covered a lot of ground! Feel free to start a new session to continue exploring."

        self.state.turn_count += 1
        turn_start = time.time()

        # --- 1. Look up reference answer ---
        reference_answer = self.reference_bank.lookup(
            topic=self.config.topic,
            query=student_query,
        )

        # --- 2. Run Generate-Critique-Refine loop ---
        loop_result = generate_critique_refine(
            query=student_query,
            state=self.state,
            agent_a=self.agent_a,
            agent_b=self.agent_b,
            reference_answer=reference_answer,
            K=self.config.max_refinement_iterations,
        )

        # --- 3. Compute MOPS reward ---
        reward, style_meta = compute_mops(
            verifier_output=loop_result.verifier_output,
            explanation=loop_result.final_response,
            student_query=student_query,
            student_response=student_response,
            simulated_followup=simulated_followup,
            clarity_rating=clarity_rating,
            weight_config=self.config.weight_config,
        )

        # --- 4. Compute PPS / SDI style metrics ---
        # AUDIT-09: SDI uses previous turn's actual PPS, not the running average.
        # On first turn, last_pps is None → use 1.0 (SDI = 0.0 by definition).
        previous_turn_pps = self.state.last_pps if self.state.last_pps is not None else 1.0
        style_metrics = compute_style_metrics(
            original_explanation=loop_result.agent_a_initial,
            final_explanation=loop_result.final_response,
            previous_pps=previous_turn_pps,
        )
        self.state.update_style_running_avg(style_metrics.pps, style_metrics.sdi)
        self.state.last_pps = style_metrics.pps

        # --- 5. ZPD phase transition check ---
        if self.config.enable_learner_model and student_response:
            correctness = self.agent_b.estimate_student_correctness(
                student_query, student_response
            )
            phase_advanced, msg = update_session_state(
                self.state, correctness, student_response
            )
            if msg:
                console.print(f"[dim]{msg}[/dim]")
        else:
            correctness = 0.5  # Default when no student response

        # --- 6. Build TurnLog ---
        turn_log = TurnLog(
            session_id=self.config.session_id,
            turn_number=self.state.turn_count,
            student_query=student_query,
            zdp_phase=self.state.current_phase,
            learner_level=self.state.learner_level,
            agent_a_initial=loop_result.agent_a_initial,
            refinement_iterations=loop_result.iterations,
            verifier_output=loop_result.verifier_output,
            final_response=loop_result.final_response,
            used_fallback=loop_result.used_fallback,
            reward=reward,
            style=style_metrics,
            is_checked=loop_result.is_checked,
            factual_error_detected=(
                not loop_result.verifier_output.is_factually_correct
                and loop_result.is_checked
            ),
        )
        self.state.turn_logs.append(turn_log)

        # --- 7. Update conversation history ---
        self.state.history.append({"role": "user",      "content": student_query})
        self.state.history.append({"role": "assistant", "content": loop_result.final_response})

        # --- 8. Log to file ---
        self.logger.log_turn(turn_log)

        # --- 9. Print telemetry to console ---
        self._print_turn_telemetry(turn_log)

        return loop_result.final_response

    def get_session_summary(self) -> dict:
        """Return final session summary with all aggregate metrics."""
        summary = self.state.summary()
        summary["turn_logs"] = [
            {
                "turn": t.turn_number,
                "phase": t.zdp_phase.value,
                "verdict": t.verifier_output.verdict.value,
                "R_total": round(t.reward.total(), 4),
                "pps": t.style.pps,
                "sdi": t.style.sdi,
                "fallback": t.used_fallback,
                "checked": t.is_checked,
                # DPO training fields (Notebook 7 reads these)
                "student_query": t.student_query,
                "raw_generation": t.agent_a_initial,
                "final_response": t.final_response,
            }
            for t in self.state.turn_logs
        ]
        return summary

    def _print_turn_telemetry(self, log: TurnLog):
        """Print a compact telemetry summary for the current turn."""
        verdict_color = {
            "pass": "green",
            "minor_error": "yellow",
            "major_error": "red",
            "reject": "bold red",
        }.get(log.verifier_output.verdict.value, "white")

        console.print(
            f"[dim]T{log.turn_number}[/dim] | "
            f"Phase: [cyan]{log.zdp_phase.value}[/cyan] | "
            f"Verdict: [{verdict_color}]{log.verifier_output.verdict.value}[/{verdict_color}] | "
            f"Rtotal: [bold]{log.reward.total():.3f}[/bold] | "
            f"PPS: {log.style.pps:.3f} | "
            f"SDI: {log.style.sdi:.3f} | "
            f"Iters: {log.refinement_iterations}"
        )
