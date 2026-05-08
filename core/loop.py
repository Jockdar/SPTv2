"""
spt_system/core/loop.py
The Generate-Critique-Refine Loop (Algorithm 1 from the paper).

This is the heart of the SPT system. Implements:
- Max K=3 refinement iterations
- Deterministic loop termination
- Expert fallback on final-iteration reject
- Full telemetry at every step
"""

from __future__ import annotations
from dataclasses import dataclass, field
from core.models import VerifierVerdict, VerifierOutput, SessionState
from agents.agent_a import AgentA
from agents.agent_b import AgentB


@dataclass
class LoopResult:
    """Result of one complete generate-critique-refine cycle."""
    final_response: str
    agent_a_initial: str
    verifier_output: VerifierOutput       # Final verdict
    iterations: int                        # How many refinement cycles ran
    used_fallback: bool = False            # True if expert correction was used
    is_checked: bool = True                # False only if critic disabled

    # Iteration-by-iteration trace for logging
    iteration_trace: list[dict] = field(default_factory=list)


def generate_critique_refine(
    query: str,
    state: SessionState,
    agent_a: AgentA,
    agent_b: AgentB,
    reference_answer: str = "",
    K: int = 3,
) -> LoopResult:
    """
    Implements Algorithm 1: SPT Generate-Critique-Refine Loop.

    Args:
        query:            Student's question
        state:            Current session state (ZPD phase, history, etc.)
        agent_a:          Peer tutor generator
        agent_b:          Expert critic
        reference_answer: Optional expert reference for BERTScore / grounding
        K:                Maximum refinement iterations (default 3)

    Returns:
        LoopResult with final accepted explanation and full telemetry
    """

    # --- If critic is disabled (ablation), bypass entirely ---
    if not state.config.enable_critic:
        initial = agent_a.generate(query, state)
        # Create a dummy "unchecked" verifier output
        dummy_verdict = VerifierOutput(
            verdict=VerifierVerdict.PASS,
            is_factually_correct=True,   # Unverified — flagged in log
            confidence=0.0,
            reasoning="Critic disabled — response is UNCHECKED.",
        )
        return LoopResult(
            final_response=initial,
            agent_a_initial=initial,
            verifier_output=dummy_verdict,
            iterations=0,
            is_checked=False,
        )

    # --- Step 1: Agent A generates initial explanation ---
    e_original = agent_a.generate(query, state)
    e_current  = e_original
    trace      = []

    final_verifier_output = None

    for k in range(K):
        # --- Step 2: Agent B critiques current explanation ---
        v_output = agent_b.critique(query, e_current, reference_answer)

        trace.append({
            "iteration": k,
            "explanation_length": len(e_current.split()),
            "verdict": v_output.verdict.value,
            "errors": v_output.errors_found,
            "confidence": v_output.confidence,
        })

        final_verifier_output = v_output

        # --- Step 3: Route on verdict ---

        if v_output.verdict == VerifierVerdict.PASS:
            # Approved — deliver immediately
            return LoopResult(
                final_response=e_current,
                agent_a_initial=e_original,
                verifier_output=v_output,
                iterations=k + 1,
                used_fallback=False,
                iteration_trace=trace,
            )

        elif v_output.verdict == VerifierVerdict.REJECT and k == K - 1:
            # Final iteration reject — use expert fallback (failsafe)
            fallback_text = (
                v_output.corrected_explanation
                or _build_fallback_from_corrections(v_output)
            )
            return LoopResult(
                final_response=fallback_text,
                agent_a_initial=e_original,
                verifier_output=v_output,
                iterations=K,
                used_fallback=True,
                iteration_trace=trace,
            )

        elif v_output.verdict == VerifierVerdict.REJECT:
            # Reject before final iteration — leave unchanged for re-evaluation
            # (do NOT refine, per Algorithm 1: prevents compounding hallucination)
            continue

        else:
            # minor_error or major_error — refine with Agent A
            # AUDIT-01: Sanitise corrections to prevent reference answer leakage.
            # Agent B may quote the reference answer verbatim in its corrections,
            # which would give Agent A access to the grading rubric.
            sanitised_output = _sanitise_corrections(v_output)
            e_current = agent_a.refine(e_current, sanitised_output, state)

    # --- Loop exhausted without pass or reject failsafe ---
    # Return last refined version (it passed minor corrections at least)
    return LoopResult(
        final_response=e_current,
        agent_a_initial=e_original,
        verifier_output=final_verifier_output,
        iterations=K,
        used_fallback=False,
        iteration_trace=trace,
    )


def _build_fallback_from_corrections(v_output: VerifierOutput) -> str:
    """
    Build a minimal expert correction from Agent B's correction list.
    Used when corrected_explanation is not provided.
    """
    if not v_output.corrections:
        return (
            "There were some issues with the previous explanation. "
            "Let me give you the accurate version: "
            + (v_output.reasoning or "Please consult your textbook for this topic.")
        )
    corrections = " ".join(v_output.corrections)
    return (
        f"I need to correct something important. {corrections} "
        "Does that make sense? Ask me if you want me to explain further."
    )


def _sanitise_corrections(v_output: VerifierOutput) -> VerifierOutput:
    """
    AUDIT-01: Prevent reference answer leakage through corrections.

    Agent B's corrections may contain verbatim quotes from the reference
    answer. If passed directly to Agent A, this gives the generator access
    to the grading rubric — a form of data leakage that inflates R_acc.

    Strategy: truncate each correction to a directional hint (max 120 chars)
    and strip the corrected_explanation field entirely (that is Agent B's
    expert fallback, not guidance for Agent A).
    """
    MAX_CORRECTION_LEN = 120

    sanitised_corrections = [
        c[:MAX_CORRECTION_LEN] + ("..." if len(c) > MAX_CORRECTION_LEN else "")
        for c in v_output.corrections
    ]
    sanitised_errors = [
        e[:MAX_CORRECTION_LEN] + ("..." if len(e) > MAX_CORRECTION_LEN else "")
        for e in v_output.errors_found
    ]

    return VerifierOutput(
        verdict=v_output.verdict,
        is_factually_correct=v_output.is_factually_correct,
        errors_found=sanitised_errors,
        corrections=sanitised_corrections,
        corrected_explanation=None,  # Never pass expert text to Agent A
        confidence=v_output.confidence,
        reasoning=v_output.reasoning[:200] if v_output.reasoning else "",
    )
