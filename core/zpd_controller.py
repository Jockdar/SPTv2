"""
spt_system/core/zpd_controller.py
ZPD Phase Transition Controller.

Implements the dynamic phase gating from Figure 1 of the paper.
Phase transitions trigger when:
  p̂ ≥ τ_phase  (Agent B's estimated student correctness)
  AND
  ρ ≥ τ_ρ       (semantic density / response depth)

This prevents premature scaffolding withdrawal.
"""

from __future__ import annotations
import re
import math
from core.models import ZPDPhase, ZPD_PHASE_ORDER, LearnerLevel, SessionState

# ---------------------------------------------------------------------------
# Thresholds (from paper)
# ---------------------------------------------------------------------------

TAU_PHASE = 0.7   # Minimum correctness probability for phase advance
TAU_RHO   = 0.5   # Minimum semantic density for phase advance


# ---------------------------------------------------------------------------
# Semantic density proxy
# ---------------------------------------------------------------------------

TECHNICAL_TERMS = {
    # Calculus
    "derivative", "integral", "limit", "continuity", "differential",
    "chain rule", "product rule", "quotient rule", "fundamental theorem",
    "convergent", "divergent", "series", "sequence",
    # Linear algebra
    "matrix", "vector", "eigenvalue", "eigenvector", "determinant",
    "linear", "span", "basis", "orthogonal", "transpose",
    # General STEM
    "function", "equation", "variable", "coefficient", "theorem",
    "proof", "hypothesis", "formula", "probability", "distribution",
}


def compute_semantic_density(student_response: str, topic: str = "") -> float:
    """
    Proxy for semantic density ρ: measures how much domain-relevant
    content is in the student's response.

    Returns float in [0, 1].
    """
    if not student_response.strip():
        return 0.0

    response_lower = student_response.lower()
    words = response_lower.split()
    n_words = max(1, len(words))

    # AUDIT-06: Separate multi-word terms from single-word terms.
    # Multi-word terms (e.g. "chain rule") must be matched against the full
    # string, not individual tokens.
    multi_word_terms = [t for t in TECHNICAL_TERMS if " " in t]
    single_word_terms = {t for t in TECHNICAL_TERMS if " " not in t}

    tech_hits = sum(1 for w in words if w in single_word_terms)
    tech_hits += sum(1 for t in multi_word_terms if t in response_lower)
    tech_density = min(1.0, tech_hits / max(1, n_words / 5))

    # Response length (longer = more engagement, up to 80 words)
    length_score = min(1.0, n_words / 80.0)

    # Question presence (shows engagement, curiosity)
    question_score = min(1.0, student_response.count("?") * 0.3)

    rho = 0.5 * tech_density + 0.3 * length_score + 0.2 * question_score
    return round(min(1.0, rho), 4)


# ---------------------------------------------------------------------------
# Learner level estimation
# ---------------------------------------------------------------------------

def estimate_learner_level(
    correctness_history: list[float],
    window: int = 3,
) -> LearnerLevel:
    """
    Estimate learner level from recent correctness history.
    Uses sliding window average of the last `window` estimates.
    """
    if not correctness_history:
        return LearnerLevel.EMERGING

    recent = correctness_history[-window:]
    avg = sum(recent) / len(recent)

    if avg >= 0.75:
        return LearnerLevel.PROFICIENT
    elif avg >= 0.45:
        return LearnerLevel.DEVELOPING
    else:
        return LearnerLevel.EMERGING


# ---------------------------------------------------------------------------
# Phase transition gate
# ---------------------------------------------------------------------------

def should_advance_phase(
    state: SessionState,
    correctness_estimate: float,
    student_response: str = "",
) -> bool:
    """
    Check if the ZPD phase should advance.

    Conditions (from Figure 1):
      p̂ ≥ τ_phase AND ρ ≥ τ_ρ

    Also requires we're not already at the final phase.
    """
    # Already at final phase
    if state.current_phase == ZPDPhase.CONSOLIDATE:
        return False

    # Must have at least 2 turns in current phase before advancing
    if state.turn_count < 2:
        return False

    rho = compute_semantic_density(student_response)
    return (correctness_estimate >= TAU_PHASE) and (rho >= TAU_RHO)


def update_session_state(
    state: SessionState,
    correctness_estimate: float,
    student_response: str = "",
) -> tuple[bool, str]:
    """
    Update learner level and potentially advance ZPD phase.

    Returns:
        (phase_advanced, message) — message is empty if no transition
    """
    state.correctness_estimates.append(correctness_estimate)
    state.learner_level = estimate_learner_level(state.correctness_estimates)

    if should_advance_phase(state, correctness_estimate, student_response):
        old_phase = state.current_phase
        advanced = state.advance_phase()
        if advanced:
            msg = (
                f"[ZPD] Phase transition: {old_phase.value} → {state.current_phase.value} "
                f"(p̂={correctness_estimate:.2f}, level={state.learner_level.value})"
            )
            return True, msg

    return False, ""
