"""
spt_system/core/mops.py
Multi-Objective Pedagogical Scoring (MOPS) — reward computation.

Computes all 6 reward components per accepted utterance.
This is the renamed RLPF from the paper — same math, honest label
(no gradient updates, not RL, just a multi-dimensional scoring function).

Components:
  R_acc      — Accuracy (from Agent B verdict)
  R_style    — Accessibility / cognitive load proxy
  R_eng      — Engagement (simulated student follow-up quality)
  R_co       — Co-construction (Socratic dialogue, student explanations)
  R_cog      — Cognitive conflict (misconception surfacing, self-correction)
  R_transfer — Transfer (novel context application)
"""

from __future__ import annotations
import re
import math
import numpy as np
import textstat
from core.llm_scorer import MOPSLLMScorer
from core.models import (
    VerifierVerdict,
    VerifierOutput,
    MOPSRewardVector,
    MOPSWeightConfig,
    VERDICT_ACCURACY_REWARD,
)

# ---------------------------------------------------------------------------
# Lexical feature lists
# ---------------------------------------------------------------------------

DISCOURSE_MARKERS = [
    "so", "basically", "the thing is", "here's the key",
    "what this means", "in other words", "think of it like",
    "imagine", "picture this", "it's kind of like", "roughly",
    "essentially", "the idea is", "what happens is",
]

HEDGING_PHRASES = [
    "i think", "roughly speaking", "kind of", "sort of",
    "approximately", "it's a bit like", "not exactly but",
    "in a way", "more or less", "you could say",
]

ANALOGY_TRIGGERS = [
    "like a", "like an", "similar to", "think of", "imagine",
    "just as", "same way", "it's as if", "analogous to",
    "the same as when", "comparable to",
]

SOCRATIC_PATTERNS = [
    r"what do you think",
    r"can you explain",
    r"why do you think",
    r"how would you",
    r"what happens if",
    r"does that make sense",
    r"try to",
    r"can you see why",
    r"what would",
]

CO_CONSTRUCTION_PATTERNS = [
    r"you said",
    r"you mentioned",
    r"building on what you",
    r"your explanation",
    r"you're right that",
    r"good point",
    r"let's work through this together",
    r"what you just said",
]

COGNITIVE_CONFLICT_PATTERNS = [
    r"actually",
    r"surprisingly",
    r"counterintuitively",
    r"what's interesting is",
    r"you might expect .* but",
    r"it seems like .* but",
    r"that's a common misconception",
    r"wait, what",
    r"here's the twist",
]

TRANSFER_PATTERNS = [
    r"now apply this to",
    r"use this idea to",
    r"in a different context",
    r"this also works for",
    r"can you use what we discussed",
    r"same principle applies",
    r"try this new problem",
    r"extend this to",
]

COMPLETE_SOLUTION_PATTERNS = [
    r"the answer is \d",
    r"therefore the solution is",
    r"so the final answer",
    r"the result is \d",
]

# ---------------------------------------------------------------------------
# Style analysis helpers
# ---------------------------------------------------------------------------

def count_pattern_matches(text: str, patterns: list[str]) -> int:
    """Count occurrences of any pattern in text (case-insensitive)."""
    text_lower = text.lower()
    return sum(
        1 for p in patterns
        if re.search(p, text_lower)
    )


def compute_R_style(explanation: str) -> tuple[float, dict]:
    """
    Accessibility / cognitive load proxy.
    Targets FK grade 8-10, sentence length 12-18 tokens,
    analogy density, hedging rate, discourse marker rate.
    """
    if not explanation.strip():
        return 0.0, {}

    # Flesch-Kincaid grade level
    fk_grade = textstat.flesch_kincaid_grade(explanation)

    # Penalise for too-expert (> grade 12) or too-simple (< grade 6)
    if 8 <= fk_grade <= 10:
        fk_score = 1.0
    elif 6 <= fk_grade < 8 or 10 < fk_grade <= 12:
        fk_score = 0.7
    else:
        fk_score = 0.3

    # Mean sentence length (target 12-18 words)
    sentences = re.split(r'[.!?]+', explanation)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
    if sentences:
        avg_len = np.mean([len(s.split()) for s in sentences])
    else:
        avg_len = 0.0

    if 12 <= avg_len <= 18:
        len_score = 1.0
    elif 8 <= avg_len < 12 or 18 < avg_len <= 25:
        len_score = 0.7
    else:
        len_score = 0.3

    # Analogy density
    analogy_count = count_pattern_matches(explanation.lower(), ANALOGY_TRIGGERS)
    analogy_score = min(1.0, analogy_count * 0.5)  # 2+ analogies = full score

    # Hedging rate
    words = explanation.lower().split()
    hedge_count = count_pattern_matches(explanation, HEDGING_PHRASES)
    hedging_score = min(1.0, hedge_count * 0.4)

    # Discourse markers
    marker_count = count_pattern_matches(explanation, DISCOURSE_MARKERS)
    marker_score = min(1.0, marker_count * 0.3)

    # Weighted composite
    R_style = (
        0.30 * fk_score +
        0.25 * len_score +
        0.20 * analogy_score +
        0.15 * hedging_score +
        0.10 * marker_score
    )

    metadata = {
        "fk_grade": round(fk_grade, 2),
        "avg_sentence_len": round(float(avg_len), 2),
        "analogy_count": analogy_count,
        "hedging_count": hedge_count,
        "discourse_markers": marker_count,
    }

    return round(R_style, 4), metadata


def compute_R_acc(verifier_output: VerifierOutput, final_response: str = "") -> tuple[float, float]:
    """
    Accuracy reward from Agent B verdict.
    Returns (R_acc, scaffolding_penalty).
    scaffolding_penalty is applied when Agent A gives a complete solution
    without any scaffolding (Socratic patterns), penalising passive knowledge delivery.
    """
    base = VERDICT_ACCURACY_REWARD[verifier_output.verdict]
    scaffolding_penalty = compute_scaffolding_penalty(final_response) if final_response else 0.0
    return base, scaffolding_penalty


def compute_R_co(explanation: str, student_response: str = "") -> float:
    """
    Co-construction reward.
    Measures Socratic dialogue turns, student-generated explanations,
    knowledge co-building instances.
    """
    score = 0.0
    # Check tutor explanation for Socratic patterns (invites co-construction)
    socratic_hits = count_pattern_matches(explanation, SOCRATIC_PATTERNS)
    score += min(0.5, socratic_hits * 0.2)

    # Check for referencing student's prior response (collaborative building)
    if student_response:
        co_hits = count_pattern_matches(explanation, CO_CONSTRUCTION_PATTERNS)
        score += min(0.5, co_hits * 0.25)

    return round(min(1.0, score), 4)


def compute_R_cog(explanation: str, student_response: str = "") -> float:
    """
    Cognitive conflict reward.
    Measures productive conflict: contradiction surfacing, misconception targeting.
    """
    hits = count_pattern_matches(explanation, COGNITIVE_CONFLICT_PATTERNS)
    return round(min(1.0, hits * 0.35), 4)


def compute_R_eng(
    simulated_student_followup: str = "",
    clarity_rating: float = 3.0,
) -> float:
    """
    Engagement reward.
    Based on simulated student follow-up quality and clarity rating.
    """
    # Clarity rating 1-5 normalised to 0-1
    clarity_score = (clarity_rating - 1) / 4.0

    # Follow-up question depth
    if simulated_student_followup:
        fup_len = len(simulated_student_followup.split())
        depth_score = min(1.0, fup_len / 30.0)   # 30 word follow-up = full score
        question_count = simulated_student_followup.count("?")
        question_score = min(1.0, question_count * 0.3)
        engagement = (0.5 * clarity_score + 0.3 * depth_score + 0.2 * question_score)
    else:
        engagement = clarity_score * 0.7  # Default to clarity only

    return round(min(1.0, engagement), 4)


def compute_R_transfer(explanation: str) -> float:
    """
    Transfer reward.
    Measures application to novel contexts, analogical transfer.
    """
    hits = count_pattern_matches(explanation, TRANSFER_PATTERNS)
    return round(min(1.0, hits * 0.4), 4)


def compute_scaffolding_penalty(final_response: str) -> float:
    """
    Detect if a complete solution was given without scaffolding.
    Returns 0.3 penalty if detected, 0 otherwise.
    """
    has_complete = count_pattern_matches(final_response, COMPLETE_SOLUTION_PATTERNS)
    has_scaffold = count_pattern_matches(final_response, SOCRATIC_PATTERNS)
    if has_complete > 0 and has_scaffold == 0:
        return 0.3
    return 0.0


# ---------------------------------------------------------------------------
# Main MOPS computation
# ---------------------------------------------------------------------------

def compute_mops(
    verifier_output: VerifierOutput,
    explanation: str,
    student_query: str = "",
    student_response: str = "",
    simulated_followup: str = "",
    clarity_rating: float = 3.0,
    weight_config: MOPSWeightConfig = MOPSWeightConfig.DEFAULT_CONSTRUCTIVIST,
) -> tuple[MOPSRewardVector, dict]:
    """
    Compute the full MOPS reward vector for one accepted utterance.

    Returns:
        (MOPSRewardVector, style_metadata dict)
    """
    R_acc, scaffolding_penalty = compute_R_acc(verifier_output, final_response=explanation)
    
    # U-01 & U-05: Use LLM-as-a-Scorer for semantic pedagogical dimensions
    scorer = MOPSLLMScorer()
    llm_scores = scorer.evaluate_turn(explanation, student_response)
    
    R_style = llm_scores["R_style"]
    R_co = llm_scores["R_co"]
    R_cog = llm_scores["R_cog"]
    
    # R_eng combines LLM evaluation of the explanation with the proxy's clarity rating
    R_eng = (llm_scores["R_eng"] * 0.7) + (((clarity_rating - 1) / 4.0) * 0.3)
    
    # R_transfer remains legacy regex for now (can be upgraded later)
    R_transfer = compute_R_transfer(explanation)
    
    style_meta = {"llm_scored": True, "reasoning": "Evaluated via MOPSLLMScorer"}

    reward = MOPSRewardVector(
        R_acc=R_acc,
        R_style=R_style,
        R_eng=R_eng,
        R_co=R_co,
        R_cog=R_cog,
        R_transfer=R_transfer,
        weight_config=weight_config,
        scaffolding_penalty=scaffolding_penalty,
    )

    return reward, style_meta
