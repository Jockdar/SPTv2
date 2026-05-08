"""
spt_system/agents/agent_b.py
Agent B: Expert Critic / Verifier (gemini-3.1-flash-lite via Groq)

Responsibilities:
- Independently verify factual correctness of Agent A's explanations
- Return structured verdict: pass / minor_error / major_error / reject
- Provide specific corrections for Agent A to act on
- Estimate student correctness probability for ZPD phase transitions
- Has NO access to Agent A's stylistic constraints

Uses Groq API for gemini-3.1-flash-lite (fast, low-latency inference).
"""

from __future__ import annotations
import os
import json
import re
from agents.llm_router import LLMRouter
from core.models import VerifierVerdict, VerifierOutput

# ---------------------------------------------------------------------------
# Agent B System Prompt
# ---------------------------------------------------------------------------

AGENT_B_SYSTEM = """You are an expert academic verifier for STEM tutoring.

Your ONLY job is factual accuracy. You do not care about tone, style, or pedagogy.
You care about one thing: is the explanation mathematically and scientifically correct?

You will receive:
1. A student query
2. A peer tutor's explanation
3. (Optional) A reference answer

You must output a JSON object with EXACTLY this structure:
{
  "verdict": "pass" | "minor_error" | "major_error" | "reject",
  "is_factually_correct": true | false,
  "errors_found": ["list of specific errors, empty if none"],
  "corrections": ["list of specific corrections to apply, empty if none"],
  "corrected_explanation": "Only if verdict is reject — provide the correct explanation directly. Null otherwise.",
  "confidence": 0.0 to 1.0,
  "reasoning": "Brief explanation of your verdict"
}

VERDICT CRITERIA:
- pass: No factual errors. Minor imprecisions acceptable if they don't mislead.
- minor_error: Small inaccuracy (wrong coefficient, imprecise definition) that doesn't break the core concept.
- major_error: Fundamental mistake that would cause the student to learn something wrong.
- reject: Multiple major errors OR the core claim is backwards/wrong. Provide corrected_explanation.

IMPORTANT: Output ONLY the JSON object. No preamble, no markdown, no explanation outside the JSON."""


class AgentB:
    """
    Expert Critic / Verifier.
    Uses gemini-3.1-flash-lite via Groq API for fast structured output.
    """

    def __init__(self, model: str = "gemini-2.5-pro", seed: int | None = None):
        self.model = model
        self.seed = seed  # AUDIT-07: reproducible verification
        self.router = LLMRouter()  # U-08: provider-agnostic routing

    def _parse_verdict_response(self, raw: str) -> VerifierOutput:
        """Parse Agent B's JSON response into a VerifierOutput. Robust to malformed output."""
        # Strip markdown code fences if present
        clean = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError:
            # Fallback: extract verdict string if JSON is broken
            if "reject" in raw.lower():
                verdict = VerifierVerdict.REJECT
            elif "major_error" in raw.lower() or "major error" in raw.lower():
                verdict = VerifierVerdict.MAJOR_ERROR
            elif "minor_error" in raw.lower() or "minor error" in raw.lower():
                verdict = VerifierVerdict.MINOR_ERROR
            else:
                verdict = VerifierVerdict.PASS

            return VerifierOutput(
                verdict=verdict,
                is_factually_correct=(verdict == VerifierVerdict.PASS),
                errors_found=["Could not parse structured output"],
                corrections=[],
                confidence=0.5,
                reasoning="JSON parse error — fallback verdict applied.",
            )

        # Normalise verdict string
        raw_verdict = data.get("verdict", "pass").lower().replace(" ", "_")
        try:
            verdict = VerifierVerdict(raw_verdict)
        except ValueError:
            verdict = VerifierVerdict.MINOR_ERROR

        return VerifierOutput(
            verdict=verdict,
            is_factually_correct=data.get("is_factually_correct", verdict == VerifierVerdict.PASS),
            errors_found=data.get("errors_found", []),
            corrections=data.get("corrections", []),
            corrected_explanation=data.get("corrected_explanation"),
            confidence=float(data.get("confidence", 0.8)),
            reasoning=data.get("reasoning", ""),
        )

    def critique(
        self,
        query: str,
        explanation: str,
        reference_answer: str = "",
    ) -> VerifierOutput:
        """
        Expert critique of Agent A's explanation.

        Args:
            query: Original student question
            explanation: Agent A's explanation to verify
            reference_answer: Optional expert/textbook reference answer

        Returns:
            Structured VerifierOutput with verdict and corrections
        """
        user_content = f"""STUDENT QUERY:
{query}

PEER TUTOR'S EXPLANATION TO VERIFY:
{explanation}"""

        if reference_answer:
            user_content += f"""

REFERENCE ANSWER (from expert source):
{reference_answer}

Use the reference answer to anchor your factual assessment."""

        response = self.router.chat_complete(
            model=self.model,
            messages=[
                {"role": "system", "content": AGENT_B_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            max_tokens=600,
            temperature=0.1,   # Near-deterministic for factual verification
            seed=self.seed,    # AUDIT-07
        )

        return self._parse_verdict_response(response.content)

    def estimate_student_correctness(
        self,
        query: str,
        student_response: str,
    ) -> float:
        """
        Estimate probability that the student's response reflects correct understanding.
        Used for ZPD phase transition gating (p̂ ≥ τ_phase).

        Returns:
            float in [0, 1] — estimated correctness probability
        """
        prompt = f"""Assess this student's understanding.

QUESTION: {query}

STUDENT RESPONSE: {student_response}

Output a single JSON object:
{{"correctness_probability": 0.0 to 1.0, "reasoning": "brief explanation"}}

0.0 = completely wrong, 0.5 = partially correct, 1.0 = fully correct.
Output ONLY the JSON."""

        try:
            response = self.router.chat_complete(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert STEM educator assessing student understanding. Output only JSON."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=100,
                temperature=0.1,
                seed=self.seed,    # AUDIT-07
            )
            raw = response.content
            clean = re.sub(r"```(?:json)?", "", raw).strip()
            data = json.loads(clean)
            return float(data.get("correctness_probability", 0.5))
        except Exception:
            return 0.5  # Default to neutral if parsing fails
