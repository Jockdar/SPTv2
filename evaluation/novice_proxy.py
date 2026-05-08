"""
spt_system/evaluation/novice_proxy.py
Novice Proxy — simulated student for automated evaluation.

Implements deterministic, sandboxed novice behaviour:
- Introduces common domain misconceptions
- Flags when explanations are too dense
- Rates tutor clarity on 1-5 scale
- Generates targeted follow-up questions

This is Study 1 (simulation) infrastructure.
Study 2 replaces this with real human participants.
"""

from __future__ import annotations
import re
import random
import os

# ---------------------------------------------------------------------------
# Misconception database (domain-specific)
# ---------------------------------------------------------------------------

MISCONCEPTIONS: dict[str, list[str]] = {
    "derivatives": [
        "So the derivative is just the slope of the line connecting two points?",
        "Wait, doesn't the derivative just tell you how steep the graph looks overall?",
        "I thought derivatives and tangent lines were different things?",
    ],
    "integration": [
        "Is integration just the reverse of finding area?",
        "But can the integral ever be negative if area is always positive?",
        "I thought integration just means adding up infinitely many rectangles?",
    ],
    "limits": [
        "So the limit is just what happens when x actually equals a?",
        "If f(a) doesn't exist, does that mean the limit doesn't exist either?",
        "I'm confused about why we can't just plug in the value directly?",
    ],
    "chain rule": [
        "Is the chain rule just multiplying two derivatives together always?",
        "What's the difference between chain rule and product rule?",
        "Can I just differentiate each part separately without multiplying?",
    ],
    "eigenvalues and eigenvectors": [
        "So eigenvalues are just the diagonal of the matrix?",
        "Does every matrix have eigenvalues?",
        "I don't understand why Av = λv — isn't that just scaling?",
    ],
    "default": [
        "I'm not sure I follow — can you give a simpler example?",
        "Wait, can you slow down? I lost you after the first part.",
        "So this is similar to what we did before, right? Or is it completely different?",
    ],
}

CONFUSION_PATTERNS = [
    "I don't fully understand {}. Can you explain it differently?",
    "That's interesting, but what does {} actually mean in practice?",
    "Okay but I'm still confused about the part where {}.",
    "Wait — so if {}, then what happens when we have a different case?",
]


class NoviceProxy:
    """
    Simulated novice student for automated multi-turn evaluation.

    Design goals:
    - Sandboxed: no access to system internals (reward weights, phase, verifier)
    - Consistent: same decoding parameters across conditions
    - Realistic: introduces misconceptions, requests clarification
    """

    def __init__(
        self,
        topic: str,
        seed: int | None = None,
        use_llm: bool = False,
        llm_model: str = "mistral-small-latest",
    ):
        self.topic = topic.lower()
        self.turn = 0
        self.use_llm = use_llm
        self.llm_model = llm_model
        self._rng = random.Random(seed if seed is not None else 42)
        self.system_prompt = ""  # Extended by DatasetNoviceProxy

        if use_llm:
            from agents.llm_router import LLMRouter
            self._router = LLMRouter()

    def _get_misconception(self) -> str:
        key = self.topic if self.topic in MISCONCEPTIONS else "default"
        options = MISCONCEPTIONS[key]
        return self._rng.choice(options)

    def rate_clarity(self, tutor_response: str) -> float:
        """
        Rate clarity on 1-5 scale based on heuristics.
        Penalises: long sentences, high FK grade, jargon without explanation.
        """
        if not tutor_response:
            return 3.0

        import textstat
        fk = textstat.flesch_kincaid_grade(tutor_response)
        words = tutor_response.split()
        n_words = len(words)

        # Base rating: inversely proportional to reading difficulty
        base = max(1.0, min(5.0, 5.0 - (fk - 8) * 0.4))

        # Bonus for analogies and questions
        analogy_bonus = 0.3 if any(t in tutor_response.lower() for t in ["like a", "imagine", "think of"]) else 0
        question_bonus = 0.2 if "?" in tutor_response else 0

        # Length penalty (too long = harder to follow)
        length_penalty = max(0, (n_words - 150) * 0.01)

        rating = base + analogy_bonus + question_bonus - length_penalty
        return round(max(1.0, min(5.0, rating)), 1)

    def generate_followup(self, tutor_response: str) -> str:
        """Generate a follow-up question from the simulated novice."""
        if not tutor_response:
            return self._get_misconception()

        # Heuristic-based follow-up (deterministic)
        if "?" in tutor_response:
            # Tutor asked a question — provide a partial answer showing confusion
            return f"Hmm I think I understand part of it but I'm still not sure about the main idea?"

        # Extract a phrase to express confusion about
        words = tutor_response.split()
        mid = len(words) // 2
        snippet = " ".join(words[max(0, mid-3):mid+3])
        return self._rng.choice(CONFUSION_PATTERNS).format(snippet)

    def next_turn(
        self,
        tutor_response: str,
        turn: int,
    ) -> tuple[str, str]:
        """
        Generate (next_query, student_response_to_previous) pair.

        Returns:
            (next_query, student_response)
        """
        self.turn = turn

        if self.use_llm:
            return self._llm_next_turn(tutor_response, turn)
        else:
            return self._heuristic_next_turn(tutor_response, turn)

    def _heuristic_next_turn(
        self,
        tutor_response: str,
        turn: int,
    ) -> tuple[str, str]:
        """Deterministic heuristic novice response (no API call)."""
        # Simulate a brief student response (shows partial understanding)
        if turn % 3 == 0:
            student_response = self._get_misconception()
        elif turn % 3 == 1:
            student_response = "Okay, I think I get it — so it's basically about the rate of change?"
        else:
            student_response = "That makes more sense! Can you show me an example with numbers?"

        # Follow-up query
        followup = self.generate_followup(tutor_response)

        return followup, student_response

    def _llm_next_turn(
        self,
        tutor_response: str,
        turn: int,
    ) -> tuple[str, str]:
        """
        LLM-based novice response using a sandboxed system prompt.
        The proxy has NO access to internal system state.
        """
        system = f"""You are a high-school student who is struggling with {self.topic} for the first time.
You are NOT an AI assistant. You are a struggling, slightly confused student.

Rules:
1. You make common mistakes and have misconceptions. 
2. Be vague and slightly confused. Do NOT give correct answers easily.
3. CRITICAL: You MUST ask a follow-up question in every single turn. Start your question with "But how..." or "Why does..." or "I don't get...".
4. Do NOT act like a perfect student. Be a bit slow to understand.
5. Your responses are 1-2 sentences max.
5. You do NOT have access to any system internals

Output format:
STUDENT_RESPONSE: [Your response to what the tutor just said, 1-2 sentences, showing partial understanding or confusion]
NEXT_QUERY: [Your follow-up question, 1 sentence]"""

        prompt = f"Tutor just said:\n{tutor_response}\n\nRespond as the confused student."

        response = self._router.chat_complete(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=150,
            temperature=0.7,
            seed=42 + turn,  # Reproducible
        )

        raw = response.content.strip()

        # Parse structured output
        sr_match = re.search(r"STUDENT_RESPONSE:\s*(.+?)(?=NEXT_QUERY:|$)", raw, re.DOTALL)
        nq_match = re.search(r"NEXT_QUERY:\s*(.+?)$", raw, re.DOTALL)

        student_response = sr_match.group(1).strip() if sr_match else "I'm not sure I follow."
        next_query       = nq_match.group(1).strip() if nq_match else self.generate_followup(tutor_response)

        return next_query, student_response
