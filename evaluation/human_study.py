"""
spt_system/evaluation/human_study.py
Human Study Module — Study 2 infrastructure.

This addresses the editor's core objection: "no real learners."
Implements pre/post-test protocol for controlled classroom study.

Protocol per participant:
  1. Pre-test (15 min, 10 items, graded by TA blind to condition)
  2. Tutoring session with assigned condition (20 min, 10 turns)
  3. Post-test (15 min, same 10 items, different order)
  4. Retention test (1 week later, optional)

Results are stored separately from simulation data and analysed
for correlation with MOPS reward components (Phase 3 validation).
"""

from __future__ import annotations
import json
import uuid
import time
from pathlib import Path
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Test Items (10 per topic — to be graded by human TA)
# ---------------------------------------------------------------------------

PRE_POST_TESTS: dict[str, list[dict]] = {
    "derivatives": [
        {"id": "d1", "question": "State the limit definition of the derivative f'(x).", "type": "definition"},
        {"id": "d2", "question": "Compute the derivative of f(x) = 3x² + 2x - 1.", "type": "computation"},
        {"id": "d3", "question": "What does f'(x) = 0 tell you about the graph of f?", "type": "interpretation"},
        {"id": "d4", "question": "Find the slope of the tangent line to y = x³ at x = 2.", "type": "application"},
        {"id": "d5", "question": "Is the derivative of a constant function zero? Why?", "type": "conceptual"},
        {"id": "d6", "question": "Differentiate g(t) = sin(t) + t².", "type": "computation"},
        {"id": "d7", "question": "Give a real-world example where a derivative is useful.", "type": "transfer"},
        {"id": "d8", "question": "What is the relationship between a function being differentiable and continuous?", "type": "conceptual"},
        {"id": "d9", "question": "Find f'(x) if f(x) = e^x · cos(x).", "type": "computation"},
        {"id": "d10", "question": "Sketch the derivative of a function whose graph is a parabola opening upward.", "type": "visualization"},
    ],
    "integration": [
        {"id": "i1", "question": "State the definition of the definite integral using Riemann sums.", "type": "definition"},
        {"id": "i2", "question": "Evaluate ∫₀² (x² + 1) dx.", "type": "computation"},
        {"id": "i3", "question": "What does a negative value of ∫_a^b f(x)dx mean geometrically?", "type": "interpretation"},
        {"id": "i4", "question": "Find an antiderivative of f(x) = 4x³.", "type": "computation"},
        {"id": "i5", "question": "What is the difference between an indefinite and a definite integral?", "type": "conceptual"},
        {"id": "i6", "question": "Use integration to find the area under y = x between x=0 and x=4.", "type": "application"},
        {"id": "i7", "question": "Give a physical interpretation of ∫₀^t v(s)ds where v is velocity.", "type": "transfer"},
        {"id": "i8", "question": "Compute ∫(3x² - 2x + 5) dx.", "type": "computation"},
        {"id": "i9", "question": "Why must we add the constant C when computing indefinite integrals?", "type": "conceptual"},
        {"id": "i10", "question": "Estimate ∫₀¹ x² dx using 4 equal rectangles (left endpoints).", "type": "computation"},
    ],
    # Additional topics — 5 items each (expand to 10 before Study 2 deployment)
    "fundamental theorem of calculus": [
        {"id": "ftc1", "question": "State both parts of the Fundamental Theorem of Calculus.", "type": "definition"},
        {"id": "ftc2", "question": "If F(x) = ∫₀ˣ t² dt, what is F'(x)?", "type": "computation"},
        {"id": "ftc3", "question": "Use FTC Part 2 to evaluate ∫₁³ (2x) dx.", "type": "computation"},
        {"id": "ftc4", "question": "Why does differentiation 'undo' integration?", "type": "conceptual"},
        {"id": "ftc5", "question": "Give a physical interpretation of FTC Part 2 using velocity and displacement.", "type": "transfer"},
    ],
    "systems of linear equations": [
        {"id": "sle1", "question": "Write the augmented matrix for: 2x + y = 5, x - 3y = -1.", "type": "computation"},
        {"id": "sle2", "question": "Solve the system using row reduction: x + 2y = 4, 3x - y = 2.", "type": "computation"},
        {"id": "sle3", "question": "What does it mean geometrically if a 2×2 system has no solution?", "type": "interpretation"},
        {"id": "sle4", "question": "What is the rank of a matrix and how does it relate to solutions?", "type": "conceptual"},
        {"id": "sle5", "question": "Give an example from engineering where solving Ax = b is essential.", "type": "transfer"},
    ],
    "permutations and combinations": [
        {"id": "pc1", "question": "How many ways can 3 people be arranged in a line?", "type": "computation"},
        {"id": "pc2", "question": "How many ways can you choose 2 books from a shelf of 6?", "type": "computation"},
        {"id": "pc3", "question": "What is the difference between P(5,3) and C(5,3)?", "type": "conceptual"},
        {"id": "pc4", "question": "In a lottery with 49 numbers, how many ways can 6 be chosen?", "type": "application"},
        {"id": "pc5", "question": "If order matters in a password, do we use P or C? Why?", "type": "conceptual"},
    ],
    "eigenvalues and eigenvectors": [
        {"id": "ev1", "question": "State the definition of an eigenvalue and eigenvector of matrix A.", "type": "definition"},
        {"id": "ev2", "question": "Find the eigenvalues of A = [[2,1],[1,2]].", "type": "computation"},
        {"id": "ev3", "question": "What does it mean geometrically if a vector is an eigenvector?", "type": "interpretation"},
        {"id": "ev4", "question": "Why are eigenvalues useful in data science (e.g. PCA)?", "type": "transfer"},
        {"id": "ev5", "question": "Can a matrix have no real eigenvalues? Give an example.", "type": "conceptual"},
    ],
    "chain rule": [
        {"id": "cr1", "question": "State the chain rule for differentiating f(g(x)).", "type": "definition"},
        {"id": "cr2", "question": "Differentiate y = (3x² + 1)⁴.", "type": "computation"},
        {"id": "cr3", "question": "Find dy/dx if y = sin(x²).", "type": "computation"},
        {"id": "cr4", "question": "How is the chain rule different from the product rule?", "type": "conceptual"},
        {"id": "cr5", "question": "Apply the chain rule to find the derivative of e^(2x+1).", "type": "computation"},
    ],
    "limits": [
        {"id": "lim1", "question": "State the ε-δ definition of lim_{x→a} f(x) = L.", "type": "definition"},
        {"id": "lim2", "question": "Evaluate lim_{x→2} (x² - 4)/(x - 2).", "type": "computation"},
        {"id": "lim3", "question": "What is the difference between a limit and the function value at a point?", "type": "conceptual"},
        {"id": "lim4", "question": "Give an example of a function where the limit exists but f(a) does not.", "type": "application"},
        {"id": "lim5", "question": "What does lim_{x→∞} (1/x) equal, and why?", "type": "computation"},
    ],
    "convergent and divergent series": [
        {"id": "ser1", "question": "Define what it means for an infinite series to converge.", "type": "definition"},
        {"id": "ser2", "question": "Does Σ(1/2)ⁿ converge? Find its sum if so.", "type": "computation"},
        {"id": "ser3", "question": "Why does the harmonic series Σ(1/n) diverge despite terms → 0?", "type": "conceptual"},
        {"id": "ser4", "question": "State the ratio test and apply it to Σ(n!/2ⁿ).", "type": "application"},
        {"id": "ser5", "question": "Give a real-world context where series convergence matters.", "type": "transfer"},
    ],
    "quadratic formula": [
        {"id": "qf1", "question": "State the quadratic formula for solving ax² + bx + c = 0.", "type": "definition"},
        {"id": "qf2", "question": "Solve 2x² - 4x - 6 = 0 using the quadratic formula.", "type": "computation"},
        {"id": "qf3", "question": "What does the discriminant tell you about the roots?", "type": "interpretation"},
        {"id": "qf4", "question": "Derive the quadratic formula by completing the square.", "type": "conceptual"},
        {"id": "qf5", "question": "For what values of k does x² + kx + 9 = 0 have exactly one solution?", "type": "application"},
    ],
}


class ParticipantRecord(BaseModel):
    """Record for one study participant."""
    participant_id: str
    condition: str            # "spt_full", "control", "no_ai"
    topic: str
    pre_test_score: float = 0.0    # 0–10
    post_test_score: float = 0.0
    retention_score: float = -1.0  # -1 = not yet collected
    session_id: str = ""
    graded_by: str = ""
    notes: str = ""
    timestamp: float = 0.0


class HumanStudyManager:
    """
    Manages the human study protocol.
    Outputs data in a format ready for statistical analysis.
    """

    def __init__(self, data_path: str = "./logs/human_study.jsonl"):
        self.data_path = Path(data_path)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)

    def create_participant(
        self,
        condition: str,
        topic: str,
        graded_by: str = "TA",
    ) -> ParticipantRecord:
        """Create a new participant record and return it."""
        record = ParticipantRecord(
            participant_id=f"P{uuid.uuid4().hex[:6].upper()}",
            condition=condition,
            topic=topic,
            graded_by=graded_by,
            timestamp=time.time(),
        )
        return record

    def get_test_items(self, topic: str, shuffle: bool = False) -> list[dict]:
        """Get test items for a topic. shuffle=True for post-test ordering."""
        import random
        items = list(PRE_POST_TESTS.get(topic, []))
        if shuffle:
            rng = random.Random(99)  # Local instance — deterministic, no global state mutation
            rng.shuffle(items)
        return items

    def record_scores(
        self,
        participant: ParticipantRecord,
        pre_score: float,
        post_score: float,
        retention_score: float = -1.0,
    ):
        """Record test scores for a participant."""
        participant.pre_test_score = pre_score
        participant.post_test_score = post_score
        participant.retention_score = retention_score
        self._save(participant)

    def _save(self, participant: ParticipantRecord):
        with open(self.data_path, "a") as f:
            f.write(participant.model_dump_json() + "\n")

    def load_all(self) -> list[ParticipantRecord]:
        if not self.data_path.exists():
            return []
        records = []
        with open(self.data_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(ParticipantRecord(**json.loads(line)))
                    except Exception:
                        pass
        return records

    def compute_learning_gains(self) -> dict:
        """
        Compute learning gains (post - pre) by condition.
        Used for correlation with MOPS components (Phase 3 validation).
        """
        records = self.load_all()
        by_condition: dict[str, list[float]] = {}
        for r in records:
            gain = r.post_test_score - r.pre_test_score
            by_condition.setdefault(r.condition, []).append(gain)

        summary = {}
        for condition, gains in by_condition.items():
            import numpy as np
            summary[condition] = {
                "n": len(gains),
                "mean_gain": round(float(np.mean(gains)), 3),
                "std_gain":  round(float(np.std(gains)), 3),
                "gains":     gains,
            }
        return summary

    def print_protocol(self, topic: str):
        """Print the full session protocol for a TA or researcher."""
        print(f"\n{'='*60}")
        print(f"SPT HUMAN STUDY PROTOCOL — Topic: {topic.upper()}")
        print(f"{'='*60}")
        print("\nPRE-TEST (15 min, graded by TA — blinded to condition):")
        for item in self.get_test_items(topic, shuffle=False):
            print(f"  {item['id']}. [{item['type']}] {item['question']}")
        print("\nTUTORING SESSION (20 min, 10 turns)")
        print("  → Participant interacts with assigned system")
        print("  → TA monitors but does NOT intervene")
        print("\nPOST-TEST (15 min, same items, shuffled order):")
        for item in self.get_test_items(topic, shuffle=True):
            print(f"  {item['id']}. [{item['type']}] {item['question']}")
        print("\nRETENTION TEST (1 week later, unannounced)")
        print("  → Same items, new shuffle")
        print(f"{'='*60}\n")
