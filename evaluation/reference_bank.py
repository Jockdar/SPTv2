"""
spt_system/evaluation/reference_bank.py
Expert Reference Answer Bank.

This replaces the synthetic BERTScore reference — the paper's biggest
factual weakness flagged by the editor. All answers are manually curated
with textbook citations. New answers can be added via add_entry().

Phase 1 task: populate this with 30+ expert-verified STEM answers.
"""

from __future__ import annotations
import json
from pathlib import Path
from difflib import SequenceMatcher


# ---------------------------------------------------------------------------
# Seed entries — the 10 topics from the paper + extras
# ---------------------------------------------------------------------------

SEED_ENTRIES: list[dict] = [
    {
        "topic": "derivatives",
        "queries": ["what is a derivative", "derivative", "derivative in calculus", "geometric meaning derivative"],
        "reference": (
            "A derivative measures the instantaneous rate of change of a function at a point. "
            "Geometrically, it equals the slope of the tangent line to the curve y=f(x) at that point. "
            "Formally: f'(x) = lim_{h→0} [f(x+h) - f(x)] / h. "
            "If f(x) = x², then f'(x) = 2x, meaning the slope at x=3 is 6."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §2.1",
    },
    {
        "topic": "integration",
        "queries": ["what is integration", "area under curve", "integral", "definite integral"],
        "reference": (
            "Integration computes the signed area between a function and the x-axis over an interval. "
            "The definite integral ∫_a^b f(x)dx is the limit of Riemann sums as partition width → 0. "
            "For f(x) = x², ∫_0^3 x² dx = [x³/3]_0^3 = 9. "
            "Positive area above the x-axis, negative below."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §4.1",
    },
    {
        "topic": "fundamental theorem of calculus",
        "queries": ["fundamental theorem", "ftc", "fundamental theorem of calculus", "antiderivative integral"],
        "reference": (
            "The Fundamental Theorem of Calculus has two parts. "
            "Part 1: if F(x) = ∫_a^x f(t)dt, then F'(x) = f(x) — differentiation undoes integration. "
            "Part 2: ∫_a^b f(x)dx = F(b) - F(a), where F is any antiderivative of f. "
            "This connects the two central operations of calculus."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §5.3",
    },
    {
        "topic": "systems of linear equations",
        "queries": ["linear equations matrices", "matrix system", "solve system of equations", "gaussian elimination"],
        "reference": (
            "A system Ax = b is solved by row-reducing the augmented matrix [A|b] to row echelon form "
            "(Gaussian elimination). For a 2×2 system, this means using elementary row operations: "
            "swap rows, multiply a row by a scalar, add a multiple of one row to another. "
            "If the reduced system has no contradictions, the solution is read back by back-substitution."
        ),
        "source": "Lay, D. (2016). Linear Algebra and Its Applications, 5th ed. §1.2",
    },
    {
        "topic": "permutations and combinations",
        "queries": ["permutations vs combinations", "combinatorics", "nPr nCr", "counting"],
        "reference": (
            "Permutations count ordered arrangements: P(n,r) = n!/(n-r)!. "
            "Combinations count unordered selections: C(n,r) = n!/[r!(n-r)!]. "
            "Key distinction: 'AB' and 'BA' are the same combination but different permutations. "
            "Example: choosing 2 from {A,B,C} — combinations = {AB,AC,BC} = 3; permutations = {AB,BA,AC,CA,BC,CB} = 6."
        ),
        "source": "Rosen, K. (2019). Discrete Mathematics and Its Applications, 8th ed. §6.3",
    },
    {
        "topic": "eigenvalues and eigenvectors",
        "queries": ["eigenvalues", "eigenvectors", "what are eigenvalues", "eigenvalue problem"],
        "reference": (
            "For a square matrix A, a non-zero vector v is an eigenvector with eigenvalue λ if Av = λv. "
            "Geometrically, A only stretches (or flips) v; it does not rotate it. "
            "Eigenvalues are found by solving det(A - λI) = 0 (the characteristic polynomial). "
            "They appear in PCA, differential equations, Google PageRank, and quantum mechanics."
        ),
        "source": "Lay, D. (2016). Linear Algebra and Its Applications, 5th ed. §5.1",
    },
    {
        "topic": "chain rule",
        "queries": ["chain rule", "composite functions derivative", "how does the chain rule work"],
        "reference": (
            "The chain rule: if y = f(g(x)), then dy/dx = f'(g(x)) · g'(x). "
            "Informally: 'derivative of outer times derivative of inner'. "
            "Example: y = (3x+1)⁵. Outer: u⁵, inner: 3x+1. "
            "dy/dx = 5(3x+1)⁴ · 3 = 15(3x+1)⁴."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §3.4",
    },
    {
        "topic": "limits",
        "queries": ["what is a limit", "limit calculus", "epsilon delta", "limit definition"],
        "reference": (
            "The limit lim_{x→a} f(x) = L means f(x) gets arbitrarily close to L as x approaches a "
            "(but x ≠ a). Formal ε-δ definition: for every ε > 0 there exists δ > 0 such that "
            "0 < |x - a| < δ implies |f(x) - L| < ε. "
            "Limits describe behavior near a point, not at the point — f(a) may not equal L or may not exist."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §2.2",
    },
    {
        "topic": "convergent and divergent series",
        "queries": ["convergent series", "divergent series", "series convergence", "infinite series"],
        "reference": (
            "An infinite series Σa_n converges if its partial sums S_n = Σ_{k=1}^n a_k approach a finite limit. "
            "A series diverges if the partial sums grow without bound or oscillate. "
            "The geometric series Σr^n converges to 1/(1-r) iff |r| < 1. "
            "The harmonic series Σ1/n diverges despite individual terms → 0."
        ),
        "source": "Stewart, J. (2015). Calculus: Early Transcendentals, 8th ed. §11.2",
    },
    {
        "topic": "quadratic formula",
        "queries": ["quadratic formula", "completing the square", "ax2 bx c", "quadratic equation"],
        "reference": (
            "The quadratic formula x = [-b ± √(b²-4ac)] / 2a solves ax²+bx+c=0. "
            "It is derived by completing the square: ax²+bx+c=0 → (x+b/2a)² = (b²-4ac)/4a². "
            "The discriminant b²-4ac determines the number of real roots: "
            "> 0: two real roots; = 0: one repeated root; < 0: two complex roots."
        ),
        "source": "Sullivan, M. (2020). Algebra & Trigonometry, 11th ed. §1.3",
    },
]


class ReferenceBank:
    """
    Expert-curated reference answer lookup.

    Fuzzy-matches the query against stored queries using SequenceMatcher.
    Falls back to topic-level lookup if no close match is found.
    """

    def __init__(self, extra_path: str | None = None):
        self._entries: list[dict] = list(SEED_ENTRIES)

        # Load additional entries from a JSON file if provided
        if extra_path:
            p = Path(extra_path)
            if p.exists():
                with open(p) as f:
                    self._entries.extend(json.load(f))

    def add_entry(
        self,
        topic: str,
        queries: list[str],
        reference: str,
        source: str,
    ):
        """Add a new expert-verified answer. Call this to grow the bank."""
        self._entries.append({
            "topic": topic,
            "queries": queries,
            "reference": reference,
            "source": source,
        })

    def lookup(self, topic: str, query: str, threshold: float = 0.4) -> str:
        """
        Find the best matching reference answer.

        First tries exact topic + fuzzy query match.
        Falls back to topic-only match.
        Returns empty string if no match found.
        """
        topic_lower = topic.lower()
        query_lower = query.lower()

        best_score = 0.0
        best_ref   = ""

        for entry in self._entries:
            # Topic match
            if topic_lower not in entry["topic"].lower() and entry["topic"].lower() not in topic_lower:
                continue

            # Fuzzy query match
            for q in entry["queries"]:
                score = SequenceMatcher(None, query_lower, q.lower()).ratio()
                if score > best_score:
                    best_score = score
                    best_ref   = entry["reference"]

        if best_score >= threshold:
            return best_ref

        # Fallback: topic-only match, return first entry for that topic
        for entry in self._entries:
            if topic_lower in entry["topic"].lower() or entry["topic"].lower() in topic_lower:
                return entry["reference"]

        return ""

    def save(self, path: str):
        """Save all entries (including added ones) to JSON for persistence."""
        with open(path, "w") as f:
            json.dump(self._entries, f, indent=2)

    def __len__(self):
        return len(self._entries)
