"""
spt_system/core/style_metrics.py
Persona Preservation Score (PPS) and Stylistic Drift Index (SDI).

PPS: cosine similarity between linguistic feature vectors of
     original and post-critique explanations (Equation 2).

SDI: relative absolute change in PPS across turns (Equation 3).

Uses sentence-transformers for embedding-based similarity,
plus a hand-crafted feature vector for interpretability.
"""

from __future__ import annotations
import numpy as np
import re
import textstat
from functools import lru_cache
from core.models import StyleMetrics

# ---------------------------------------------------------------------------
# Embedding model (lazy singleton)
# U-09/U-10: Model priority:
#   1. Fine-tuned peer register classifier (NB2 output) — best for PPS
#   2. all-MiniLM-L12-v2 (2023 upgrade) — better than L6 for register detection
#   3. all-MiniLM-L6-v2 (2021 fallback)
# For production, consider: gte-modernbert-base (2025)
# ---------------------------------------------------------------------------

_EMBED_MODEL = None
_MODEL_PRIORITY = [
    "./models/peer_register_classifier",  # NB2 output
    "all-MiniLM-L12-v2",                  # U-09: upgraded from L6
    "all-MiniLM-L6-v2",                   # Fallback
]

def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        import os
        for model_name in _MODEL_PRIORITY:
            try:
                if model_name.startswith("./") and not os.path.exists(model_name):
                    continue
                _EMBED_MODEL = SentenceTransformer(model_name)
                break
            except Exception:
                continue
        if _EMBED_MODEL is None:
            _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


# ---------------------------------------------------------------------------
# Feature vector extraction
# ---------------------------------------------------------------------------

DISCOURSE_MARKERS = [
    "so", "basically", "think of", "imagine", "like a", "kind of",
    "the thing is", "what this means", "here's the key", "roughly",
]

HEDGING_PHRASES = [
    "i think", "sort of", "kind of", "roughly speaking",
    "approximately", "it's a bit like",
]

INFORMAL_MARKERS = [
    "okay", "alright", "actually", "honestly", "right?",
    "you know", "hmm", "wait", "cool",
]

FORMAL_MARKERS = [
    "furthermore", "moreover", "consequently", "therefore",
    "in conclusion", "it is worth noting", "it should be noted",
]


def _count_occurrences(text: str, patterns: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for p in patterns if p in text_lower)


def extract_style_feature_vector(text: str) -> np.ndarray:
    """
    Extract a 10-dimensional interpretable style feature vector.
    Used for both PPS computation and reward signal components.

    Features:
      0: Flesch-Kincaid grade (normalised, lower = more accessible)
      1: Average sentence length (normalised)
      2: Discourse marker density
      3: Hedging phrase density
      4: Informal marker density
      5: Formal marker density (inverse peer register)
      6: Question density (Socratic engagement)
      7: Exclamation density (enthusiasm signal)
      8: Average word length
      9: Lexical diversity (type-token ratio)
    """
    if not text.strip():
        return np.zeros(10)

    words = text.lower().split()
    n_words = max(1, len(words))
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]
    n_sentences = max(1, len(sentences))

    fk = textstat.flesch_kincaid_grade(text)
    avg_sent_len = n_words / n_sentences
    avg_word_len = np.mean([len(w) for w in words]) if words else 0

    # Lexical diversity (type-token ratio, clipped at 1)
    ttr = min(1.0, len(set(words)) / n_words)

    features = np.array([
        np.clip(fk / 16.0, 0, 1),                                  # 0
        np.clip(avg_sent_len / 30.0, 0, 1),                        # 1
        min(1.0, _count_occurrences(text, DISCOURSE_MARKERS) / 3), # 2
        min(1.0, _count_occurrences(text, HEDGING_PHRASES) / 3),   # 3
        min(1.0, _count_occurrences(text, INFORMAL_MARKERS) / 3),  # 4
        min(1.0, _count_occurrences(text, FORMAL_MARKERS) / 2),    # 5
        min(1.0, text.count("?") / 3),                             # 6
        min(1.0, text.count("!") / 3),                             # 7
        np.clip(avg_word_len / 8.0, 0, 1),                         # 8
        ttr,                                                        # 9
    ], dtype=np.float32)

    return features


# ---------------------------------------------------------------------------
# PPS: cosine similarity on sentence embeddings
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, clamped to [0, 1]."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-10:
        return 1.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def compute_pps(text_before: str, text_after: str, use_embeddings: bool = False) -> float:
    """
    Persona Preservation Score (Equation 2):
        PPS = cos(s_before, s_after) ∈ [0, 1]

    AUDIT-02: Defaults to feature-vector method (use_embeddings=False).
    Sentence-transformer embeddings encode semantic meaning, not stylistic
    register. Since pre- and post-critique texts always discuss the same topic,
    embedding cosine similarity is artificially inflated (~0.99) regardless of
    actual stylistic drift. The 10-dim feature vector captures FK grade,
    hedging, informality, discourse markers, etc. — the true operands of
    persona preservation.

    Set use_embeddings=True for a secondary semantic-PPS metric if needed.
    """
    if not text_before.strip() or not text_after.strip():
        return 1.0

    if use_embeddings:
        try:
            model = _get_embed_model()
            embeddings = model.encode([text_before, text_after])
            return cosine_similarity(embeddings[0], embeddings[1])
        except Exception:
            pass  # Fall through to feature vector fallback

    # Feature vector method (interpretable, always available)
    v_before = extract_style_feature_vector(text_before)
    v_after  = extract_style_feature_vector(text_after)
    return cosine_similarity(v_before, v_after)


def compute_sdi(pps_prev: float, pps_curr: float) -> float:
    """
    Stylistic Drift Index (Equation 3):
        SDI = |PPS_{i-1} - PPS_i| / PPS_{i-1}
    """
    if pps_prev < 1e-10:
        return 0.0
    return abs(pps_prev - pps_curr) / pps_prev


# ---------------------------------------------------------------------------
# Full StyleMetrics computation
# ---------------------------------------------------------------------------

def compute_style_metrics(
    original_explanation: str,
    final_explanation: str,
    previous_pps: float = 1.0,
) -> StyleMetrics:
    """
    Compute full StyleMetrics for a turn.

    Args:
        original_explanation: Agent A's initial output (pre-critique)
        final_explanation:    Accepted response (post-critique/refinement)
        previous_pps:         PPS from the previous turn (for SDI computation)
    """
    pps = compute_pps(original_explanation, final_explanation)
    sdi = compute_sdi(previous_pps, pps)

    # Extract feature metadata for reporting
    feats = extract_style_feature_vector(final_explanation)
    words = final_explanation.split()
    sentences = re.split(r'[.!?]+', final_explanation)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]
    avg_sent_len = len(words) / max(1, len(sentences))

    import textstat as _ts
    from core.mops import ANALOGY_TRIGGERS, HEDGING_PHRASES as _HEDGE, DISCOURSE_MARKERS as _DM, count_pattern_matches

    return StyleMetrics(
        pps=round(pps, 4),
        sdi=round(sdi, 4),
        fk_grade=round(_ts.flesch_kincaid_grade(final_explanation), 2),
        avg_sentence_len=round(avg_sent_len, 2),
        analogy_count=count_pattern_matches(final_explanation, ANALOGY_TRIGGERS),
        hedging_count=count_pattern_matches(final_explanation, _HEDGE),
        discourse_markers=count_pattern_matches(final_explanation, _DM),
    )
