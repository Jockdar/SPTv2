"""
spt_system/tests/test_core.py
Unit tests for core modules — runs without API keys.
Tests: models, MOPS, style metrics, ZPD controller, reference bank, stats.
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.models import (
    MOPSRewardVector, MOPSWeightConfig, MOPS_WEIGHT_CONFIGS,
    VerifierVerdict, VerifierOutput, ZPDPhase, SessionConfig, SessionState,
)
from core.mops import compute_mops, compute_R_style, compute_R_co
from core.style_metrics import compute_pps, compute_sdi, extract_style_feature_vector
from core.zpd_controller import should_advance_phase, compute_semantic_density
from evaluation.reference_bank import ReferenceBank
from evaluation.stats_analysis import welchs_t_test, cohens_d, bonferroni_correction, spearman_correlation


# ---------------------------------------------------------------------------
# MOPS tests
# ---------------------------------------------------------------------------

class TestMOPS:

    def test_all_weight_configs_sum_to_one(self):
        """AUDIT-04: Every weight config must sum to 1.0 or R_total is biased."""
        for config_name, w in MOPS_WEIGHT_CONFIGS.items():
            total = sum(w.values())
            assert abs(total - 1.0) < 1e-6, (
                f"{config_name.value} weights sum to {total}, expected 1.0"
            )

    def test_reward_total_range(self):
        reward = MOPSRewardVector(
            R_acc=1.0, R_style=0.8, R_eng=0.7,
            R_co=0.6, R_cog=0.5, R_transfer=0.4,
        )
        t = reward.total()
        assert -1.0 <= t <= 1.0

    def test_reject_verdict_negative_acc(self):
        reward = MOPSRewardVector(R_acc=-1.0)
        assert reward.R_acc == -1.0

    def test_accuracy_heavy_zeroes_constructivist(self):
        w = MOPS_WEIGHT_CONFIGS[MOPSWeightConfig.ACCURACY_HEAVY]
        assert w["delta"] == 0.0
        assert w["epsilon"] == 0.0
        assert w["zeta"] == 0.0

    def test_R_style_range(self):
        text = "So basically, think of a derivative like the slope of a hill at a single point. It tells you how steep it is right there!"
        score, _ = compute_R_style(text)
        assert 0.0 <= score <= 1.0

    def test_R_style_formal_text_lower(self):
        formal = "Furthermore, it is worth noting that the derivative constitutes the instantaneous rate of change of the function with respect to the independent variable."
        informal = "So basically think of it like the speed of a car at one exact moment — that's basically what a derivative is!"
        f_score, _ = compute_R_style(formal)
        i_score, _ = compute_R_style(informal)
        assert i_score >= f_score, "Informal text should score higher on accessibility"

    def test_R_co_increases_with_socratic(self):
        plain = "The derivative is the slope of the tangent line."
        socratic = "What do you think happens to the slope when we zoom in more and more? Can you see why that might be the derivative?"
        r_plain = compute_R_co(plain)
        r_socratic = compute_R_co(socratic)
        assert r_socratic > r_plain


# ---------------------------------------------------------------------------
# Style metrics tests
# ---------------------------------------------------------------------------

class TestStyleMetrics:

    def test_pps_same_text(self):
        text = "So basically, think of a derivative as the slope at a single point on a curve."
        pps = compute_pps(text, text, use_embeddings=False)
        assert abs(pps - 1.0) < 0.01

    def test_pps_different_texts_lower(self):
        informal = "Imagine you're driving and you look at your speedometer — that's a derivative!"
        formal = "The derivative is formally defined as the limit of the difference quotient as h approaches zero."
        pps = compute_pps(informal, formal, use_embeddings=False)
        assert pps < 1.0

    def test_sdi_zero_when_stable(self):
        sdi = compute_sdi(0.98, 0.98)
        assert sdi == 0.0

    def test_sdi_positive_when_drift(self):
        sdi = compute_sdi(0.98, 0.75)
        assert sdi > 0.0

    def test_feature_vector_length(self):
        v = extract_style_feature_vector("Hello world. This is a test sentence.")
        assert len(v) == 10

    def test_feature_vector_range(self):
        v = extract_style_feature_vector("So basically, think of limits like getting infinitely close without touching.")
        assert all(0.0 <= x <= 1.0 for x in v)


# ---------------------------------------------------------------------------
# ZPD controller tests
# ---------------------------------------------------------------------------

class TestZPDController:

    def _make_state(self, phase: ZPDPhase = ZPDPhase.ELICIT) -> SessionState:
        config = SessionConfig(session_id="test", topic="derivatives")
        state = SessionState(config=config)
        state.current_phase = phase
        state.turn_count = 3  # Ensure minimum turns met
        return state

    def test_no_advance_at_consolidate(self):
        state = self._make_state(ZPDPhase.CONSOLIDATE)
        result = should_advance_phase(state, 0.95, "I understand eigenvalues well now.")
        assert result is False

    def test_advance_when_above_threshold(self):
        state = self._make_state(ZPDPhase.ELICIT)
        # AUDIT-06: After multi-word term matching fix, the response must be
        # rich enough to cross ρ ≥ 0.5 (semantic density threshold).
        result = should_advance_phase(
            state, 0.85,
            "The derivative function measures the instantaneous rate of change using the limit "
            "definition. The chain rule extends this to composite functions. The fundamental theorem "
            "connects derivatives and integrals through a proof involving continuity."
        )
        assert result is True

    def test_no_advance_when_below_threshold(self):
        state = self._make_state(ZPDPhase.ELICIT)
        result = should_advance_phase(state, 0.3, "I have no idea what this means.")
        assert result is False

    def test_semantic_density_zero_empty(self):
        assert compute_semantic_density("") == 0.0

    def test_semantic_density_technical_response(self):
        rich = "The derivative function represents the instantaneous rate of change using the limit definition."
        poor = "umm I'm not sure maybe it's something about graphs?"
        assert compute_semantic_density(rich) > compute_semantic_density(poor)


# ---------------------------------------------------------------------------
# Reference bank tests
# ---------------------------------------------------------------------------

class TestReferenceBank:

    def test_lookup_exact_topic(self):
        bank = ReferenceBank()
        ref = bank.lookup("derivatives", "what is a derivative")
        assert len(ref) > 0

    def test_lookup_fuzzy_query(self):
        bank = ReferenceBank()
        ref = bank.lookup("limits", "formal definition of limit epsilon delta")
        assert len(ref) > 0

    def test_lookup_unknown_returns_empty(self):
        bank = ReferenceBank()
        ref = bank.lookup("quantum_field_theory_exotic", "what is the higgs mechanism")
        assert ref == ""

    def test_add_entry(self):
        bank = ReferenceBank()
        initial_len = len(bank)
        bank.add_entry(
            topic="test topic",
            queries=["test query"],
            reference="Test reference answer.",
            source="Test source",
        )
        assert len(bank) == initial_len + 1
        assert bank.lookup("test topic", "test query") == "Test reference answer."


# ---------------------------------------------------------------------------
# Statistical analysis tests
# ---------------------------------------------------------------------------

class TestStatsAnalysis:

    def test_welchs_significant_difference(self):
        a = [0.7, 0.8, 0.75, 0.72, 0.78] * 6
        b = [0.5, 0.55, 0.52, 0.48, 0.53] * 6
        result = welchs_t_test(a, b)
        assert result["significant"] == True
        assert result["p_value"] < 0.05

    def test_welchs_no_difference(self):
        a = [0.7, 0.7, 0.7, 0.7, 0.7]
        b = [0.7, 0.7, 0.7, 0.7, 0.7]
        result = welchs_t_test(a, b)
        assert result["significant"] == False

    def test_cohens_d_positive(self):
        a = [0.8, 0.85, 0.82]
        b = [0.5, 0.55, 0.52]
        d = cohens_d(a, b)
        assert d > 0

    def test_bonferroni_increases_threshold(self):
        raw_p = [0.03, 0.04, 0.05, 0.06]
        corrected = bonferroni_correction(raw_p, 4)
        assert all(c >= r for c, r in zip(corrected, raw_p))

    def test_spearman_perfect_correlation(self):
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]
        result = spearman_correlation(x, y)
        assert abs(result["rho"] - 1.0) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
