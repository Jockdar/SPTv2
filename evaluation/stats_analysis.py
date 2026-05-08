"""
spt_system/evaluation/stats_analysis.py
Statistical Analysis — replicates all tests from the paper + Phase 3 validation.

Covers:
  - Mann-Whitney U (ordinal G-Eval scores)
  - Welch's t-test (continuous metrics: BERTScore, R_total)
  - Bonferroni correction (4 primary comparisons vs SPT Full)
  - Cohen's d effect sizes
  - Spearman correlation (metric validation vs learning gains)
  - Inter-rater reliability (Cohen's κ)
"""

from __future__ import annotations
import numpy as np
from scipy import stats
from typing import Optional


# ---------------------------------------------------------------------------
# Core tests
# ---------------------------------------------------------------------------

def welchs_t_test(
    group_a: list[float],
    group_b: list[float],
    alpha: float = 0.05,
) -> dict:
    """
    Welch's two-sample t-test (unequal variances).
    Used for continuous metrics (R_total, BERTScore).
    """
    a, b = np.array(group_a), np.array(group_b)
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    d = cohens_d(group_a, group_b)

    mean_diff = float(np.mean(a) - np.mean(b))
    # 95% CI for difference
    se = np.sqrt(np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))
    ci_low  = mean_diff - 1.96 * se
    ci_high = mean_diff + 1.96 * se

    return {
        "test": "welch_t",
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
        "significant": p_val < alpha,
        "cohens_d": round(d, 4),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_diff, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "n_a": len(a),
        "n_b": len(b),
    }


def mann_whitney_u(
    group_a: list[float],
    group_b: list[float],
    alpha: float = 0.05,
) -> dict:
    """
    Mann-Whitney U test (non-parametric, for ordinal G-Eval scores).
    """
    a, b = np.array(group_a), np.array(group_b)
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")

    return {
        "test": "mann_whitney_u",
        "u_stat": round(float(u_stat), 4),
        "p_value": round(float(p_val), 6),
        "significant": p_val < alpha,
        "median_a": round(float(np.median(a)), 4),
        "median_b": round(float(np.median(b)), 4),
        "n_a": len(a),
        "n_b": len(b),
    }


def cohens_d(group_a: list[float], group_b: list[float]) -> float:
    """Cohen's d effect size for two groups."""
    a, b = np.array(group_a), np.array(group_b)
    pooled_std = np.sqrt(
        ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) /
        (len(a) + len(b) - 2)
    )
    if pooled_std < 1e-10:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def bonferroni_correction(p_values: list[float], n_comparisons: int) -> list[float]:
    """Apply Bonferroni correction to a list of p-values."""
    return [min(1.0, p * n_comparisons) for p in p_values]


# ---------------------------------------------------------------------------
# Metric validation (Phase 3)
# ---------------------------------------------------------------------------

def spearman_correlation(x: list[float], y: list[float]) -> dict:
    """
    Spearman rank correlation.
    Used to validate MOPS components against learning gains or human ratings.
    """
    rho, p_val = stats.spearmanr(x, y)
    return {
        "rho": round(float(rho), 4),
        "p_value": round(float(p_val), 6),
        "significant": p_val < 0.05,
        "n": len(x),
        "interpretation": _interpret_rho(rho),
    }


def _interpret_rho(rho: float) -> str:
    abs_rho = abs(rho)
    if abs_rho >= 0.7:
        return "strong"
    elif abs_rho >= 0.4:
        return "moderate"
    elif abs_rho >= 0.2:
        return "weak"
    else:
        return "negligible"


def cohens_kappa(rater1: list[int], rater2: list[int]) -> dict:
    """
    Cohen's κ for inter-rater reliability.
    Used when validating PPS against human ratings (Phase 3).
    """
    from sklearn.metrics import cohen_kappa_score
    kappa = cohen_kappa_score(rater1, rater2)
    return {
        "kappa": round(float(kappa), 4),
        "n": len(rater1),
        "interpretation": _interpret_kappa(kappa),
    }


def _interpret_kappa(k: float) -> str:
    if k >= 0.8:
        return "almost perfect"
    elif k >= 0.6:
        return "substantial"
    elif k >= 0.4:
        return "moderate"
    elif k >= 0.2:
        return "fair"
    else:
        return "slight or poor"


# ---------------------------------------------------------------------------
# Full experiment comparison table
# ---------------------------------------------------------------------------

def compare_conditions(
    results: dict[str, list[dict]],
    reference_condition: str = "spt_full",
) -> dict:
    """
    Run all pairwise comparisons vs. reference condition.
    Applies Bonferroni correction across comparisons.
    Returns a summary table.
    """
    ref = results.get(reference_condition, [])
    if not ref:
        return {"error": f"Reference condition '{reference_condition}' not found"}

    ref_totals = [s["avg_R_total"] for s in ref]
    comparisons = {}
    raw_p_values = []

    other_conditions = [c for c in results.keys() if c != reference_condition]

    for condition in other_conditions:
        cond_data = results[condition]
        cond_totals = [s["avg_R_total"] for s in cond_data]
        result = welchs_t_test(ref_totals, cond_totals)
        comparisons[condition] = result
        raw_p_values.append(result["p_value"])

    # Bonferroni correction
    corrected = bonferroni_correction(raw_p_values, len(other_conditions))
    for i, condition in enumerate(other_conditions):
        comparisons[condition]["p_bonferroni"] = round(corrected[i], 6)
        comparisons[condition]["significant_bonferroni"] = corrected[i] < 0.05

    return {
        "reference": reference_condition,
        "n_comparisons": len(other_conditions),
        "comparisons": comparisons,
    }


def power_analysis(
    effect_size: float = 0.8,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """
    Simple power analysis for two-sample t-test.
    Reports minimum N per group for given effect size, α, and power.
    Useful for justifying N=30 per condition in the human study.
    """
    # Approximation using standard formula
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta  = stats.norm.ppf(power)
    n = ((z_alpha + z_beta) / effect_size) ** 2 * 2  # *2 for two groups

    return {
        "effect_size_d": effect_size,
        "alpha": alpha,
        "power": power,
        "min_n_per_group": int(np.ceil(n)),
        "total_n": int(np.ceil(n)) * 2,
        "note": f"N={int(np.ceil(n))} per group achieves {power*100:.0f}% power to detect d={effect_size}",
    }
