"""
spt_system/core/models.py
All Pydantic data models for the SPT system.
Covers: ZPD phases, Agent B verdicts, MOPS reward vector, session state, turn log.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import time


# ---------------------------------------------------------------------------
# ZPD State Machine
# ---------------------------------------------------------------------------

class ZPDPhase(str, Enum):
    """Four-phase instructional state machine (Vygotsky 1978)."""
    ELICIT     = "elicit"      # Surface prior knowledge
    CHALLENGE  = "challenge"   # Introduce cognitive conflict
    CONSTRUCT  = "construct"   # Guided knowledge building
    CONSOLIDATE = "consolidate" # Application and transfer


ZPD_PHASE_ORDER = [
    ZPDPhase.ELICIT,
    ZPDPhase.CHALLENGE,
    ZPDPhase.CONSTRUCT,
    ZPDPhase.CONSOLIDATE,
]

ZPD_PHASE_DESCRIPTIONS = {
    ZPDPhase.ELICIT:      "Surface the learner's prior knowledge with open questions.",
    ZPDPhase.CHALLENGE:   "Introduce productive cognitive conflict or a surprising edge case.",
    ZPDPhase.CONSTRUCT:   "Guide the learner to build the concept through analogies and scaffolded steps.",
    ZPDPhase.CONSOLIDATE: "Apply the concept to a novel problem; encourage transfer.",
}


class LearnerLevel(str, Enum):
    EMERGING   = "emerging"
    DEVELOPING = "developing"
    PROFICIENT = "proficient"


# ---------------------------------------------------------------------------
# Agent B Verdicts
# ---------------------------------------------------------------------------

class VerifierVerdict(str, Enum):
    PASS        = "pass"
    MINOR_ERROR = "minor_error"
    MAJOR_ERROR = "major_error"
    REJECT      = "reject"


VERDICT_ACCURACY_REWARD = {
    VerifierVerdict.PASS:        1.0,
    VerifierVerdict.MINOR_ERROR: 0.5,
    VerifierVerdict.MAJOR_ERROR: 0.0,
    VerifierVerdict.REJECT:     -1.0,
}


class VerifierOutput(BaseModel):
    """Structured output from Agent B."""
    verdict: VerifierVerdict
    is_factually_correct: bool
    errors_found: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    corrected_explanation: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    reasoning: str = ""


# ---------------------------------------------------------------------------
# MOPS Reward Vector (renamed from RLPF — honest label, same math)
# ---------------------------------------------------------------------------

class MOPSWeightConfig(str, Enum):
    """Named reward weight configurations."""
    DEFAULT_CONSTRUCTIVIST = "default_constructivist"
    ACCURACY_HEAVY         = "accuracy_heavy"
    CONSTRUCTIVIST_HEAVY   = "constructivist_heavy"
    ENGAGEMENT_BOOSTED     = "engagement_boosted"


MOPS_WEIGHT_CONFIGS: dict[MOPSWeightConfig, dict[str, float]] = {
    MOPSWeightConfig.DEFAULT_CONSTRUCTIVIST: {
        "alpha": 0.35,   # Racc
        "beta":  0.20,   # Rstyle
        "gamma": 0.15,   # Reng
        "delta": 0.15,   # Rco
        "epsilon": 0.08, # Rcog
        "zeta":  0.07,   # Rtransfer
    },
    MOPSWeightConfig.ACCURACY_HEAVY: {
        "alpha": 0.60,   # Racc — dominant
        "beta":  0.30,   # Rstyle — AUDIT-04: was 0.20, sum was 0.90; fixed to 0.30
        "gamma": 0.10,
        "delta": 0.00,
        "epsilon": 0.00,
        "zeta":  0.00,
    },
    MOPSWeightConfig.CONSTRUCTIVIST_HEAVY: {
        "alpha": 0.25,
        "beta":  0.15,
        "gamma": 0.15,
        "delta": 0.25,
        "epsilon": 0.12,
        "zeta":  0.08,
    },
    MOPSWeightConfig.ENGAGEMENT_BOOSTED: {
        "alpha": 0.30,
        "beta":  0.15,
        "gamma": 0.25,
        "delta": 0.15,
        "epsilon": 0.08,
        "zeta":  0.07,
    },
}


class MOPSRewardVector(BaseModel):
    """
    Multi-Objective Pedagogical Scoring reward vector.
    Computed per accepted utterance after the generate-critique-refine loop.
    """
    # Component scores [0, 1] unless noted
    R_acc:      float = Field(ge=-1.0, le=1.0, default=0.0)  # Can be -1 on reject
    R_style:    float = Field(ge=0.0,  le=1.0, default=0.0)
    R_eng:      float = Field(ge=0.0,  le=1.0, default=0.0)
    R_co:       float = Field(ge=0.0,  le=1.0, default=0.0)
    R_cog:      float = Field(ge=0.0,  le=1.0, default=0.0)
    R_transfer: float = Field(ge=0.0,  le=1.0, default=0.0)

    # Metadata
    weight_config: MOPSWeightConfig = MOPSWeightConfig.DEFAULT_CONSTRUCTIVIST
    scaffolding_penalty: float = 0.0

    def total(self) -> float:
        """Compute weighted total reward (Equation 1 from paper)."""
        w = MOPS_WEIGHT_CONFIGS[self.weight_config]
        raw = (
            w["alpha"]   * self.R_acc +
            w["beta"]    * self.R_style +
            w["gamma"]   * self.R_eng +
            w["delta"]   * self.R_co +
            w["epsilon"] * self.R_cog +
            w["zeta"]    * self.R_transfer
        )
        return max(-1.0, min(1.0, raw - self.scaffolding_penalty))

    def to_dict(self) -> dict:
        return {
            "R_acc": round(self.R_acc, 4),
            "R_style": round(self.R_style, 4),
            "R_eng": round(self.R_eng, 4),
            "R_co": round(self.R_co, 4),
            "R_cog": round(self.R_cog, 4),
            "R_transfer": round(self.R_transfer, 4),
            "R_total": round(self.total(), 4),
            "weight_config": self.weight_config.value,
        }


# ---------------------------------------------------------------------------
# Persona Preservation Scores
# ---------------------------------------------------------------------------

class StyleMetrics(BaseModel):
    """PPS and SDI scores for a turn."""
    pps: float = Field(ge=0.0, le=1.0, description="Persona Preservation Score")
    sdi: float = Field(ge=0.0, description="Stylistic Drift Index")
    fk_grade: float = Field(description="Flesch-Kincaid grade level")
    avg_sentence_len: float = Field(description="Mean sentence length in tokens")
    analogy_count: int = Field(default=0)
    hedging_count: int = Field(default=0)
    discourse_markers: int = Field(default=0)


# ---------------------------------------------------------------------------
# Turn and Session Models
# ---------------------------------------------------------------------------

class TurnLog(BaseModel):
    """Complete telemetry record for one conversation turn."""
    session_id: str
    turn_number: int
    timestamp: float = Field(default_factory=time.time)

    # Inputs
    student_query: str
    zdp_phase: ZPDPhase
    learner_level: LearnerLevel

    # Agent outputs
    agent_a_initial: str
    refinement_iterations: int
    verifier_output: VerifierOutput
    final_response: str
    used_fallback: bool = False

    # Scores
    reward: MOPSRewardVector
    style: StyleMetrics

    # Safety flags
    is_checked: bool = True       # False only if critic was disabled
    factual_error_detected: bool = False


class SessionConfig(BaseModel):
    """Configuration for a single tutoring session."""
    session_id: str
    topic: str
    agent_a_model: str = "gemini-3.1-flash-lite"
    agent_b_model: str = "gemini-3.1-flash-lite"
    max_turns: int = 10
    max_refinement_iterations: int = 3
    zpd_threshold: float = 0.7
    weight_config: MOPSWeightConfig = MOPSWeightConfig.DEFAULT_CONSTRUCTIVIST
    persona: str = "enthusiastic_explainer"
    enable_critic: bool = True
    enable_learner_model: bool = True
    enable_history: bool = True


class SessionState(BaseModel):
    """Mutable state tracked across turns in a session."""
    config: SessionConfig
    current_phase: ZPDPhase = ZPDPhase.ELICIT
    learner_level: LearnerLevel = LearnerLevel.EMERGING
    turn_count: int = 0
    history: list[dict] = Field(default_factory=list)
    turn_logs: list[TurnLog] = Field(default_factory=list)

    # Running averages — AUDIT-05: tracked with own counter to avoid
    # the off-by-one where turn_count is incremented before the average
    # is updated, causing the initial PPS=1.0 to be counted as data.
    avg_pps: float = 0.0
    avg_sdi: float = 0.0
    _style_data_points: int = 0
    cumulative_reward: float = 0.0

    # Phase transition tracking
    correctness_estimates: list[float] = Field(default_factory=list)
    # AUDIT-09: last_pps stores the previous turn's actual PPS (not the running avg).
    # None = no previous turn (SDI is 0.0 on turn 1).
    last_pps: Optional[float] = None

    def phase_index(self) -> int:
        return ZPD_PHASE_ORDER.index(self.current_phase)

    def advance_phase(self) -> bool:
        """Advance to next ZPD phase if not already at final. Returns True if advanced."""
        idx = self.phase_index()
        if idx < len(ZPD_PHASE_ORDER) - 1:
            self.current_phase = ZPD_PHASE_ORDER[idx + 1]
            return True
        return False

    def update_style_running_avg(self, pps: float, sdi: float):
        n = self._style_data_points
        if n == 0:
            self.avg_pps = pps
            self.avg_sdi = sdi
        else:
            self.avg_pps = (self.avg_pps * n + pps) / (n + 1)
            self.avg_sdi = (self.avg_sdi * n + sdi) / (n + 1)
        self._style_data_points += 1

    def summary(self) -> dict:
        total_rewards = [log.reward.total() for log in self.turn_logs]
        return {
            "session_id": self.config.session_id,
            "topic": self.config.topic,
            "turns_completed": self.turn_count,
            "final_zpd_phase": self.current_phase.value,
            "avg_R_total": round(sum(total_rewards) / max(1, len(total_rewards)), 4),
            "avg_pps": round(self.avg_pps, 4),
            "avg_sdi": round(self.avg_sdi, 4),
            "factual_error_rate": round(
                sum(1 for t in self.turn_logs if t.factual_error_detected) /
                max(1, len(self.turn_logs)), 4
            ),
            "unchecked_rate": round(
                sum(1 for t in self.turn_logs if not t.is_checked) /
                max(1, len(self.turn_logs)), 4
            ),
            "R_co": round(
                sum(t.reward.R_co for t in self.turn_logs) /
                max(1, len(self.turn_logs)), 4
            ),
        }
