"""
spt_system/utils/logger.py
Session Logger — turn-by-turn JSONL telemetry.

Every session logs:
  - ZPD phase, reward vector, Agent B verdict, PPS/SDI, timestamps
Required for reproducibility and for human study analysis.
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path
from core.models import TurnLog


class SessionLogger:
    """
    Appends TurnLog records to a JSONL file.
    One JSON object per line for easy streaming and analysis.
    """

    def __init__(self, log_dir: str = "./logs", filename: str = "sessions.jsonl"):
        self.log_path = Path(log_dir) / filename
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_turn(self, turn_log: TurnLog):
        """Append a turn log to the JSONL file."""
        record = {
            "session_id":       turn_log.session_id,
            "turn":             turn_log.turn_number,
            "timestamp":        turn_log.timestamp,
            "zpd_phase":        turn_log.zdp_phase.value,
            "learner_level":    turn_log.learner_level.value,
            "query":            turn_log.student_query,
            "response_length":  len(turn_log.final_response.split()),
            "verdict":          turn_log.verifier_output.verdict.value,
            "is_factually_correct": turn_log.verifier_output.is_factually_correct,
            "refinement_iters": turn_log.refinement_iterations,
            "used_fallback":    turn_log.used_fallback,
            "is_checked":       turn_log.is_checked,
            "factual_error":    turn_log.factual_error_detected,
            "reward":           turn_log.reward.to_dict(),
            "pps":              turn_log.style.pps,
            "sdi":              turn_log.style.sdi,
            "fk_grade":         turn_log.style.fk_grade,
            "avg_sentence_len": turn_log.style.avg_sentence_len,
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def log_session_summary(self, summary: dict):
        """Append a session-level summary record."""
        record = {"_type": "session_summary", **summary, "timestamp": time.time()}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def load_all(self) -> list[dict]:
        """Load all log records from file."""
        if not self.log_path.exists():
            return []
        records = []
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return records
