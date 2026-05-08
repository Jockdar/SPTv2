"""
spt_system/core/llm_scorer.py
U-01 & U-05 Upgrade: LLM-as-a-Scorer for MOPS components.

Replaces the hardcoded heuristic pattern matching (LP-01, LP-05) with 
a structured LLM-as-a-Judge. This evaluates the tutor's explanation 
on four dimensions (R_style, R_co, R_cog, R_eng) simultaneously 
using a single API call, returning scores in [0.0, 1.0].
"""

import json
import re
from typing import Dict
from agents.llm_router import LLMRouter

SCORER_SYSTEM_PROMPT = """You are an expert pedagogical evaluator.
Your task is to score a peer tutor's explanation on four specific pedagogical dimensions.

You will receive:
1. The student's previous response (if any)
2. The peer tutor's explanation

Score each of the following dimensions on a continuous scale from 0.0 to 1.0:

1. R_style (Register & Readability): 
   - 1.0 = Uses relatable analogies, discourse markers, conversational tone.
   - 0.0 = Dense, overly formal textbook lecture.

2. R_co (Co-construction): 
   - 1.0 = Actively invites the student to build knowledge (e.g., Socratic questions).
   - 0.0 = Just lectures without inviting input.

3. R_cog (Cognitive Conflict): 
   - 1.0 = Surfaces and addresses contradictions or student misconceptions.
   - 0.0 = Ignores misconceptions or no conflict present.

4. R_eng (Engagement): 
   - 1.0 = Highly engaging, promotes active thinking.
   - 0.0 = Passive knowledge transmission.

Output ONLY a JSON object with this exact structure:
{
  "R_style": float,
  "R_co": float,
  "R_cog": float,
  "R_eng": float,
  "reasoning": "1-2 sentences justifying the scores"
}"""


class MOPSLLMScorer:
    """LLM-based scorer for MOPS pedagogical dimensions."""
    
    def __init__(self, model: str = "gemini-3.1-flash-lite", seed: int | None = None):
        self.router = LLMRouter()
        self.model = model
        self.seed = seed

    def evaluate_turn(self, tutor_explanation: str, student_response: str = "") -> Dict[str, float]:
        """
        Evaluate a single turn and return all 4 MOPS components.
        Returns a dictionary with R_style, R_co, R_cog, R_eng.
        """
        if not tutor_explanation.strip():
            return {"R_style": 0.0, "R_co": 0.0, "R_cog": 0.0, "R_eng": 0.0}

        user_content = f"STUDENT RESPONSE:\n{student_response or '(None - Start of session)'}\n\n"
        user_content += f"TUTOR EXPLANATION:\n{tutor_explanation}"

        try:
            response = self.router.chat_complete(
                model=self.model,
                messages=[
                    {"role": "system", "content": SCORER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content}
                ],
                max_tokens=200,
                temperature=0.1,
                seed=self.seed
            )
            
            raw = response.content
            clean = re.sub(r"```(?:json)?", "", raw).strip()
            data = json.loads(clean)
            
            return {
                "R_style": max(0.0, min(1.0, float(data.get("R_style", 0.0)))),
                "R_co": max(0.0, min(1.0, float(data.get("R_co", 0.0)))),
                "R_cog": max(0.0, min(1.0, float(data.get("R_cog", 0.0)))),
                "R_eng": max(0.0, min(1.0, float(data.get("R_eng", 0.0)))),
            }
        except Exception as e:
            # Fallback to neutral scores if the API call fails or JSON is malformed
            return {"R_style": 0.5, "R_co": 0.0, "R_cog": 0.0, "R_eng": 0.5}
