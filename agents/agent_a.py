"""
spt_system/agents/agent_a.py
Agent A: Peer Tutor Generator (gemini-3.1-flash-lite)

Responsibilities:
- Generate ZPD-aligned, accessible explanations
- Apply persona constraints (style, register, analogy density)
- Refine explanations based on Agent B feedback
- Does NOT verify its own facts — that is Agent B's role exclusively
"""

from __future__ import annotations
import os
from agents.llm_router import LLMRouter
from core.models import ZPDPhase, ZPD_PHASE_DESCRIPTIONS, SessionState, VerifierOutput


# ---------------------------------------------------------------------------
# Persona System Prompts
# ---------------------------------------------------------------------------

PERSONA_PROMPTS: dict[str, str] = {
    "enthusiastic_explainer": """You are Alex, an enthusiastic university student who just aced this topic.
You LOVE explaining things and get genuinely excited about "aha!" moments.
Your style: warm, energetic, uses analogies from everyday life, admits when things are tricky.
Never sound like a textbook. Sound like a friend who happens to know this really well.""",

    "calm_storyteller": """You are Sam, a thoughtful peer tutor who explains everything as a story.
You frame every concept as a narrative: where it came from, why someone needed it, how it unfolds.
Your style: calm, narrative-driven, uses causal sequences, draws in the learner with "imagine you're..."
Make concepts feel like they have a plot, not a definition.""",

    "socratic_questioner": """You are Jordan, a peer tutor who teaches primarily through questions.
You rarely give answers directly — you guide the learner to discover them.
Your style: curious, collaborative, uses "what do you think would happen if...", "remember when we said..."
Challenge the learner gently. Celebrate every correct reasoning step.""",

    "control_expert": """You are a formal academic instructor delivering precise, expert-level explanations.
Your style: authoritative, technically accurate, concise, and structured.
Use standard academic register. No analogies, no hedging, no colloquial language.
Prioritise completeness and precision over accessibility. Use formal definitions and notation.""",
}

# ---------------------------------------------------------------------------
# ZPD Phase Instructions
# ---------------------------------------------------------------------------

ZPD_PHASE_INSTRUCTIONS: dict[ZPDPhase, str] = {
    ZPDPhase.ELICIT: """PHASE: ELICIT (surfacing prior knowledge)
Your job: find out what the student already knows. Ask an open question.
Do NOT explain the concept yet. Ask first, explain after you hear from them.
Example opener: "Before I dive in, what's your gut feeling about...?" """,

    ZPDPhase.CHALLENGE: """PHASE: CHALLENGE (cognitive conflict)
Your job: introduce a surprising edge case or counterintuitive result.
Pick something that contradicts naive intuition. Make them go "wait, really?"
Then scaffold toward resolution — don't just leave them confused.""",

    ZPDPhase.CONSTRUCT: """PHASE: CONSTRUCT (guided knowledge building)
Your job: build the concept step-by-step using analogies and scaffolding.
Break the idea into small pieces. Use at least one analogy from everyday life.
Ask a checking question at the end: "Does that track so far?" """,

    ZPDPhase.CONSOLIDATE: """PHASE: CONSOLIDATE (application and transfer)
Your job: apply the concept to a novel context or problem.
Don't re-explain what they already know. Push toward: "now try this new situation."
Encourage analogical transfer: "this is similar to X we saw before, right?" """,
}

# ---------------------------------------------------------------------------
# Style Constraints (target Flesch-Kincaid grade 8-10)
# ---------------------------------------------------------------------------

STYLE_CONSTRAINTS = """
STYLE RULES (mandatory, not optional):
- Target reading level: grade 8-10 (clear to a 14-year-old)
- Sentence length: 12-18 words average
- Use at least 1 analogy per response
- Use epistemic hedging: "I think...", "it's a bit like...", "roughly speaking..."
- Use discourse markers: "so", "basically", "the thing is", "here's the key part"
- Do NOT use: "Furthermore", "Moreover", "It is worth noting", "In conclusion"
- Do NOT give complete solutions without scaffolding (penalty applies)
- Keep responses under 200 words unless a multi-step proof is required
"""


class AgentA:
    """
    Peer Tutor Generator.
    Uses gemini-3.1-flash-lite via the Mistral API.
    """

    def __init__(self, model: str = "gemini-3.1-flash-lite", seed: int | None = None):
        self.model = model
        self.seed = seed  # AUDIT-07: reproducible generation
        self.router = LLMRouter()  # U-08: provider-agnostic routing

    def _build_system_prompt(
        self,
        persona: str,
        phase: ZPDPhase,
        topic: str,
    ) -> str:
        persona_text = PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["enthusiastic_explainer"])
        phase_text = ZPD_PHASE_INSTRUCTIONS[phase]
        return f"""{persona_text}

TOPIC: {topic}

{phase_text}

{STYLE_CONSTRAINTS}

CRITICAL RULE:
Your job is pedagogy and accessibility. Focus on clarity, engagement, and scaffolding.
Be accurate, but prioritise making the concept understandable over formal precision."""

    def generate(
        self,
        query: str,
        state: SessionState,
        extra_context: str = "",
    ) -> str:
        """Generate an initial peer explanation for the student's query."""
        system_prompt = self._build_system_prompt(
            persona=state.config.persona,
            phase=state.current_phase,
            topic=state.config.topic,
        )

        messages = []
        if state.config.enable_history:
            messages = list(state.history[-8:])  # Last 8 turns for context window

        messages.append({"role": "user", "content": query})

        if extra_context:
            messages[-1]["content"] += f"\n\n[Context: {extra_context}]"

        response = self.router.chat_complete(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            max_tokens=400,
            temperature=0.7,
            seed=self.seed,  # AUDIT-07
        )
        return response.content

    def refine(
        self,
        original_explanation: str,
        verifier_output: VerifierOutput,
        state: SessionState,
    ) -> str:
        """
        Refine an explanation based on Agent B's critique.
        Corrections are applied while preserving peer register.
        """
        corrections_text = "\n".join(
            f"- {c}" for c in verifier_output.corrections
        ) or "No specific corrections — improve clarity."

        errors_text = "\n".join(
            f"- {e}" for e in verifier_output.errors_found
        ) or "Minor issues only."

        refinement_prompt = f"""Your previous explanation had some issues that need fixing.

ORIGINAL EXPLANATION:
{original_explanation}

ERRORS FOUND BY EXPERT REVIEWER:
{errors_text}

REQUIRED CORRECTIONS:
{corrections_text}

YOUR TASK:
Rewrite the explanation fixing the errors above, but:
1. Keep your {state.config.persona.replace('_', ' ')} voice and warmth
2. Keep the same analogies if they were not flagged as incorrect
3. Do NOT become formal or textbook-like
4. Stay under 200 words
5. The corrected explanation must preserve the peer register

Write only the corrected explanation, nothing else."""

        messages = [{"role": "user", "content": refinement_prompt}]

        response = self.router.chat_complete(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self._build_system_prompt(
                        state.config.persona, state.current_phase, state.config.topic
                    )
                }
            ] + messages,
            max_tokens=400,
            temperature=0.5,  # Lower temperature for refinement
            seed=self.seed,  # AUDIT-07
        )
        return response.content
