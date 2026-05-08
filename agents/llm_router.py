"""
spt_system/agents/llm_router.py
Provider-Agnostic LLM Router — U-08 upgrade.

Routes model names to the correct API client (Mistral, Groq, OpenAI).
This enables the ext_baseline condition (gemini-3.1-flash-lite via Groq)
to work through Agent A, which previously hardcoded the Mistral client.

Usage:
    router = LLMRouter()
    response = router.chat_complete(
        model="gemini-3.1-flash-lite",
        messages=[...],
        max_tokens=400,
        temperature=0.7,
    )
"""

from __future__ import annotations
import os
import time
from dotenv import load_dotenv
from dataclasses import dataclass
from enum import Enum

load_dotenv()


class Provider(str, Enum):
    MISTRAL = "mistral"
    GROQ    = "groq"
    OPENAI  = "openai"
    GOOGLE  = "google"


# Model prefix → provider mapping
MODEL_PROVIDER_MAP: dict[str, Provider] = {
    "mistral":  Provider.MISTRAL,
    "open-mistral": Provider.MISTRAL,
    "llama":    Provider.GROQ,
    "mixtral":  Provider.GROQ,
    "gemma":    Provider.GROQ,
    "gemma2":   Provider.GROQ,
    "gpt-":     Provider.OPENAI,
    "o1":       Provider.OPENAI,
    "o3":       Provider.OPENAI,
    "gemini":   Provider.GOOGLE,
}


def _detect_provider(model: str) -> Provider:
    """Detect API provider from model name prefix."""
    model_lower = model.lower()
    for prefix, provider in MODEL_PROVIDER_MAP.items():
        if model_lower.startswith(prefix):
            return provider
    # Default to Google for unknown models in May 2026
    return Provider.GOOGLE


@dataclass
class LLMResponse:
    """Unified response from any provider."""
    content: str
    model: str
    provider: Provider
    usage: dict | None = None


class LLMRouter:
    """
    Provider-agnostic LLM router.

    Lazily initialises API clients on first use for each provider.
    Provides a unified interface for chat completions across Mistral, Groq, and OpenAI.
    """

    def __init__(self):
        self._clients: dict[Provider, object] = {}

    def _get_client(self, provider: Provider):
        """Lazily initialise and return the client for a given provider."""
        if provider not in self._clients:
            if provider == Provider.MISTRAL:
                from mistralai import Mistral
                self._clients[provider] = Mistral(
                    api_key=os.environ["MISTRAL_API_KEY"]
                )
            elif provider == Provider.GROQ:
                from groq import Groq
                self._clients[provider] = Groq(
                    api_key=os.environ["GROQ_API_KEY"]
                )
            elif provider == Provider.OPENAI:
                from openai import OpenAI
                self._clients[provider] = OpenAI(
                    api_key=os.environ.get("OPENAI_API_KEY", "")
                )
            elif provider == Provider.GOOGLE:
                import google.generativeai as genai
                genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
                self._clients[provider] = genai
        return self._clients[provider]

    def chat_complete(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 400,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> LLMResponse:
        """
        Unified chat completion across providers.

        Args:
            model:       Model identifier (e.g. "gemini-3.1-flash-lite", "gemini-3.1-flash-lite")
            messages:    Chat messages in OpenAI format [{"role": ..., "content": ...}]
            max_tokens:  Maximum response tokens
            temperature: Sampling temperature
            seed:        Random seed for reproducibility (provider support varies)

        Returns:
            LLMResponse with the generated text
        """
        provider = _detect_provider(model)
        client = self._get_client(provider)

        max_retries = 5
        base_delay = 5

        for attempt in range(max_retries):
            try:
                if provider == Provider.MISTRAL:
                    kwargs = dict(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    if seed is not None:
                        kwargs["random_seed"] = seed
                    response = client.chat.complete(**kwargs)
                    return LLMResponse(
                        content=response.choices[0].message.content.strip(),
                        model=model,
                        provider=provider,
                    )

                elif provider == Provider.GROQ:
                    kwargs = dict(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    if seed is not None:
                        kwargs["seed"] = seed
                    response = client.chat.completions.create(**kwargs)
                    return LLMResponse(
                        content=response.choices[0].message.content.strip(),
                        model=model,
                        provider=provider,
                    )

                elif provider == Provider.OPENAI:
                    kwargs = dict(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    if seed is not None:
                        kwargs["seed"] = seed
                    response = client.chat.completions.create(**kwargs)
                    return LLMResponse(
                        content=response.choices[0].message.content.strip(),
                        model=model,
                        provider=provider,
                    )

                elif provider == Provider.GOOGLE:
                    # Convert OpenAI messages to Gemini format
                    # System message must be extracted for system_instruction
                    system_instr = ""
                    gemini_msgs = []
                    for m in messages:
                        if m["role"] == "system":
                            system_instr = m["content"]
                        else:
                            role = "user" if m["role"] == "user" else "model"
                            gemini_msgs.append({"role": role, "parts": [m["content"]]})

                    genai_client = client
                    
                    # Disable safety filters for research/STEM tutoring
                    safety_settings = [
                        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                    ]
                    
                    model_obj = genai_client.GenerativeModel(
                        model_name=model,
                        system_instruction=system_instr if system_instr else None,
                        safety_settings=safety_settings
                    )
                    
                    config = genai_client.types.GenerationConfig(
                        max_output_tokens=max_tokens,
                        temperature=temperature,
                    )
                    
                    # Note: Gemini doesn't have a direct 'seed' param in generate_content,
                    # but we pass it as a candidate if needed for future proofing.
                    
                    response = model_obj.generate_content(
                        gemini_msgs,
                        generation_config=config
                    )
                    
                    try:
                        return LLMResponse(
                            content=response.text.strip(),
                            model=model,
                            provider=provider,
                        )
                    except ValueError:
                        # Safety block or empty response
                        print(f"[Safety/Empty] Gemini blocked response for {model}. Retrying...")
                        if attempt < max_retries - 1:
                            time.sleep(2)
                            continue
                        return LLMResponse(content="I'm sorry, I'm having trouble explaining that right now.", model=model, provider=provider)

                else:
                    raise ValueError(f"Unknown provider: {provider}")

            except Exception as e:
                # Handle rate limits
                error_msg = str(e).lower()
                if "429" in error_msg or "rate limit" in error_msg:
                    if attempt < max_retries - 1:
                        sleep_time = base_delay * (2 ** attempt)
                        print(f"[Rate Limit] Provider {provider.value} rate limit hit. Waiting {sleep_time}s before retry {attempt + 1}/{max_retries}...")
                        time.sleep(sleep_time)
                        continue
                raise e

