from __future__ import annotations
import json
import os
import random
from typing import Dict, Any
from datasets import load_dataset

from evaluation.novice_proxy import NoviceProxy

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

class DatasetNoviceProxy(NoviceProxy):
    """
    Empirically grounded version of NoviceProxy.
    Instead of assuming random or generic confusion, this simulator samples
    a specific real-world misconception from the ASSISTments dataset, ensuring
    the tutor evaluates against historically accurate student mistakes.
    """

    # Class-level cache: the dataset is loaded ONCE and shared across all instances.
    # This eliminates a catastrophic I/O bottleneck during parallel/async runs
    # (e.g., 5000 instances would otherwise deserialize the parquet 5000 times).
    _cache: Dict[str, Any] | None = None
    
    def __init__(self, topic: str, seed: int | None = None):
        super().__init__(topic, seed)

        self.rng = random.Random(seed)
        self.assistments_data = self._load_assistments_data()
        self.empirical_profile = self._sample_empirical_profile(topic)
        
        # Override the base prompt with empirical data
        if self.empirical_profile:
            self._inject_empirical_misconception()

    @classmethod
    def _load_assistments_data(cls) -> Dict[str, Any]:
        """Loads ASSISTments data with class-level caching (singleton pattern)."""
        if cls._cache is not None:
            return cls._cache

        parquet_path = os.path.join(DATA_DIR, "assistments_full.parquet")
        json_path = os.path.join(DATA_DIR, "assistments_subset.json")
        
        try:
            if os.path.exists(parquet_path):
                # Lazy loading via Hugging Face datasets (mmap)
                # This prevents OOM on 8GB machines
                ds = load_dataset("parquet", data_files=parquet_path, split="train")
                cls._cache = {"topics": ds.to_list()}
            elif os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    cls._cache = json.load(f)
            else:
                raise FileNotFoundError("ASSISTments data missing.")
        except Exception as e:
            print(f"CRITICAL: Could not load ASSISTments dataset: {e}")
            raise RuntimeError("Missing ASSISTments dataset.") from e

        return cls._cache
        
    @classmethod
    def get_all_available_topics(cls) -> list[str]:
        """Returns a list of all dynamically available topics in the dataset."""
        data = cls._load_assistments_data()
        return [entry["topic"] for entry in data.get("topics", [])]
            
    def _sample_empirical_profile(self, target_topic: str) -> Dict[str, Any] | None:
        """Finds the topic in the dataset and samples a misconception based on empirical probabilities."""
        for entry in self.assistments_data.get("topics", []):
            if entry["topic"].lower() == target_topic.lower():
                # We have empirical data for this topic
                # Fuzzy lookup for misconceptions column
                misconceptions = entry.get("misconceptions") or entry.get("misconception_name") or entry.get("misconception")
                if not misconceptions:
                    return None
                    
                if isinstance(misconceptions, str):
                    try:
                        import ast
                        misconceptions = ast.literal_eval(misconceptions)
                    except:
                        return {
                            "p_correct_prior": entry.get("p_correct_prior", 0.5),
                            "misconception_text": misconceptions
                        }

                if isinstance(misconceptions, list):
                    weights = [m.get("prob", 1.0) for m in misconceptions]
                    sampled = self.rng.choices(misconceptions, weights=weights, k=1)[0]
                    return {
                        "p_correct_prior": entry.get("p_correct_prior", 0.5),
                        "misconception_text": sampled.get("text") or sampled.get("misconception_name") or str(sampled)
                    }
                return None
        return None

    def _inject_empirical_misconception(self):
        """Modifies the base proxy system prompt to enforce the empirical misconception."""
        empirical_text = self.empirical_profile["misconception_text"]
        
        # Append strict instructions to the existing system prompt
        empirical_injection = f"""
        
[EMPIRICAL GROUNDING - ASSISTMENTS DATASET]
You MUST act exactly like a student who has the following specific misconception:
"{empirical_text}"

Do not invent other misconceptions. Anchor all your confusion around this specific historic error until the tutor explicitly resolves it.
"""
        self.system_prompt += empirical_injection
        
    def get_empirical_metadata(self) -> Dict[str, Any]:
        """Returns the empirical data for logging."""
        if not self.empirical_profile:
            return {"error": "No empirical data for topic"}
        return {str(k): str(v) for k, v in self.empirical_profile.items()}
