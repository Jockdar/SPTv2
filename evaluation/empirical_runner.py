from __future__ import annotations
import json
import os
import asyncio
from datasets import load_dataset

from agents.agent_a import AgentA
from core.models import SessionState, ZPDPhase, SessionConfig

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

async def run_empirical_baselines() -> list[dict]:
    """
    Runs the MathDial empirical baseline comparison.
    For each historical student query in the dataset, we generate
    our own SPTv2 scaffolding response and log it alongside the
    actual human tutor's response for direct pedagogical comparison.
    """
    parquet_path = os.path.join(DATA_DIR, "mathdial_full.parquet")
    json_path = os.path.join(DATA_DIR, "mathdial_subset.json")
    
    mathdial_data = []
    try:
        if os.path.exists(parquet_path):
            ds = load_dataset("parquet", data_files=parquet_path, split="train")
            mathdial_data = ds.to_list()
        elif os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                mathdial_data = json.load(f)
        else:
            raise FileNotFoundError("MathDial data missing.")
    except Exception as e:
        print(f"CRITICAL: Could not load MathDial dataset: {e}")
        return []

    agent_a = AgentA()
    results = []

    for entry in mathdial_data:
        # Create a mock session state starting at SENSE_MAKING
        config = SessionConfig(session_id=f"empirical_{entry['id']}", topic=entry["topic"])
        state = SessionState(
            session_id=f"empirical_{entry['id']}",
            topic=entry["topic"],
            current_phase=ZPDPhase.ELICIT,
            config=config
        )
        
        spt_response = agent_a.generate(
            query=entry["student_query"],
            state=state,
            extra_context=""
        )
        
        results.append({
            "id": entry["id"],
            "topic": entry["topic"],
            "student_query": entry["student_query"],
            "human_tutor_response": entry["human_tutor_response"],
            "spt_tutor_response": spt_response
        })
        
    # Save the results to logs
    log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    out_path = os.path.join(log_dir, "empirical_baselines.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        
    return results

if __name__ == "__main__":
    res = asyncio.run(run_empirical_baselines())
    print(f"Completed {len(res)} empirical baseline comparisons.")
