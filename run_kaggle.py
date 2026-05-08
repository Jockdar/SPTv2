import asyncio
import json
import os
import sys
import subprocess

# --- AUTO-INSTALL DEPENDENCIES FOR KAGGLE ---
def install_deps():
    print("Checking dependencies...")
    # faiss-cpu is for the RAG reference bank
    libs = ["faiss-cpu", "sentence-transformers", "pandas", "datasets", "rich"]
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + libs + ["-q"])
        print("✓ Dependencies verified.")
    except Exception as e:
        print(f"⚠️ Warning: Dependency install failed ({e}). Proceeding anyway...")

from evaluation.async_runner import run_async_experiment

# ---------------------------------------------------------------------------
# KAGGLE EXECUTION SCRIPT (FULL DATASET MODE)
# ---------------------------------------------------------------------------

async def main():
    install_deps() # Ensure environment is ready
    
    # SETTINGS FOR THE FULL DATASET
    N_TURNS = 10
    N_TOPICS = None  # None = Run every single topic in the dataset (Full Scale)
    LOG_DIR = './logs'
    MAX_CONCURRENT = 50  # High concurrency for the Paid Tier
    
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"--- STARTING FULL SCALE EXPERIMENT ---")
    print(f"Target: Full Dataset | Max Concurrency: {MAX_CONCURRENT}")
    print(f"Logs -> {LOG_DIR}")
    
    # Check for API Key in environment
    if not os.getenv("GOOGLE_API_KEY"):
        print("CRITICAL ERROR: GOOGLE_API_KEY not found in environment.")
        print("Please add it to Kaggle Secrets as 'GOOGLE_API_KEY'.")
        sys.exit(1)

    try:
        results = await run_async_experiment(
            n_topics=N_TOPICS,
            n_turns=N_TURNS,
            log_dir=LOG_DIR,
            max_concurrent=MAX_CONCURRENT,
            resume=True  # Safety: allow resuming if Kaggle restarts
        )
        
        # Save final summary
        with open(os.path.join(LOG_DIR, 'final_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
            
        print('\n=== FULL SCALE EXPERIMENT COMPLETE ===')
        print(f'Results saved to {LOG_DIR}/final_results.json')
        
    except Exception as e:
        print(f"FATAL EXPERIMENT ERROR: {e}")

if __name__ == "__main__":
    asyncio.run(main())
