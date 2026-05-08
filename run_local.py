import asyncio
import json
import os
from evaluation.async_runner import run_async_experiment

async def main():
    N_TURNS = 10
    N_TOPICS = 3
    LOG_DIR = './logs'
    
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f'Config: {N_TURNS} turns x {N_TOPICS} topics x 5 conditions')
    print(f'Logs -> {LOG_DIR}')
    
    results = await run_async_experiment(
        n_topics=N_TOPICS,
        n_turns=N_TURNS,
        log_dir=LOG_DIR,
    )
    
    # Save summary JSON
    with open(os.path.join(LOG_DIR, 'experiment_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
        
    print('\n=== EXPERIMENT COMPLETE ===')
    print(f'Results saved to {LOG_DIR}/experiment_results.json')

if __name__ == "__main__":
    asyncio.run(main())
