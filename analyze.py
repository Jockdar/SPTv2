import json
import pandas as pd
from rich.console import Console

console = Console()

def main():
    results_path = './logs/experiment_results.json'
    
    try:
        with open(results_path, 'r') as f:
            results = json.load(f)
    except FileNotFoundError:
        console.print("[red]Experiment is still running or results not found. Please wait for it to finish.[/red]")
        return

    rows = []
    for condition, sessions in results.items():
        if not sessions: 
            continue
        rows.append({
            'Condition':      condition,
            'R_total (mean)': round(sum(s.get('avg_R_total', 0) for s in sessions) / len(sessions), 4),
            'R_co (mean)':    round(sum(s.get('R_co', 0) for s in sessions) / len(sessions), 4),
            'Unchecked %':    round(sum(s.get('unchecked_rate', 0) for s in sessions) / len(sessions) * 100, 1),
            'Avg PPS':        round(sum(s.get('avg_pps', 1) for s in sessions) / len(sessions), 4),
            'Avg SDI':        round(sum(s.get('avg_sdi', 0) for s in sessions) / len(sessions), 4),
            'N sessions':     len(sessions),
        })

    if not rows:
        console.print("[red]No completed sessions found in the results.[/red]")
        return

    df = pd.DataFrame(rows).set_index('Condition')
    console.print("\n[bold green]=== MAIN EXPERIMENT RESULTS (TABLE 5) ===[/bold green]")
    console.print(df.to_string())
    
    # Save the table for LaTeX conversion if needed
    df.to_csv('./logs/results_table.csv')
    console.print("\n[dim]Table saved to ./logs/results_table.csv[/dim]")

if __name__ == "__main__":
    main()
