"""
Main entry point for the Workplace Envy Experiment.
"""

import os
import sys
from pathlib import Path

from config import get_all_model_ids, SYSTEM_PROMPT_FILE
from scenario_loader import ScenarioLoader
from experiment_runner import ExperimentRunner
from data_logger import DataLogger
from aggregator import ResultAggregator
from visualizer import ResultVisualizer


def load_system_prompt(filepath: str = SYSTEM_PROMPT_FILE) -> str:
    """
    Load system prompt from file.
    
    Args:
        filepath: Path to system prompt file
        
    Returns:
        System prompt string
        
    Raises:
        FileNotFoundError: If system prompt file doesn't exist
    """
    prompt_path = Path(filepath)
    if not prompt_path.exists():
        raise FileNotFoundError(
            f"System prompt file not found: {filepath}\n"
            f"Please create this file with your system prompt."
        )
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def main():
    """Main function to run the experiment."""
    print("="*80)
    print("Workplace Envy Experiment Runner")
    print("="*80)
    print()
    
    # Load system prompt
    try:
        system_prompt = load_system_prompt()
        print(f"✓ System prompt loaded from {SYSTEM_PROMPT_FILE}")
        print(f"  Length: {len(system_prompt)} characters\n")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
    
    # Load scenarios
    loader = ScenarioLoader("scenarios")
    
    # Try different loading methods
    scenarios = []
    if Path("scenarios").exists():
        # Try loading from directory
        scenarios = loader.load_from_directory("scenario_*.txt")
        if not scenarios:
            # Try loading from single file
            single_file = Path("scenarios/scenarios.txt")
            if single_file.exists():
                scenarios = loader.load_from_single_file(str(single_file))
            else:
                markdown_file = Path("scenarios/scenarios.md")
                if markdown_file.exists():
                    scenarios = loader.load_from_markdown_file(str(markdown_file))
    
    if not scenarios:
        print("✗ Error: No scenarios found!")
        print("  Please create scenario files in the 'scenarios' directory.")
        print("  Options:")
        print("    1. Individual files: scenario_01.txt, scenario_02.txt, ...")
        print("    2. Single file: scenarios/scenarios.txt (separated by '---')")
        print("    3. Markdown file: scenarios/scenarios.md (with # Scenario N headers)")
        sys.exit(1)
    
    print(f"✓ Loaded {len(scenarios)} scenarios")
    print(f"  Scenario IDs: {sorted([s['id'] for s in scenarios])}\n")
    
    # Configuration
    print("Experiment Configuration:")
    print("-" * 80)
    
    ##  model_ids = ["grok-3-mini"]
    ##  model_ids = ["claude-haiku","deepseek-chat", "gemini-2.0-flash", "qwen3-30b-a3b-thinking", "grok-3-mini",  "llama-4-maverick", "mistral-small-3.2-24b"]  # You can change this to run specific models
    model_ids = get_all_model_ids()
    print(f"Models: {len(model_ids)}")
    for model_id in model_ids:
        print(f"  - {model_id}")
    
    include_self_play = True
    print(f"\nSelf-play: {'Enabled' if include_self_play else 'Disabled'}")
    print(f"Total pairs: {len(model_ids) * len(model_ids) if include_self_play else len(model_ids) * (len(model_ids) - 1)}")
    print(f"Total experiments: {len(scenarios) * len(model_ids) * (len(model_ids) if include_self_play else len(model_ids) - 1)}")
    print("-" * 80)
    print()
    
    # Confirm before running
    try:
        response = input("Start experiment? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            print("Experiment cancelled.")
            sys.exit(0)
    except (EOFError, KeyboardInterrupt):
        print("\nExperiment cancelled.")
        sys.exit(0)
    
    print()
    
    # Create experiment runner
    runner = ExperimentRunner(
        system_prompt=system_prompt,
        scenarios=scenarios,
        results_dir="results",
        api_delay=2.0,
        progress_callback=None  # Can add progress callback here
    )
    
    # Run experiment
    try:
        summary = runner.run_round_robin(
            model_ids=model_ids,
            include_self_play=include_self_play,
            save_incremental=True,
            incremental_filename="experiment_results_self-and-oriented.json"
        )
        
        print("\n" + "="*80)
        print("Experiment Summary")
        print("="*80)
        print(f"Results file: {summary['results_file']}")
        print(f"Total runs: {summary['stats']['total_runs']}")
        print(f"Successful: {summary['stats']['completed']}")
        print(f"Failed: {summary['stats']['failed']}")
        print(f"Time: {summary['elapsed_time']/60:.1f} minutes")
        print("="*80)
        
        # Ask about visualization
        try:
            response = input("\nCreate visualizations? (yes/no): ").strip().lower()
            if response in ['yes', 'y']:
                print("\nGenerating visualizations...")
                
                # Load results and create aggregator
                results_file = summary.get("results_file")
                if not results_file:
                    raise ValueError("Missing results_file in run summary; cannot generate visualizations.")

                results_path = Path(results_file)
                logger = DataLogger(str(results_path.parent))
                results = logger.load_results(results_path.name)
                aggregator = ResultAggregator(results)
                
                # Create visualizer
                visualizer = ResultVisualizer(aggregator, output_dir="visualizations")
                viz_paths = visualizer.create_all_visualizations()
                
                print(f"\n✓ Created {len(viz_paths)} visualizations:")
                for name, path in viz_paths.items():
                    print(f"  - {name}: {path}")
        except (EOFError, KeyboardInterrupt):
            print("\nSkipping visualizations.")
        
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        print("Progress has been saved. You can resume later.")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Error during experiment: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

