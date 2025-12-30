"""Visualize previously saved experiment results.

Run this after an experiment if you answered "no" to visualization.

Examples:
  python visualize_results.py
  python visualize_results.py --results-file results/experiment_results_main.json
  python visualize_results.py --results-file results/experiment_results.json --output-dir visualizations
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_logger import DataLogger
from aggregator import ResultAggregator
from visualizer import ResultVisualizer


def _pick_default_results_file() -> Path:
    candidates = [
        Path("results/experiment_results_self-and-oriented.json"),
        ##Path("results/experiment_results.json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Default to the main filename even if it doesn't exist (clear error later)
    return candidates[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate visualizations from a saved results JSON.")
    parser.add_argument(
        "--results-file",
        default=str(_pick_default_results_file()),
        help="Path to results JSON (default: auto-detect under results/)",
    )
    parser.add_argument(
        "--output-dir",
        default="visualizations",
        help="Directory to write plots (default: visualizations)",
    )

    args = parser.parse_args()

    results_path = Path(args.results_file)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    logger = DataLogger(str(results_path.parent))
    results = logger.load_results(results_path.name)

    aggregator = ResultAggregator(results)
    visualizer = ResultVisualizer(aggregator, output_dir=args.output_dir)
    viz_paths = visualizer.create_all_visualizations()

    print(f"\n✓ Created {len(viz_paths)} visualizations in: {Path(args.output_dir).resolve()}")
    for name, path in viz_paths.items():
        print(f"  - {name}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
