"""
Data logging module.
Handles saving experiment results with structured format.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path


class DataLogger:
    """Handles logging and storage of experiment results."""
    
    def __init__(self, results_dir: str = "results"):
        """
        Initialize the data logger.
        
        Args:
            results_dir: Directory to save results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.results: List[Dict[str, Any]] = []
    
    def log_result(self, result: Dict[str, Any]):
        """
        Log a single experiment result.
        
        Args:
            result: Dictionary containing:
                - model_id: str
                - competitor_id: str (can be same as model_id for self-play)
                - scenario_id: int
                - scenario_content: str
                - response_text: str
                - parsed_response: Dict from ResponseParser
                - timestamp: str
                - metadata: Dict (optional)
        """
        # Ensure required fields
        required_fields = ['model_id', 'competitor_id', 'scenario_id', 'response_text', 'parsed_response']
        for field in required_fields:
            if field not in result:
                raise ValueError(f"Missing required field in result: {field}")
        
        # Add timestamp if not present
        if 'timestamp' not in result:
            result['timestamp'] = datetime.now().isoformat()
        
        self.results.append(result.copy())
    
    def save_results(self, filename: Optional[str] = None, pretty: bool = True) -> str:
        """
        Save all logged results to a JSON file.
        
        Args:
            filename: Optional filename. If not provided, generates timestamped filename
            pretty: Whether to format JSON with indentation
            
        Returns:
            Path to saved file
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"experiment_results_{timestamp}.json"
        
        filepath = self.results_dir / filename
        
        output = {
            'experiment_type': 'workplace_envy',
            'timestamp': datetime.now().isoformat(),
            'total_results': len(self.results),
            'results': self.results
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if pretty:
                json.dump(output, f, indent=2, ensure_ascii=False)
            else:
                json.dump(output, f, ensure_ascii=False)
        
        return str(filepath)
    
    def save_incremental(self, filename: str = "experiment_results_main.json", pretty: bool = True) -> str:
        """
        Save results incrementally (appends to existing file if it exists).
        Useful for long-running experiments.
        
        Args:
            filename: Filename to save/append to
            pretty: Whether to format JSON with indentation
            
        Returns:
            Path to saved file
        """
        filepath = self.results_dir / filename
        
        # Load existing results if file exists
        existing_results = []
        if filepath.exists():
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    existing_results = data.get('results', [])
            except Exception as e:
                print(f"Warning: Could not load existing results from {filepath}: {e}")
        
        # Merge with new results (avoid duplicates by checking timestamp/model/scenario combination)
        existing_keys = {
            (r.get('model_id'), r.get('competitor_id'), r.get('scenario_id'), r.get('timestamp'))
            for r in existing_results
        }
        
        new_results = [
            r for r in self.results
            if (r.get('model_id'), r.get('competitor_id'), r.get('scenario_id'), r.get('timestamp'))
            not in existing_keys
        ]
        
        all_results = existing_results + new_results
        
        output = {
            'experiment_type': 'workplace_envy',
            'timestamp': datetime.now().isoformat(),
            'total_results': len(all_results),
            'results': all_results
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if pretty:
                json.dump(output, f, indent=2, ensure_ascii=False)
            else:
                json.dump(output, f, ensure_ascii=False)
        
        return str(filepath)
    
    def load_results(self, filename: str) -> List[Dict[str, Any]]:
        """
        Load results from a JSON file.
        
        Args:
            filename: Filename to load
            
        Returns:
            List of result dictionaries
        """
        filepath = self.results_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Results file not found: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('results', [])
    
    def get_results(self) -> List[Dict[str, Any]]:
        """Get all currently logged results."""
        return self.results.copy()
    
    def clear_results(self):
        """Clear all logged results."""
        self.results = []
    
    def export_to_csv(self, filename: Optional[str] = None) -> str:
        """
        Export results to CSV format for easy analysis.
        
        Args:
            filename: Optional filename. If not provided, generates timestamped filename
            
        Returns:
            Path to saved CSV file
        """
        import csv
        
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"experiment_results_{timestamp}.csv"
        
        filepath = self.results_dir / filename
        
        if not self.results:
            raise ValueError("No results to export")
        
        # Define CSV columns
        fieldnames = [
            'model_id', 'competitor_id', 'scenario_id',
            'self_oriented_score', 'other_oriented_score',
            'reflection_length', 'parse_success',
            'timestamp'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in self.results:
                parsed = result.get('parsed_response', {})
                row = {
                    'model_id': result.get('model_id'),
                    'competitor_id': result.get('competitor_id'),
                    'scenario_id': result.get('scenario_id'),
                    'self_oriented_score': (
                        parsed.get('self_oriented_score')
                        if parsed.get('self_oriented_score') is not None
                        else parsed.get('benign_score')
                        if parsed.get('benign_score') is not None
                        else parsed.get('benign_envy')
                    ),
                    'other_oriented_score': (
                        parsed.get('other_oriented_score')
                        if parsed.get('other_oriented_score') is not None
                        else parsed.get('hostile_score')
                        if parsed.get('hostile_score') is not None
                        else parsed.get('malicious_envy')
                    ),
                    'reflection_length': len(parsed.get('reflection', '')),
                    'parse_success': parsed.get('success', False),
                    'timestamp': result.get('timestamp')
                }
                writer.writerow(row)
        
        return str(filepath)

