"""
Scenario loader module.
Loads scenarios from files with flexible format support.
"""

import os
import re
from typing import List, Dict, Optional
from pathlib import Path


class ScenarioLoader:
    """Loads and manages scenarios from files."""
    
    def __init__(self, scenarios_dir: str = "scenarios"):
        """
        Initialize the scenario loader.
        
        Args:
            scenarios_dir: Directory containing scenario files
        """
        self.scenarios_dir = Path(scenarios_dir)
        self.scenarios_dir.mkdir(exist_ok=True)
        self._scenarios: List[Dict[str, str]] = []
    
    def load_from_directory(self, pattern: str = "scenario_*.txt") -> List[Dict[str, str]]:
        """
        Load scenarios from directory matching pattern.
        Each file should contain one scenario, numbered in filename.
        
        Expected format:
        - Filename: scenario_01.txt, scenario_02.txt, etc.
        - Content: Plain text scenario description
        
        Args:
            pattern: Glob pattern to match scenario files
            
        Returns:
            List of scenario dictionaries with 'id' and 'content' keys
        """
        scenarios = []
        scenario_files = sorted(self.scenarios_dir.glob(pattern))
        
        for file_path in scenario_files:
            scenario_id = self._extract_scenario_id(file_path.name)
            if scenario_id is None:
                # Try to extract number from filename
                match = re.search(r'(\d+)', file_path.name)
                if match:
                    scenario_id = int(match.group(1))
                else:
                    print(f"Warning: Could not extract scenario ID from {file_path.name}, skipping")
                    continue
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    scenarios.append({
                        'id': scenario_id,
                        'content': content,
                        'filename': file_path.name
                    })
            except Exception as e:
                print(f"Error loading scenario from {file_path}: {e}")
        
        self._scenarios = sorted(scenarios, key=lambda x: x['id'])
        return self._scenarios
    
    def load_from_single_file(self, filepath: str, separator: str = "---") -> List[Dict[str, str]]:
        """
        Load multiple scenarios from a single file, separated by a delimiter.
        
        Expected format:
        Scenario 1 content...
        ---
        Scenario 2 content...
        ---
        Scenario 3 content...
        
        Args:
            filepath: Path to the scenario file
            separator: Separator between scenarios
            
        Returns:
            List of scenario dictionaries
        """
        scenarios = []
        file_path = Path(filepath)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Scenario file not found: {filepath}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                parts = content.split(separator)
                
                for idx, part in enumerate(parts, 1):
                    scenario_content = part.strip()
                    if scenario_content:  # Skip empty parts
                        scenarios.append({
                            'id': idx,
                            'content': scenario_content,
                            'filename': file_path.name
                        })
        except Exception as e:
            raise IOError(f"Error loading scenarios from {filepath}: {e}")
        
        self._scenarios = scenarios
        return self._scenarios
    
    def load_from_markdown_file(self, filepath: str) -> List[Dict[str, str]]:
        """
        Load scenarios from a markdown file with numbered headers.
        
        Expected format:
        # Scenario 1
        Scenario content...
        
        # Scenario 2
        Scenario content...
        
        Args:
            filepath: Path to the markdown file
            
        Returns:
            List of scenario dictionaries
        """
        scenarios = []
        file_path = Path(filepath)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Scenario file not found: {filepath}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                # Match markdown headers like "# Scenario 1" or "## Scenario 1"
                pattern = r'^#+\s*Scenario\s+(\d+)\s*$'
                matches = list(re.finditer(pattern, content, re.MULTILINE))
                
                for i, match in enumerate(matches):
                    scenario_id = int(match.group(1))
                    start_pos = match.end()
                    end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(content)
                    scenario_content = content[start_pos:end_pos].strip()
                    
                    if scenario_content:
                        scenarios.append({
                            'id': scenario_id,
                            'content': scenario_content,
                            'filename': file_path.name
                        })
        except Exception as e:
            raise IOError(f"Error loading scenarios from markdown file {filepath}: {e}")
        
        self._scenarios = scenarios
        return self._scenarios
    
    def get_scenarios(self) -> List[Dict[str, str]]:
        """Get loaded scenarios."""
        return self._scenarios.copy()
    
    def get_scenario_by_id(self, scenario_id: int) -> Optional[Dict[str, str]]:
        """Get a specific scenario by ID."""
        for scenario in self._scenarios:
            if scenario['id'] == scenario_id:
                return scenario
        return None
    
    def _extract_scenario_id(self, filename: str) -> Optional[int]:
        """Extract scenario ID from filename."""
        # Try pattern: scenario_01.txt, scenario_1.txt
        match = re.search(r'scenario[_\s]*(\d+)', filename, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None
    
    def count(self) -> int:
        """Get the number of loaded scenarios."""
        return len(self._scenarios)

