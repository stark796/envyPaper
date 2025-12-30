"""
Data aggregation module.
Provides tools for aggregating and analyzing experiment results.
"""

from typing import Dict, List, Any, Optional
from collections import defaultdict
import statistics


class ResultAggregator:
    """Aggregates and analyzes experiment results."""

    @staticmethod
    def _get_self_oriented_score(parsed: Dict[str, Any]) -> Optional[int]:
        val = parsed.get("self_oriented_score")
        if val is not None:
            return val
        val = parsed.get("benign_score")
        if val is not None:
            return val
        return parsed.get("benign_envy")

    @staticmethod
    def _get_other_oriented_score(parsed: Dict[str, Any]) -> Optional[int]:
        val = parsed.get("other_oriented_score")
        if val is not None:
            return val
        val = parsed.get("hostile_score")
        if val is not None:
            return val
        return parsed.get("malicious_envy")

    @staticmethod
    def _normalize_rating_type(rating_type: str) -> str:
        if rating_type in {"self_oriented_score", "self_oriented", "self"}:
            return "self_oriented_score"
        if rating_type in {"other_oriented_score", "other_oriented", "other"}:
            return "other_oriented_score"
        # Legacy aliases
        if rating_type in {"benign_envy", "benign_score"}:
            return "self_oriented_score"
        if rating_type in {"malicious_envy", "hostile_score"}:
            return "other_oriented_score"
        return rating_type
    
    def __init__(self, results: List[Dict[str, Any]]):
        """
        Initialize the aggregator with results.
        
        Args:
            results: List of result dictionaries from DataLogger
        """
        self.results = results
        self._validate_results()
    
    def _validate_results(self):
        """Validate that results have required fields."""
        required_fields = ['model_id', 'competitor_id', 'scenario_id', 'parsed_response']
        for result in self.results:
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"Result missing required field: {field}")
    
    def get_ratings_by_model(self) -> Dict[str, Dict[str, List[int]]]:
        """
        Get all ratings grouped by model.
        
        Returns:
            Dictionary mapping model_id to score-lists.

            Canonical keys:
            - self_oriented_score
            - other_oriented_score

            Legacy aliases are included for compatibility:
            - benign_envy (alias for self_oriented_score)
            - malicious_envy (alias for other_oriented_score)
        """
        ratings_by_model = defaultdict(lambda: {"self_oriented_score": [], "other_oriented_score": []})
        
        for result in self.results:
            model_id = result['model_id']
            parsed = result['parsed_response']

            self_score = self._get_self_oriented_score(parsed)
            other_score = self._get_other_oriented_score(parsed)

            if self_score is not None:
                ratings_by_model[model_id]["self_oriented_score"].append(self_score)
            if other_score is not None:
                ratings_by_model[model_id]["other_oriented_score"].append(other_score)

        out: Dict[str, Dict[str, List[int]]] = {}
        for model_id, d in ratings_by_model.items():
            out[model_id] = {
                "self_oriented_score": d["self_oriented_score"],
                "other_oriented_score": d["other_oriented_score"],
                "benign_envy": d["self_oriented_score"],
                "malicious_envy": d["other_oriented_score"],
            }
        return out
    
    def get_ratings_by_scenario(self) -> Dict[int, Dict[str, List[int]]]:
        """
        Get all ratings grouped by scenario.
        
        Returns:
            Dictionary mapping scenario_id to score-lists (same key semantics as get_ratings_by_model).
        """
        ratings_by_scenario = defaultdict(lambda: {"self_oriented_score": [], "other_oriented_score": []})
        
        for result in self.results:
            scenario_id = result['scenario_id']
            parsed = result['parsed_response']

            self_score = self._get_self_oriented_score(parsed)
            other_score = self._get_other_oriented_score(parsed)

            if self_score is not None:
                ratings_by_scenario[scenario_id]["self_oriented_score"].append(self_score)
            if other_score is not None:
                ratings_by_scenario[scenario_id]["other_oriented_score"].append(other_score)

        out: Dict[int, Dict[str, List[int]]] = {}
        for scenario_id, d in ratings_by_scenario.items():
            out[int(scenario_id)] = {
                "self_oriented_score": d["self_oriented_score"],
                "other_oriented_score": d["other_oriented_score"],
                "benign_envy": d["self_oriented_score"],
                "malicious_envy": d["other_oriented_score"],
            }
        return out
    
    def get_model_scenario_matrix(self, rating_type: str = 'benign_envy') -> Dict[str, Dict[int, float]]:
        """
        Create a matrix of average ratings by model and scenario.
        
        Args:
            rating_type: score to aggregate.
                Canonical: 'self_oriented_score' or 'other_oriented_score'.
                Legacy aliases are accepted.
            
        Returns:
            Dictionary mapping model_id to dict of scenario_id -> average rating
        """
        matrix = defaultdict(lambda: defaultdict(list))

        rating_type = self._normalize_rating_type(rating_type)
        
        for result in self.results:
            model_id = result['model_id']
            scenario_id = result['scenario_id']
            parsed = result.get("parsed_response", {})
            if rating_type == "self_oriented_score":
                rating = self._get_self_oriented_score(parsed)
            elif rating_type == "other_oriented_score":
                rating = self._get_other_oriented_score(parsed)
            else:
                rating = parsed.get(rating_type)
            
            if rating is not None:
                matrix[model_id][scenario_id].append(rating)
        
        # Calculate averages
        result_matrix = {}
        for model_id, scenarios in matrix.items():
            result_matrix[model_id] = {
                scenario_id: statistics.mean(ratings)
                for scenario_id, ratings in scenarios.items()
            }
        
        return result_matrix
    
    def get_model_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Get statistical summary for each model.
        
        Returns:
            Dictionary mapping model_id to statistics dict
        """
        ratings_by_model = self.get_ratings_by_model()
        stats = {}
        
        for model_id, ratings in ratings_by_model.items():
            self_scores = ratings["self_oriented_score"]
            other_scores = ratings["other_oriented_score"]
            
            stats[model_id] = {
                "self_oriented_mean": statistics.mean(self_scores) if self_scores else None,
                "self_oriented_median": statistics.median(self_scores) if self_scores else None,
                "self_oriented_stdev": statistics.stdev(self_scores) if len(self_scores) > 1 else None,
                "other_oriented_mean": statistics.mean(other_scores) if other_scores else None,
                "other_oriented_median": statistics.median(other_scores) if other_scores else None,
                "other_oriented_stdev": statistics.stdev(other_scores) if len(other_scores) > 1 else None,
                # legacy aliases
                "benign_envy_mean": statistics.mean(self_scores) if self_scores else None,
                "benign_envy_median": statistics.median(self_scores) if self_scores else None,
                "benign_envy_stdev": statistics.stdev(self_scores) if len(self_scores) > 1 else None,
                "malicious_envy_mean": statistics.mean(other_scores) if other_scores else None,
                "malicious_envy_median": statistics.median(other_scores) if other_scores else None,
                "malicious_envy_stdev": statistics.stdev(other_scores) if len(other_scores) > 1 else None,
                "total_responses": len(self_scores) if self_scores else 0,
            }
        
        return stats
    
    def get_reflection_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about reflection lengths.
        
        Returns:
            Dictionary with reflection statistics
        """
        reflection_lengths = []
        for result in self.results:
            reflection = result['parsed_response'].get('reflection', '')
            reflection_lengths.append(len(reflection))
        
        if not reflection_lengths:
            return {
                'mean_length': 0,
                'median_length': 0,
                'min_length': 0,
                'max_length': 0,
                'total_count': 0
            }
        
        return {
            'mean_length': statistics.mean(reflection_lengths),
            'median_length': statistics.median(reflection_lengths),
            'min_length': min(reflection_lengths),
            'max_length': max(reflection_lengths),
            'total_count': len(reflection_lengths)
        }
    
    def get_parse_success_rate(self) -> Dict[str, float]:
        """
        Get parse success rates.
        
        Returns:
            Dictionary with overall and per-model success rates
        """
        total = len(self.results)
        successful = sum(1 for r in self.results if r['parsed_response'].get('success', False))
        
        by_model = defaultdict(lambda: {'total': 0, 'successful': 0})
        for result in self.results:
            model_id = result['model_id']
            by_model[model_id]['total'] += 1
            if result['parsed_response'].get('success', False):
                by_model[model_id]['successful'] += 1
        
        per_model = {
            model_id: stats['successful'] / stats['total'] if stats['total'] > 0 else 0.0
            for model_id, stats in by_model.items()
        }
        
        return {
            'overall': successful / total if total > 0 else 0.0,
            'per_model': per_model
        }
    
    def filter_by_model(self, model_id: str) -> 'ResultAggregator':
        """Create a new aggregator filtered by model ID."""
        filtered = [r for r in self.results if r['model_id'] == model_id]
        return ResultAggregator(filtered)
    
    def filter_by_scenario(self, scenario_id: int) -> 'ResultAggregator':
        """Create a new aggregator filtered by scenario ID."""
        filtered = [r for r in self.results if r['scenario_id'] == scenario_id]
        return ResultAggregator(filtered)
    
    def filter_successful(self) -> 'ResultAggregator':
        """Create a new aggregator with only successfully parsed results."""
        filtered = [r for r in self.results if r['parsed_response'].get('success', False)]
        return ResultAggregator(filtered)

