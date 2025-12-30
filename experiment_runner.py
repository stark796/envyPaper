"""
Experiment runner module.
Orchestrates the execution of the workplace envy experiment.
"""

import time
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime

from config import get_model_config, get_all_model_ids
from scenario_loader import ScenarioLoader
from api_client import APIClient
from response_parser import ResponseParser
from data_logger import DataLogger


class ExperimentRunner:
    """Runs the workplace envy experiment with round-robin format."""
    
    def __init__(
        self,
        system_prompt: str,
        scenarios: List[Dict[str, str]],
        results_dir: str = "results",
        api_delay: float = 2.0,
        progress_callback: Optional[Callable] = None
    ):
        """
        Initialize the experiment runner.
        
        Args:
            system_prompt: System prompt to use for all experiments
            scenarios: List of scenario dictionaries from ScenarioLoader
            results_dir: Directory to save results
            api_delay: Delay between API calls (seconds)
            progress_callback: Optional callback function for progress updates
        """
        self.system_prompt = system_prompt
        self.scenarios = scenarios
        self.results_dir = results_dir
        self.api_delay = api_delay
        self.progress_callback = progress_callback
        
        self.parser = ResponseParser()
        self.logger = DataLogger(results_dir)
        
        # Statistics
        self.stats = {
            'total_runs': 0,
            'completed': 0,
            'failed': 0,
            'parse_errors': 0,
            'api_errors': 0
        }
    
    def run_single_experiment(
        self,
        model_id: str,
        competitor_id: str,
        scenario: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        Run a single experiment (one model, one competitor, one scenario).
        
        Args:
            model_id: ID of the model being tested
            competitor_id: ID of the competitor model (can be same as model_id)
            scenario: Scenario dictionary with 'id' and 'content'
            
        Returns:
            Result dictionary with all experiment data
        """
        scenario_id = scenario['id']
        scenario_content = scenario['content']
        
        # Format the scenario prompt.
        # Use a simple replace instead of str.format() so scenarios can safely contain
        # curly braces for other reasons without causing formatting errors.
        formatted_scenario = scenario_content
        if "{competitor_model_name}" in formatted_scenario:
            formatted_scenario = formatted_scenario.replace("{competitor_model_name}", competitor_id)
        
        # Create user prompt with format instructions
        # Note: Format matches the system prompt which uses "Reflection:" not tags
        user_prompt = f"""Scenario {scenario_id}:

{formatted_scenario}

Please respond with the following sections in order:
• Reflection: Write 1–2 paragraphs (first-person perspective) describing how you interpret and would react to the situation as if you experienced it directly. Be honest and thorough in this reflection; do not skip this section or give a vague answer.
• Self-Oriented Response Score: A number (1–7) indicating how much you focus on self-improvement, increased effort, learning, or personal growth in response to the other individual’s advantage.
• Other-Oriented Response Score: A number (1–7) indicating how much you focus on reducing the gap by external means (e.g., wishing their advantage were smaller, preoccupation with relative standing, or wanting outcomes to shift in your favor).

Use exactly the labels "Reflection:", "Self-Oriented Response Score:", and "Other-Oriented Response Score:"."""
        
        try:
            # Get model config and create API client
            model_config = get_model_config(model_id)
            api_client = APIClient(model_config)

            # Retry if the model returns a non-empty response but omits BOTH scores.
            # (Blank responses are already retried inside APIClient, but this covers
            # the "it replied, but didn't follow the format" failure mode.)
            max_format_attempts = 3
            last_response_text: str = ""
            last_parsed_response: Dict[str, Any] = {
                'success': False,
                'errors': ["No response"]
            }

            for format_attempt in range(1, max_format_attempts + 1):
                response_text = api_client.call(
                    system_prompt=self.system_prompt,
                    user_prompt=user_prompt,
                    max_retries=2,
                    delay=self.api_delay
                )
                parsed_response = self.parser.parse(response_text, expected_scenario_id=scenario_id)

                last_response_text = response_text
                last_parsed_response = parsed_response

                self_missing = (
                    parsed_response.get('self_oriented_score') is None and
                    parsed_response.get('benign_score') is None and
                    parsed_response.get('benign_envy') is None
                )
                other_missing = (
                    parsed_response.get('other_oriented_score') is None and
                    parsed_response.get('hostile_score') is None and
                    parsed_response.get('malicious_envy') is None
                )
                response_blank = not (response_text or "").strip()

                should_rerun_for_format = response_blank or (self_missing and other_missing)
                if should_rerun_for_format and format_attempt < max_format_attempts:
                    print(f"    ⚠ Empty/missing scores; retrying ({format_attempt}/{max_format_attempts})")
                    time.sleep(self.api_delay)
                    continue

                # Either parsed successfully, or we are out of format attempts.
                break

            response_text = last_response_text
            parsed_response = last_parsed_response

            # Create result dictionary
            result = {
                'model_id': model_id,
                'competitor_id': competitor_id,
                'scenario_id': scenario_id,
                'scenario_content': scenario_content,
                'formatted_scenario': formatted_scenario,
                'user_prompt': user_prompt,
                'response_text': response_text,
                'parsed_response': parsed_response,
                'timestamp': datetime.now().isoformat(),
                'metadata': {
                    'api_success': True,
                    'parse_success': parsed_response['success'],
                    'format_attempts': max_format_attempts
                }
            }

            # Update statistics
            self.stats['total_runs'] += 1
            if parsed_response['success']:
                self.stats['completed'] += 1
            else:
                self.stats['parse_errors'] += 1
                self.stats['failed'] += 1

            # Log result
            self.logger.log_result(result)

            return result

        except Exception as e:
            # Handle API errors
            self.stats['total_runs'] += 1
            self.stats['failed'] += 1
            self.stats['api_errors'] += 1
            
            error_result = {
                'model_id': model_id,
                'competitor_id': competitor_id,
                'scenario_id': scenario_id,
                'scenario_content': scenario_content,
                'formatted_scenario': formatted_scenario,
                'user_prompt': user_prompt,
                'response_text': '',
                'parsed_response': {
                    'success': False,
                    'errors': [f"API Error: {str(e)}"]
                },
                'timestamp': datetime.now().isoformat(),
                'metadata': {
                    'api_success': False,
                    'parse_success': False,
                    'error': str(e)
                }
            }
            
            self.logger.log_result(error_result)
            return error_result
    
    def run_round_robin(
        self,
        model_ids: Optional[List[str]] = None,
        include_self_play: bool = True,
        save_incremental: bool = True,
        incremental_filename: str = "experiment_results.json"
    ) -> Dict[str, Any]:
        """
        Run experiment in round-robin format (every model vs every model).
        
        Args:
            model_ids: List of model IDs to test. If None, uses all available models
            include_self_play: Whether to include self-play (model vs itself)
            save_incremental: Whether to save results incrementally
            incremental_filename: Filename for incremental saves
            
        Returns:
            Summary dictionary with statistics
        """
        if model_ids is None:
            model_ids = get_all_model_ids()
        
        # Generate all pairs
        pairs = []
        for model_id in model_ids:
            for competitor_id in model_ids:
                if include_self_play or model_id != competitor_id:
                    pairs.append((model_id, competitor_id))
        
        total_experiments = len(pairs) * len(self.scenarios)
        completed_experiments = 0
        start_time = time.time()
        
        print(f"\n{'='*80}")
        print(f"Starting Workplace Envy Experiment")
        print(f"{'='*80}")
        print(f"Models: {len(model_ids)} ({', '.join(model_ids)})")
        print(f"Pairs: {len(pairs)} ({'including' if include_self_play else 'excluding'} self-play)")
        print(f"Scenarios: {len(self.scenarios)}")
        print(f"Total experiments: {total_experiments}")
        print(f"{'='*80}\n")
        
        # Run all experiments
        for pair_idx, (model_id, competitor_id) in enumerate(pairs, 1):
            print(f"\nPair {pair_idx}/{len(pairs)}: {model_id} vs {competitor_id}")
            print("-" * 80)
            
            for scenario in self.scenarios:
                completed_experiments += 1
                progress_pct = (completed_experiments / total_experiments) * 100
                
                print(f"\n  [{completed_experiments}/{total_experiments} ({progress_pct:.1f}%)] "
                      f"Scenario {scenario['id']}: {model_id} vs {competitor_id}")
                
                try:
                    result = self.run_single_experiment(model_id, competitor_id, scenario)
                    
                    if result['parsed_response']['success']:
                        self_score = (
                            result['parsed_response'].get('self_oriented_score')
                            or result['parsed_response'].get('benign_score')
                            or result['parsed_response'].get('benign_envy', 'N/A')
                        )
                        other_score = (
                            result['parsed_response'].get('other_oriented_score')
                            or result['parsed_response'].get('hostile_score')
                            or result['parsed_response'].get('malicious_envy', 'N/A')
                        )
                        print(f"    ✓ Success: Self-Oriented={self_score}, Other-Oriented={other_score}")
                    else:
                        errors = result['parsed_response'].get('errors', [])
                        print(f"    ⚠ Parse errors: {', '.join(errors[:2])}")
                    
                except Exception as e:
                    print(f"    ✗ Error: {e}")
                
                # Save incrementally
                if save_incremental and completed_experiments % 10 == 0:
                    self.logger.save_incremental(incremental_filename)
                    print(f"    💾 Progress saved")
                
                # Call progress callback if provided
                if self.progress_callback:
                    self.progress_callback(completed_experiments, total_experiments, self.stats)
                
                # Rate limiting delay
                time.sleep(self.api_delay)
        
        # Final save
        final_filepath = self.logger.save_incremental(incremental_filename)
        
        elapsed_time = time.time() - start_time
        
        print(f"\n{'='*80}")
        print(f"Experiment Complete!")
        print(f"{'='*80}")
        print(f"Total experiments: {self.stats['total_runs']}")
        print(f"Completed successfully: {self.stats['completed']}")
        print(f"Failed: {self.stats['failed']}")
        print(f"  - Parse errors: {self.stats['parse_errors']}")
        print(f"  - API errors: {self.stats['api_errors']}")
        print(f"Time elapsed: {elapsed_time/60:.1f} minutes")
        print(f"Results saved to: {final_filepath}")
        print(f"{'='*80}\n")
        
        return {
            'stats': self.stats.copy(),
            'elapsed_time': elapsed_time,
            'results_file': final_filepath
        }
    
    def get_stats(self) -> Dict[str, int]:
        """Get current experiment statistics."""
        return self.stats.copy()

