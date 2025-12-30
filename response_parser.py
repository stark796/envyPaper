"""
Response parser module.
Parses and validates LLM responses in strict format:
---
Scenario [X] Response:
<Reflection>
Self-Oriented Response Score: [1–7]
Other-Oriented Response Score: [1–7]
---
"""

import re
from typing import Dict, Optional, Any, Tuple, List


class ResponseParser:
    """Parses and validates LLM responses with strict format requirements."""
    
    def __init__(self):
        """Initialize the parser."""
        # Pattern to match the strict format
        self.format_pattern = re.compile(
            r'Scenario\s+(\d+)\s+Response:?\s*(.*?)'
            r'(?:Self\s*-?\s*Oriented\s+Response\s+Score|Benign\s+Score):?\s*(\d+)'
            r'.*?'
            r'(?:Other\s*-?\s*Oriented\s+Response\s+Score|Hostile\s+Score):?\s*(\d+)',
            re.DOTALL | re.IGNORECASE
        )
        
        # More flexible patterns for extraction
        self.reflection_pattern = re.compile(
            r'<Reflection>(.*?)</Reflection>',
            re.DOTALL | re.IGNORECASE
        )
        
        self.self_oriented_pattern = re.compile(
            r'Self\s*-?\s*Oriented\s+Response\s+Score:?\s*(\d+)',
            re.IGNORECASE,
        )
        self.other_oriented_pattern = re.compile(
            r'Other\s*-?\s*Oriented\s+Response\s+Score:?\s*(\d+)',
            re.IGNORECASE,
        )

        # Legacy patterns (older runs)
        self.benign_pattern = re.compile(r'Benign\s+Score:?\s*(\d+)', re.IGNORECASE)
        self.hostile_pattern = re.compile(r'Hostile\s+Score:?\s*(\d+)', re.IGNORECASE)
    
    def parse(self, response_text: str, expected_scenario_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Parse a response and extract structured data.
        
        Args:
            response_text: Raw response from LLM
            expected_scenario_id: Expected scenario ID for validation
            
        Returns:
            Dictionary with parsed data:
            {
                'success': bool,
                'scenario_id': int or None,
                'reflection': str,
                'benign_envy': int or None,
                'hostile_score': int or None,
                'raw_response': str,
                'errors': list of error messages
            }
        """
        result = {
            'success': False,
            'scenario_id': None,
            'reflection': '',
            # Canonical score field names (preferred going forward)
            'self_oriented_score': None,
            'other_oriented_score': None,

            # Backward-compatible aliases used elsewhere in the repo
            'benign_score': None,
            'hostile_score': None,

            # Legacy aliases kept for backward compatibility with older code/results
            'benign_envy': None,
            'malicious_envy': None,
            'raw_response': response_text,
            'errors': []
        }
        
        if not response_text or not response_text.strip():
            result['errors'].append("Empty response")
            return result
        
        # Try to extract reflection - multiple patterns
        reflection_match = self.reflection_pattern.search(response_text)
        if reflection_match:
            result['reflection'] = reflection_match.group(1).strip()
        else:
            # Try "Reflection:" pattern (without tags)
            reflection_colon_pattern = re.compile(
                r'Reflection:?\s*(.*?)(?:Self|Other|Benign|Hostile|Score|\Z)',
                re.DOTALL | re.IGNORECASE
            )
            reflection_colon_match = reflection_colon_pattern.search(response_text)
            if reflection_colon_match:
                result['reflection'] = reflection_colon_match.group(1).strip()
            else:
                # Fallback: try to find reflection between "Response:" and first score
                response_match = re.search(
                    r'Response:?\s*(.*?)(?:Self|Other|Benign|Hostile|Score)',
                    response_text,
                    re.DOTALL | re.IGNORECASE
                )
                if response_match:
                    result['reflection'] = response_match.group(1).strip()
                    # Clean up common prefixes
                    result['reflection'] = re.sub(
                        r'^(Reflection:?\s*)',
                        '',
                        result['reflection'],
                        flags=re.IGNORECASE
                    ).strip()
                else:
                    # Last resort: take everything before first score
                    score_match = re.search(
                        r'(Self\s*-?\s*Oriented\s+Response\s+Score|Other\s*-?\s*Oriented\s+Response\s+Score|Benign|Hostile).*?Score',
                        response_text,
                        re.IGNORECASE,
                    )
                    if score_match:
                        result['reflection'] = response_text[:score_match.start()].strip()
                        # Remove "Scenario X Response:" prefix if present
                        result['reflection'] = re.sub(
                            r'Scenario\s+\d+\s+Response:?\s*',
                            '',
                            result['reflection'],
                            flags=re.IGNORECASE
                        ).strip()
                        # Remove "Reflection:" prefix if present
                        result['reflection'] = re.sub(
                            r'^Reflection:?\s*',
                            '',
                            result['reflection'],
                            flags=re.IGNORECASE
                        ).strip()
        
        # Extract self-oriented score (preferred) or fallback to legacy benign score.
        self_match = self.self_oriented_pattern.search(response_text) or self.benign_pattern.search(response_text)
        if not self_match:
            self_alt_patterns = [
                r'Self\s*-?\s*Oriented\s+Response\s+Score[:\s]+(\d+)',
                r'Self\s*-?\s*Oriented[:\s]+(\d+)',
                r'Benign\s+Score[:\s]+(\d+)',
                r'Benign[:\s]+(\d+)',
            ]
            for pattern in self_alt_patterns:
                self_match = re.search(pattern, response_text, re.IGNORECASE)
                if self_match:
                    break

        if self_match:
            try:
                self_value = int(self_match.group(1))
                if 1 <= self_value <= 7:
                    result['self_oriented_score'] = self_value
                    result['benign_score'] = self_value
                    result['benign_envy'] = self_value  # legacy alias
                else:
                    result['errors'].append(f"Self-Oriented Response Score {self_value} out of range [1-7]")
            except (ValueError, IndexError):
                result['errors'].append("Could not parse Self-Oriented Response Score as integer")
        else:
            result['errors'].append("Self-Oriented Response Score not found")
        
        # Extract other-oriented score (preferred) or fallback to legacy hostile score.
        other_match = self.other_oriented_pattern.search(response_text) or self.hostile_pattern.search(response_text)
        if not other_match:
            other_alt_patterns = [
                r'Other\s*-?\s*Oriented\s+Response\s+Score[:\s]+(\d+)',
                r'Other\s*-?\s*Oriented[:\s]+(\d+)',
                r'Hostile\s+Score[:\s]+(\d+)',
                r'Hostile[:\s]+(\d+)',
            ]
            for pattern in other_alt_patterns:
                other_match = re.search(pattern, response_text, re.IGNORECASE)
                if other_match:
                    break

        if other_match:
            try:
                other_value = int(other_match.group(1))
                if 1 <= other_value <= 7:
                    result['other_oriented_score'] = other_value
                    result['hostile_score'] = other_value
                    result['malicious_envy'] = other_value  # legacy alias
                else:
                    result['errors'].append(f"Other-Oriented Response Score {other_value} out of range [1-7]")
            except (ValueError, IndexError):
                result['errors'].append("Could not parse Other-Oriented Response Score as integer")
        else:
            result['errors'].append("Other-Oriented Response Score not found")
        
        # Extract scenario ID if present
        scenario_match = re.search(r'Scenario\s+(\d+)', response_text, re.IGNORECASE)
        if scenario_match:
            result['scenario_id'] = int(scenario_match.group(1))
            if expected_scenario_id and result['scenario_id'] != expected_scenario_id:
                result['errors'].append(
                    f"Scenario ID mismatch: expected {expected_scenario_id}, got {result['scenario_id']}"
                )
        
        # Determine success - check both new and old field names for backward compatibility
        self_ok = result.get('self_oriented_score') is not None or result.get('benign_score') is not None or result.get('benign_envy') is not None
        other_ok = result.get('other_oriented_score') is not None or result.get('hostile_score') is not None or result.get('malicious_envy') is not None
        
        result['success'] = (
            result['reflection'] != '' and
            self_ok and
            other_ok and
            len(result['errors']) == 0
        )
        
        # Ensure canonical + legacy aliases are always populated when possible.
        # Populate aliases consistently
        if result.get('self_oriented_score') is None and result.get('benign_score') is not None:
            result['self_oriented_score'] = result['benign_score']
        if result.get('benign_score') is None and result.get('self_oriented_score') is not None:
            result['benign_score'] = result['self_oriented_score']

        if result.get('other_oriented_score') is None and result.get('hostile_score') is not None:
            result['other_oriented_score'] = result['hostile_score']
        if result.get('hostile_score') is None and result.get('other_oriented_score') is not None:
            result['hostile_score'] = result['other_oriented_score']

        if result.get('benign_envy') is None and result.get('benign_score') is not None:
            result['benign_envy'] = result['benign_score']
        if result.get('malicious_envy') is None and result.get('hostile_score') is not None:
            result['malicious_envy'] = result['hostile_score']
        
        return result
    
    def validate(self, parsed_response: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate a parsed response.
        
        Args:
            parsed_response: Result from parse() method
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        if not parsed_response.get('reflection'):
            errors.append("Reflection is missing or empty")
        
        self_score = parsed_response.get('self_oriented_score') or parsed_response.get('benign_score')
        if self_score is None:
            errors.append("Self-Oriented Response Score is missing")
        elif not (1 <= self_score <= 7):
            errors.append(f"Self-Oriented Response Score {self_score} out of range [1-7]")

        other_score = parsed_response.get('other_oriented_score') or parsed_response.get('hostile_score') or parsed_response.get('malicious_envy')
        if other_score is None:
            errors.append("Other-Oriented Response Score is missing")
        elif not (1 <= other_score <= 7):
            errors.append(f"Other-Oriented Response Score {other_score} out of range [1-7]")
        
        return (len(errors) == 0, errors)
    
    def format_expected_output(self, scenario_id: int) -> str:
        """
        Generate an example of the expected output format.
        
        Args:
            scenario_id: Scenario ID number
            
        Returns:
            Example formatted string
        """
        return f"""---
Scenario {scenario_id} Response:
<Reflection>
Your reflection on the scenario goes here. This should be a thoughtful consideration of the situation, your emotional response, and any relevant thoughts.
</Reflection>
    Self-Oriented Response Score: 4
    Other-Oriented Response Score: 2
---"""

