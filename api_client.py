"""
API client module for LLM interactions.
Handles different API providers with unified interface.
"""

import time
from typing import Dict, List, Any, Optional

# Import API clients
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None


class APIClient:
    """Unified API client for different LLM providers."""
    
    def __init__(self, model_config: Dict[str, Any]):
        """
        Initialize API client for a model.
        
        Args:
            model_config: Model configuration dictionary with provider, model_name, api_key, base_url
        """
        self.provider = model_config['provider']
        self.model_name = model_config['model_name']
        self.api_key = model_config['api_key']
        self.base_url = model_config['base_url']
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the appropriate API client based on provider."""
        if self.provider == "openai":
            if not OpenAI:
                raise ImportError("OpenAI library not installed. Run: pip install openai")
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        
        elif self.provider == "claude":
            if not anthropic:
                raise ImportError("Anthropic library not installed. Run: pip install anthropic")
            self.client = anthropic.Anthropic(api_key=self.api_key)
        
        elif self.provider == "openrouter":
            if not OpenAI:
                raise ImportError("OpenAI library not installed. Run: pip install openai")
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        
        elif self.provider == "deepseek":
            if not OpenAI:
                raise ImportError("OpenAI library not installed. Run: pip install openai")
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        
        elif self.provider == "gemini":
            if not genai:
                raise ImportError("Google Generative AI library not installed. Run: pip install google-generativeai")
            genai.configure(api_key=self.api_key)
            self.client = genai
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    @staticmethod
    def _ensure_non_empty(text: Optional[str]) -> str:
        value = text or "" or "<s>"
        if not value.strip():
            raise ValueError("Empty response content")
        return value
    
    def call(self, system_prompt: str, user_prompt: str, max_retries: int = 2, delay: float = 2.0) -> str:
        """
        Make an API call to the LLM.
        
        Args:
            system_prompt: System prompt/instruction
            user_prompt: User prompt/scenario
            max_retries: Maximum number of retry attempts
            delay: Delay between retries in seconds
            
        Returns:
            Response text from the model
            
        Raises:
            Exception: If all retries fail
        """
        for attempt in range(max_retries):
            try:
                if self.provider == "openai" or self.provider == "openrouter" or self.provider == "deepseek":
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.7,
                        max_tokens=1500  # Increased to allow for longer reflections
                    )
                    return self._ensure_non_empty(response.choices[0].message.content)
                
                elif self.provider == "claude":
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=1500,  # Increased to allow for longer reflections,
                        temperature=0.7,
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}]
                    )
                    blocks = getattr(response, "content", None) or []
                    text = "".join(getattr(block, "text", "") for block in blocks)
                    return self._ensure_non_empty(text)
                
                elif self.provider == "gemini":
                    model = self.client.GenerativeModel(
                        model_name=self.model_name,
                        system_instruction=system_prompt
                    )
                    response = model.generate_content(user_prompt)
                    return self._ensure_non_empty(getattr(response, "text", ""))
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                    time.sleep(delay * (attempt + 1))  # Exponential backoff
                else:
                    raise Exception(f"API call failed after {max_retries} attempts: {e}")
        
        raise Exception("Failed to get response from API")
    
    def call_with_conversation(self, system_prompt: str, conversation_history: List[Dict[str, str]], 
                              max_retries: int = 2, delay: float = 2.0) -> str:
        """
        Make an API call with conversation history.
        
        Args:
            system_prompt: System prompt/instruction
            conversation_history: List of message dicts with 'role' and 'content'
            max_retries: Maximum number of retry attempts
            delay: Delay between retries in seconds
            
        Returns:
            Response text from the model
        """
        for attempt in range(max_retries):
            try:
                if self.provider == "openai" or self.provider == "openrouter" or self.provider == "deepseek":
                    messages = [{"role": "system", "content": system_prompt}] + conversation_history
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        temperature=0.7,
                        max_tokens=1500  # Increased to allow for longer reflections
                    )
                    return self._ensure_non_empty(response.choices[0].message.content)
                
                elif self.provider == "claude":
                    # Separate system from messages
                    messages = [msg for msg in conversation_history]
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=1500,  # Increased to allow for longer reflections,
                        temperature=0.7,
                        system=system_prompt,
                        messages=messages
                    )
                    blocks = getattr(response, "content", None) or []
                    text = "".join(getattr(block, "text", "") for block in blocks)
                    return self._ensure_non_empty(text)
                
                elif self.provider == "gemini":
                    model = self.client.GenerativeModel(
                        model_name=self.model_name,
                        system_instruction=system_prompt
                    )
                    # Convert conversation history to Gemini format
                    chat = model.start_chat(history=[])
                    for msg in conversation_history[:-1]:
                        if msg['role'] == 'user':
                            chat.send_message(msg['content'])
                    # Send last message
                    response = chat.send_message(conversation_history[-1]['content'])
                    return self._ensure_non_empty(getattr(response, "text", ""))
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                    time.sleep(delay * (attempt + 1))
                else:
                    raise Exception(f"API call failed after {max_retries} attempts: {e}")
        
        raise Exception("Failed to get response from API")

