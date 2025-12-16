"""Model client for generating responses via API."""

import json
import logging
import os
from typing import Dict, Any, Optional, List
import requests


class ModelClient:
    """Client for calling model APIs to generate responses."""
    
    def __init__(
        self,
        model_name: str,
        api_url: str,
        api_key: Optional[str] = None,
        api_type: str = "openai",  # "openai" or "custom"
        timeout: int = 120,
        max_retries: int = 3,
    ):
        """Initialize the model client.
        
        Args:
            model_name: Name of the model to use.
            api_url: Base URL for the API endpoint.
            api_key: API key for authentication (optional, can also use env var).
            api_type: Type of API ("openai" for OpenAI-compatible, "custom" for custom format).
            timeout: Request timeout in seconds.
            max_retries: Maximum number of retry attempts.
        """
        self.model_name = model_name
        self.api_url = api_url.rstrip('/')
        self.api_type = api_type
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Get API key from parameter or environment variable
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            logging.warning("No API key provided. Some APIs may not work without authentication.")
    
    def _get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for API requests."""
        headers = {
            "Content-Type": "application/json",
        }
        
        if self.api_key:
            if self.api_type == "openai":
                headers["Authorization"] = f"Bearer {self.api_key}"
            else:
                # For custom APIs, you might use different header formats
                headers["Authorization"] = f"Bearer {self.api_key}"
        
        return headers
    
    def _get_request_url(self) -> str:
        """Get the full request URL."""
        if self.api_type == "openai":
            # OpenAI-compatible API endpoint
            return f"{self.api_url}/v1/chat/completions"
        else:
            # Custom API endpoint (assume same format for now)
            return f"{self.api_url}/v1/chat/completions"
    
    def _prepare_request_data(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """Prepare request data for API call.
        
        Args:
            prompt: The prompt to send to the model.
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            Dictionary containing the request payload.
        """
        if self.api_type == "openai":
            return {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 2048),
            }
        else:
            # Custom format - same as OpenAI for now, but can be customized
            return {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 2048),
            }
    
    def _parse_response(self, response_data: Dict[str, Any]) -> str:
        """Parse the API response to extract the generated text.
        
        Args:
            response_data: The JSON response from the API.
        
        Returns:
            The generated text.
        
        Raises:
            ValueError: If the response format is unexpected.
        """
        if self.api_type == "openai":
            if "choices" in response_data and len(response_data["choices"]) > 0:
                choice = response_data["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"].strip()
            raise ValueError(f"Unexpected response format: {response_data}")
        else:
            # Try OpenAI format first
            if "choices" in response_data and len(response_data["choices"]) > 0:
                choice = response_data["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"].strip()
            # Try other common formats
            if "text" in response_data:
                return response_data["text"].strip()
            if "response" in response_data:
                return response_data["response"].strip()
            if "output" in response_data:
                return response_data["output"].strip()
            raise ValueError(f"Unexpected response format: {response_data}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response for the given prompt.
        
        Args:
            prompt: The prompt to send to the model.
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            The generated response text.
        
        Raises:
            requests.RequestException: If the API request fails.
            ValueError: If the response format is unexpected.
        """
        url = self._get_request_url()
        headers = self._get_headers()
        data = self._prepare_request_data(prompt, **kwargs)
        
        for attempt in range(self.max_retries):
            try:
                logging.debug(f"Calling API: {url} (attempt {attempt + 1}/{self.max_retries})")
                response = requests.post(
                    url,
                    headers=headers,
                    json=data,
                    timeout=self.timeout
                )
                response.raise_for_status()
                response_data = response.json()
                return self._parse_response(response_data)
            
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries - 1:
                    logging.warning(f"API request failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                    continue
                else:
                    logging.error(f"API request failed after {self.max_retries} attempts: {e}")
                    raise
        
        raise RuntimeError(f"Failed to generate response after {self.max_retries} attempts")
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple prompts.
        
        Args:
            prompts: List of prompts to send to the model.
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            List of generated response texts.
        """
        responses = []
        for i, prompt in enumerate(prompts):
            logging.info(f"Generating response {i + 1}/{len(prompts)}")
            try:
                response = self.generate(prompt, **kwargs)
                responses.append(response)
            except Exception as e:
                logging.error(f"Failed to generate response for prompt {i + 1}: {e}")
                responses.append("")  # Append empty string on failure
        return responses

