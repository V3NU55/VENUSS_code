"""
Hugging Face Interface for Vision-Language Models
Supports: DeepSeek-VL, LLaVA-1.5, NeXT, IDEFICS models via Hugging Face API
"""

import os
import time
import base64
import io
from typing import Dict, Any, List, Optional
from PIL import Image
import requests
from .base import BaseLLMInterface, EvaluationResponse


class HuggingFaceInterface(BaseLLMInterface):
    """Interface for Hugging Face Inference API"""
    
    def __init__(self, config):
        self.config = config
        self.api_url = f"https://api-inference.huggingface.co/models/{config.model_id}"
        self.headers = {
            "Authorization": f"Bearer {os.getenv(config.api_key_env)}",
            "Content-Type": "application/json"
        }
        self._setup_client()
    
    def _setup_client(self):
        """Setup Hugging Face client"""
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise ValueError(f"Hugging Face API key not found: {self.config.api_key_env}")
        
        # Test connection
        response = requests.get(
            f"https://api-inference.huggingface.co/models/{self.config.model_id}",
            headers={"Authorization": f"Bearer {api_key}"}
        )
        
        if response.status_code != 200:
            raise ValueError(f"Failed to connect to Hugging Face API: {response.status_code}")
    
    def evaluate_image(self, image_path: str, system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """
        Evaluate a single image using Hugging Face Inference API
        
        Args:
            image_path: Path to the image file
            system_prompt: System prompt for the model
            user_prompt: User prompt describing the task
        
        Returns:
            EvaluationResponse with parsed answers or error information
        """
        try:
            # Encode image to base64
            image_b64 = self.encode_image(image_path, max_size=max_size or (1024, 1024))
            
            # Combine prompts
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            # Prepare payload based on model type
            payload = self._prepare_payload(image_b64, full_prompt)
            
            # Make API request with retries
            response = self._make_request_with_retries(payload)
            
            if not response:
                return EvaluationResponse(
                    success=False, 
                    error="Failed to get response from Hugging Face API"
                )
            
            # Extract text from response
            response_text = self._extract_text_from_response(response)
            
            if not response_text:
                return EvaluationResponse(
                    success=False,
                    error="No text found in Hugging Face response"
                )
            
            # Parse answers
            answers = self.parse_response(response_text)
            
            # Validate answers
            if not self.validate_answers(answers):
                return EvaluationResponse(
                    success=False,
                    error=f"Invalid or incomplete answers: {answers}",
                    raw_response=response_text
                )
            
            return EvaluationResponse(
                success=True,
                answers=answers,
                raw_response=response_text,
                metadata={
                    "model": self.config.model_id,
                    "image_path": image_path
                }
            )
            
        except Exception as e:
            return EvaluationResponse(
                success=False,
                error=str(e)
            )
    
    def _prepare_payload(self, image_b64: str, prompt: str) -> Dict[str, Any]:
        """Prepare API payload based on model type"""
        
        # For most VLMs, use this format
        if "llava" in self.config.model_id.lower():
            # LLaVA format
            return {
                "inputs": {
                    "image": image_b64,
                    "text": prompt
                },
                "parameters": {
                    "max_new_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                    "do_sample": False
                }
            }
        
        elif "deepseek" in self.config.model_id.lower():
            # DeepSeek-VL format
            return {
                "inputs": {
                    "image": image_b64,
                    "question": prompt
                },
                "parameters": {
                    "max_length": self.config.max_tokens,
                    "temperature": self.config.temperature
                }
            }
        
        elif "idefics" in self.config.model_id.lower():
            # IDEFICS format
            return {
                "inputs": [
                    {
                        "type": "image",
                        "image": image_b64
                    },
                    {
                        "type": "text", 
                        "text": prompt
                    }
                ],
                "parameters": {
                    "max_new_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature
                }
            }
        
        elif "next" in self.config.model_id.lower():
            # NeXT format (similar to LLaVA)
            return {
                "inputs": {
                    "image": image_b64,
                    "text": prompt
                },
                "parameters": {
                    "max_new_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature
                }
            }
        
        else:
            # Generic format
            return {
                "inputs": {
                    "image": image_b64,
                    "text": prompt
                },
                "parameters": {
                    "max_new_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature
                }
            }
    
    def _make_request_with_retries(self, payload: Dict[str, Any], max_retries: int = 3) -> Optional[Dict]:
        """Make API request with retries and proper error handling"""
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )
                
                if response.status_code == 200:
                    return response.json()
                
                elif response.status_code == 503:
                    # Model is loading, wait and retry
                    wait_time = min(20 * (attempt + 1), 60)  # Progressive wait: 20s, 40s, 60s
                    print(f"Model loading, waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                
                elif response.status_code == 429:
                    # Rate limit, wait and retry
                    wait_time = min(10 * (attempt + 1), 30)  # Progressive wait: 10s, 20s, 30s
                    print(f"Rate limited, waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                
                else:
                    # Other error
                    print(f"HuggingFace API error {response.status_code}: {response.text}")
                    if attempt == max_retries - 1:
                        return None
                    time.sleep(5)
                    
            except requests.exceptions.Timeout:
                print(f"Request timeout, retry {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    time.sleep(10)
                    
            except Exception as e:
                print(f"Request error: {str(e)}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(5)
        
        return None
    
    def _extract_text_from_response(self, response: Dict) -> Optional[str]:
        """Extract text from various HuggingFace response formats"""
        
        try:
            # Common format: list with generated_text
            if isinstance(response, list) and len(response) > 0:
                first_item = response[0]
                if isinstance(first_item, dict):
                    # Try generated_text first
                    if "generated_text" in first_item:
                        return first_item["generated_text"]
                    # Try text
                    elif "text" in first_item:
                        return first_item["text"]
                    # Try answer
                    elif "answer" in first_item:
                        return first_item["answer"]
            
            # Direct dict format
            elif isinstance(response, dict):
                if "generated_text" in response:
                    return response["generated_text"]
                elif "text" in response:
                    return response["text"]
                elif "answer" in response:
                    return response["answer"]
                elif "output" in response:
                    return response["output"]
            
            # String format
            elif isinstance(response, str):
                return response
                
        except Exception as e:
            print(f"Error extracting text from response: {e}")
        
        return None
    
    def evaluate_images(self, image_paths: List[str], system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """
        Evaluate multiple images (currently uses first image as fallback)
        
        Args:
            image_paths: List of paths to image files
            system_prompt: System prompt for the model
            user_prompt: User prompt describing the task
            max_size: Optional tuple (width, height) for image resizing
        
        Returns:
            EvaluationResponse with parsed answers or error information
        """
        if not image_paths:
            return EvaluationResponse(success=False, error="No images provided")
        
        # For now, use the first image (most HF models don't support multi-image)
        # TODO: Implement proper multi-image support for models that support it
        return self.evaluate_image(image_paths[0], system_prompt, user_prompt, max_size)