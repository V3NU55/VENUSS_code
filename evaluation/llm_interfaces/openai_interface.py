import os
import time
from typing import Dict, Any, List, Optional
from openai import OpenAI
from .base import BaseLLMInterface, EvaluationResponse

class OpenAIInterface(BaseLLMInterface):
    """Interface for OpenAI models (GPT-4 Vision, GPT-4o)"""
    
    def _setup_client(self):
        """Initialize OpenAI client"""
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise ValueError(f"API key not found in environment variable: {self.config.api_key_env}")
        
        self.client = OpenAI(api_key=api_key)
    
    def evaluate_image(self, image_path: str, system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """Evaluate image using OpenAI vision model"""
        
        for attempt in range(self.config.max_retries):
            try:
                # Encode image
                base64_image = self.encode_image(image_path, max_size=max_size)
                
                # Prepare messages
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ]
                
                # Make API call
                response = self.client.chat.completions.create(
                    model=self.config.model_id,
                    messages=messages,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature
                )
                
                # Extract response text
                response_text = response.choices[0].message.content
                
                # Parse answers
                answers = self.parse_response(response_text)
                
                # Validate answers
                if not self.validate_answers(answers):
                    return EvaluationResponse(
                        success=False,
                        raw_response=response_text,
                        error=f"Invalid or incomplete answers: {answers}",
                        metadata={"attempt": attempt + 1}
                    )
                
                return EvaluationResponse(
                    success=True,
                    answers=answers,
                    raw_response=response_text,
                    metadata={
                        "model": self.config.model_id,
                        "attempt": attempt + 1,
                        "usage": {
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                            "total_tokens": response.usage.total_tokens
                        }
                    }
                )
                
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting
                if "rate_limit" in error_msg.lower() or "429" in error_msg:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    print(f"Rate limited, waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                
                # Check for other retryable errors
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                    continue
                
                return EvaluationResponse(
                    success=False,
                    error=f"Failed after {self.config.max_retries} attempts: {error_msg}",
                    metadata={"attempt": attempt + 1}
                )
        
        return EvaluationResponse(
            success=False,
            error=f"Failed after {self.config.max_retries} attempts",
            metadata={"max_retries_reached": True}
        )
    
    def evaluate_images(self, image_paths: List[str], system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """Evaluate multiple images using OpenAI vision model"""
        
        for attempt in range(self.config.max_retries):
            try:
                # Prepare content array starting with text prompt
                content = [
                    {
                        "type": "text",
                        "text": user_prompt
                    }
                ]
                
                # Add each image to content
                for i, image_path in enumerate(image_paths):
                    base64_image = self.encode_image(image_path, max_size)
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "high"
                        }
                    })
                
                # Prepare messages
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": content
                    }
                ]
                
                # Make API call
                response = self.client.chat.completions.create(
                    model=self.config.model_id,
                    messages=messages,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature
                )
                
                # Extract response text
                response_text = response.choices[0].message.content
                
                # Parse answers
                answers = self.parse_response(response_text)
                
                # Validate answers
                if not self.validate_answers(answers):
                    return EvaluationResponse(
                        success=False,
                        raw_response=response_text,
                        error=f"Invalid or incomplete answers: {answers}",
                        metadata={"attempt": attempt + 1, "image_count": len(image_paths)}
                    )
                
                return EvaluationResponse(
                    success=True,
                    answers=answers,
                    raw_response=response_text,
                    metadata={
                        "model": self.config.model_id,
                        "attempt": attempt + 1,
                        "image_count": len(image_paths),
                        "usage": {
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                            "total_tokens": response.usage.total_tokens
                        }
                    }
                )
                
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting
                if "rate_limit" in error_msg.lower() or "429" in error_msg:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    print(f"Rate limited, waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                
                # Check for other retryable errors
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                    continue
                
                return EvaluationResponse(
                    success=False,
                    error=f"Failed after {self.config.max_retries} attempts: {error_msg}",
                    metadata={"attempt": attempt + 1, "image_count": len(image_paths)}
                )
        
        return EvaluationResponse(
            success=False,
            error=f"Failed after {self.config.max_retries} attempts",
            metadata={"max_retries_reached": True, "image_count": len(image_paths)}
        )