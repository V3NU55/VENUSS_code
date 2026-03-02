import os
import time
from typing import Dict, Any, List, Optional
from openai import OpenAI
from .base import BaseLLMInterface, EvaluationResponse

class QwenInterface(BaseLLMInterface):
    """Interface for Qwen Vision Language models using OpenAI-compatible API"""
    
    def _setup_client(self):
        """Initialize Qwen client using OpenAI-compatible endpoint"""
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise ValueError(f"API key not found in environment variable: {self.config.api_key_env}")
        
        # Use Qwen's OpenAI-compatible endpoint
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        )
    
    def evaluate_image(self, image_path: str, system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """Evaluate image using Qwen vision model"""
        
        for attempt in range(self.config.max_retries):
            try:
                # Encode image
                base64_image = self.encode_image(image_path, max_size=max_size)
                
                # Qwen VL format - combine system and user prompts, as system role might not be supported
                combined_prompt = f"{system_prompt}\n\n{user_prompt}"
                
                messages = [
                    {
                        "role": "user", 
                        "content": [
                            {
                                "type": "text",
                                "text": combined_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ]
                
                # Make API call to Qwen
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
                            "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0),
                            "completion_tokens": getattr(response.usage, 'completion_tokens', 0), 
                            "total_tokens": getattr(response.usage, 'total_tokens', 0)
                        }
                    }
                )
                
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting (Qwen specific error codes)
                if any(phrase in error_msg.lower() for phrase in ["rate_limit", "429", "throttled", "quota"]):
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    print(f"Rate limited (Qwen), waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                
                # Check for authentication errors
                if any(phrase in error_msg.lower() for phrase in ["unauthorized", "401", "invalid_api_key"]):
                    return EvaluationResponse(
                        success=False,
                        error=f"Authentication error: {error_msg}",
                        metadata={"attempt": attempt + 1}
                    )
                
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
        """Evaluate multiple images using Qwen vision model"""
        
        for attempt in range(self.config.max_retries):
            try:
                # Qwen VL format - combine system and user prompts
                combined_prompt = f"{system_prompt}\n\n{user_prompt}"
                
                # Prepare content array starting with text prompt
                content = [
                    {
                        "type": "text",
                        "text": combined_prompt
                    }
                ]
                
                # Add each image to content
                for i, image_path in enumerate(image_paths):
                    base64_image = self.encode_image(image_path, max_size)
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    })
                
                # Prepare messages
                messages = [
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
                            "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0),
                            "completion_tokens": getattr(response.usage, 'completion_tokens', 0),
                            "total_tokens": getattr(response.usage, 'total_tokens', 0)
                        }
                    }
                )
                
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting
                if any(phrase in error_msg.lower() for phrase in ["rate_limit", "429", "throttled", "quota"]):
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    print(f"Rate limited (Qwen), waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                
                # Check for authentication errors
                if any(phrase in error_msg.lower() for phrase in ["unauthorized", "401", "invalid_api_key"]):
                    return EvaluationResponse(
                        success=False,
                        error=f"Authentication error: {error_msg}",
                        metadata={"attempt": attempt + 1, "image_count": len(image_paths)}
                    )
                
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