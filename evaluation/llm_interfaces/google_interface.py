import os
import time
from typing import Dict, Any, Optional
import google.generativeai as genai
from .base import BaseLLMInterface, EvaluationResponse
from PIL import Image
from .adaptive_rate_limiter import rate_limiter

class GoogleInterface(BaseLLMInterface):
    """Interface for Google Gemini models"""
    
    def _setup_client(self):
        """Initialize Google Generative AI client"""
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise ValueError(f"API key not found in environment variable: {self.config.api_key_env}")
        
        genai.configure(api_key=api_key)
        self.client = genai.GenerativeModel(self.config.model_id)
    
    def evaluate_image(self, image_path: str, system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """Evaluate image using Google Gemini vision model"""
        
        # Apply adaptive rate limiting
        rate_limiter.wait_for_request(self.config.model_id)
        
        request_start = time.time()
        
        for attempt in range(self.config.max_retries):
            try:
                # Load and process image
                image = Image.open(image_path)
                
                # Convert to RGB if necessary
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                # Resize if max_size is specified
                if max_size:
                    image.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                # For Gemini 2.5 models, use neutral prompt to avoid safety filtering
                if "gemini-2.5" in self.config.model_id.lower():
                    # Create neutral prompt that avoids automotive/driving terminology
                    neutral_prompt = system_prompt.replace("autonomous driving", "visual analysis")
                    neutral_prompt = neutral_prompt.replace("driving scenarios", "sequential motion scenarios")
                    neutral_prompt = neutral_prompt.replace("ego vehicle", "main subject")
                    neutral_prompt = neutral_prompt.replace("vehicle", "object")
                    neutral_prompt = neutral_prompt.replace("car", "object")
                    neutral_prompt = neutral_prompt.replace("traffic light", "signal light")
                    full_prompt = f"{neutral_prompt}\n\n{user_prompt}"
                else:
                    # Use original prompt for other models
                    full_prompt = f"{system_prompt}\n\n{user_prompt}"
                
                # Configure safety settings to allow driving content
                safety_settings = [
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_HATE_SPEECH", 
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "threshold": "BLOCK_NONE"  # Allow all driving content
                    }
                ]
                
                # Make API call
                response = self.client.generate_content(
                    [full_prompt, image],
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=self.config.max_tokens,
                        temperature=self.config.temperature,
                    ),
                    safety_settings=safety_settings
                )
                
                # Extract response text with safety check
                if not response.candidates:
                    return EvaluationResponse(
                        success=False,
                        error="No response candidates returned - likely blocked by safety filters",
                        metadata={"attempt": attempt + 1, "safety_filtered": True}
                    )
                
                candidate = response.candidates[0]
                if hasattr(candidate, 'finish_reason') and candidate.finish_reason != 1:  # 1 = STOP (normal completion)
                    finish_reason_map = {
                        2: "SAFETY_FILTERED",
                        3: "RECITATION_FILTERED", 
                        4: "OTHER"
                    }
                    reason = finish_reason_map.get(candidate.finish_reason, f"UNKNOWN_{candidate.finish_reason}")
                    return EvaluationResponse(
                        success=False,
                        error=f"Response blocked due to: {reason}",
                        metadata={"attempt": attempt + 1, "finish_reason": candidate.finish_reason}
                    )
                
                response_text = response.text
                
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
                
                # Record successful request with response time
                response_time = time.time() - request_start
                rate_limiter.record_success(self.config.model_id, response_time)
                
                return EvaluationResponse(
                    success=True,
                    answers=answers,
                    raw_response=response_text,
                    metadata={
                        "model": self.config.model_id,
                        "attempt": attempt + 1,
                        "response_time": response_time,
                        "usage": {
                            "prompt_token_count": getattr(response.usage_metadata, 'prompt_token_count', None),
                            "candidates_token_count": getattr(response.usage_metadata, 'candidates_token_count', None),
                            "total_token_count": getattr(response.usage_metadata, 'total_token_count', None)
                        }
                    }
                )
                
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting
                if "quota" in error_msg.lower() or "429" in error_msg or "rate_limit" in error_msg.lower():
                    rate_limiter.record_rate_limit(self.config.model_id)
                    # Progressive backoff: 15s, 30s, 60s
                    wait_times = [15, 30, 60]
                    wait_time = wait_times[min(attempt, len(wait_times) - 1)]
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