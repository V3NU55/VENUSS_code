from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import base64
import io
from PIL import Image

@dataclass
class EvaluationResponse:
    """Standardized response from LLM evaluation"""
    success: bool
    answers: Optional[Dict[str, str]] = None  # question_id -> answer_letter
    raw_response: Optional[str] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class BaseLLMInterface(ABC):
    """Base interface for all LLM providers"""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        self._setup_client()
    
    @abstractmethod
    def _setup_client(self):
        """Initialize the LLM client"""
        pass
    
    @abstractmethod
    def evaluate_image(self, image_path: str, system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """
        Evaluate a single image with the given prompts
        
        Args:
            image_path: Path to the image file
            system_prompt: System prompt for the LLM
            user_prompt: User prompt describing the task
            max_size: Optional (width, height) to resize image before evaluation
        
        Returns:
            EvaluationResponse with parsed answers or error information
        """
        pass
    
    def evaluate_images(self, image_paths: List[str], system_prompt: str, user_prompt: str, max_size: Optional[tuple] = None) -> EvaluationResponse:
        """
        Evaluate multiple images with the given prompts
        
        Args:
            image_paths: List of paths to image files
            system_prompt: System prompt for the LLM
            user_prompt: User prompt describing the task
            max_size: Optional tuple (width, height) for image resizing
        
        Returns:
            EvaluationResponse with parsed answers or error information
        """
        # Default implementation: fall back to single image evaluation with first image
        # Subclasses should override this for proper multi-image support
        if not image_paths:
            return EvaluationResponse(success=False, error="No images provided")
        
        return self.evaluate_image(image_paths[0], system_prompt, user_prompt, max_size)
    
    def encode_image(self, image_path: str, max_size: Optional[tuple] = None) -> str:
        """
        Encode image to base64 string, optionally resizing
        
        Args:
            image_path: Path to the image file
            max_size: Optional (width, height) to resize image
        
        Returns:
            Base64 encoded image string
        """
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize if max_size is specified
                if max_size:
                    img.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                # Convert to base64
                buffer = io.BytesIO()
                img.save(buffer, format='JPEG', quality=90)
                image_bytes = buffer.getvalue()
                
                return base64.b64encode(image_bytes).decode('utf-8')
        except Exception as e:
            raise ValueError(f"Failed to encode image {image_path}: {str(e)}")
    
    def parse_response(self, response_text: str) -> Dict[str, str]:
        """
        Parse LLM response to extract answers
        Enhanced to handle verbose models and prioritize clean format at the end
        
        Args:
            response_text: Raw response from LLM
        
        Returns:
            Dictionary mapping question_id to answer letter
        """
        answers = {}
        lines = response_text.split('\n')
        
        # Question metadata for fallback
        question_ids = [
            "movement_state", "direction", "speed", "following_car",
            "acceleration", "traffic_light", "moving_along_curve"
        ]
        
        # Maximum valid options per question (D for most, E for speed question)
        max_options = ['D', 'D', 'E', 'C', 'D', 'C', 'C']
        
        import re
        
        # STRATEGY 1: Look for clean format (short lines with just "1) a" format)
        # This handles cases where model provides explanations then clean answers
        question_patterns = [
            r'^1[\)\.\:]?\s*([A-E])\s*$',  # Movement state
            r'^2[\)\.\:]?\s*([A-E])\s*$',  # Direction
            r'^3[\)\.\:]?\s*([A-E])\s*$',  # Speed
            r'^4[\)\.\:]?\s*([A-E])\s*$',  # Following car
            r'^5[\)\.\:]?\s*([A-E])\s*$',  # Acceleration
            r'^6[\)\.\:]?\s*([A-E])\s*$',  # Traffic light
            r'^7[\)\.\:]?\s*([A-E])\s*$',  # Moving along curve
        ]
        
        # Try to find clean format first (short lines with just number and letter)
        for i, (pattern, question_id) in enumerate(zip(question_patterns, question_ids)):
            for line in lines:
                line_stripped = line.strip()
                if len(line_stripped) < 10:  # Clean format should be short
                    match = re.search(pattern, line_stripped, re.IGNORECASE)
                    if match:
                        answers[question_id] = match.group(1).upper()
                        break
        
        # STRATEGY 2: If clean format not found, look for verbose format
        if len(answers) < 7:
            verbose_patterns = [
                r'1[\)\.\:]?\s*.*?([A-E])',  # Movement state - allow text before letter
                r'2[\)\.\:]?\s*.*?([A-E])',  # Direction
                r'3[\)\.\:]?\s*.*?([A-E])',  # Speed
                r'4[\)\.\:]?\s*.*?([A-E])',  # Following car
                r'5[\)\.\:]?\s*.*?([A-E])',  # Acceleration
                r'6[\)\.\:]?\s*.*?([A-E])',  # Traffic light
                r'7[\)\.\:]?\s*.*?([A-E])',  # Moving along curve
            ]
            
            for i, (pattern, question_id) in enumerate(zip(verbose_patterns, question_ids)):
                if question_id not in answers:  # Only if not found in clean format
                    for line in lines:
                        if re.search(f'^{i+1}[\\)\\.:]*\\s*', line.strip(), re.IGNORECASE):
                            # Find all letters A-E in this line
                            letters_in_line = re.findall(r'([A-E])', line.upper())
                            
                            if letters_in_line:
                                # Use the LAST letter found in the line
                                last_letter = letters_in_line[-1]
                                answers[question_id] = last_letter
                            else:
                                # No valid letter found, use last valid option for this question
                                answers[question_id] = max_options[i]
                            break
        
        # STRATEGY 3: Final fallback - ensure all questions have answers
        for i, question_id in enumerate(question_ids):
            if question_id not in answers:
                # Ultimate fallback: use last valid option
                answers[question_id] = max_options[i]
        
        return answers
    
    def validate_answers(self, answers: Dict[str, str]) -> bool:
        """
        Validate that all required questions have valid answers
        
        Args:
            answers: Dictionary of question_id -> answer_letter
        
        Returns:
            True if all answers are valid
        """
        required_questions = [
            "movement_state", "direction", "speed", "following_car",
            "acceleration", "traffic_light", "moving_along_curve"
        ]
        
        # Check all questions are answered
        for question_id in required_questions:
            if question_id not in answers:
                return False
            
            # Check answer is valid letter
            answer = answers[question_id]
            if not answer or answer not in ['A', 'B', 'C', 'D', 'E']:
                return False
        
        return True