#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Evaluation Configuration

Configuration system for evaluating Vision-Language Models on driving scenarios
across multiple datasets (CoVLA and Honda Scenes).
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
dotenv_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=dotenv_path)


# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.datasets import get_dataset_config

@dataclass
class ResolutionLevel:
    """Configuration for a resolution level"""
    level: int
    name: str
    resolution: tuple  # (width, height)
    evaluations_per_level: int = 100

@dataclass
class ModelConfig:
    """Configuration for an LLM model"""
    name: str
    provider: str
    api_key_env: str
    model_id: str
    max_tokens: int = 1000
    temperature: float = 0.0
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_delay: float = 0.1

class EvaluationConfig:
    """Main configuration class for multi-dataset LLM evaluation"""

    # Resolution levels matching human evaluation system
    RESOLUTION_LEVELS = [
        ResolutionLevel(1, "Very Low", (160, 90)),
        ResolutionLevel(2, "Low", (320, 180)),
        ResolutionLevel(3, "Medium", (480, 270)),
        ResolutionLevel(4, "High", (640, 360)),
        ResolutionLevel(5, "Very High", (960, 540)),
        ResolutionLevel(6, "Full HD", (1920, 1080))
    ]

    # DEPRECATED: These hardcoded questions are kept for reference only
    # Questions are now loaded dynamically from scenario_annotations.json
    # These use string IDs which don't scale across datasets

    # CoVLA Questions - Behavioral dynamics evaluation (DEPRECATED - for reference)
    COVLA_QUESTIONS = [
        {
            "id": "movement_state",
            "question": "The car is:",
            "options": ["A. Moving", "B. Stopping", "C. Stopped", "D. None of the above / Do not apply"],
            "answer_map": {"A": "moving", "B": "stopping", "C": "stopped", "D": "none"}
        },
        {
            "id": "direction",
            "question": "The car moving:",
            "options": ["A. Straight", "B. Left", "C. Right", "D. None of the above / Do not apply"],
            "answer_map": {"A": "straight", "B": "left", "C": "right", "D": "none"}
        },
        {
            "id": "speed",
            "question": "Regarding the velocity:",
            "options": ["A. Very High Speed", "B. High speed", "C. Moderate speed", "D. Slowly", "E. None of the above / Do not apply"],
            "answer_map": {"A": "very high speed", "B": "high speed", "C": "moderate speed", "D": "slowly", "E": "none"}
        },
        {
            "id": "following_car",
            "question": "Is the ego vehicle following another car?",
            "options": ["A. Yes", "B. No", "C. None of the above / Do not apply"],
            "answer_map": {"A": "yes", "B": "no", "C": "none"}
        },
        {
            "id": "acceleration",
            "question": "The vehicle's acceleration:",
            "options": ["A. Accelerating", "B. Decelerating", "C. Constant speed", "D. None of the above / Do not apply"],
            "answer_map": {"A": "accelerating", "B": "decelerating", "C": "constant speed", "D": "none"}
        },
        {
            "id": "traffic_light",
            "question": "Is there a traffic light in the scene?",
            "options": ["A. Yes", "B. No", "C. None of the above / Do not apply"],
            "answer_map": {"A": "yes", "B": "no", "C": "none"}
        },
        {
            "id": "moving_along_curve",
            "question": "Is the vehicle moving along a curve vs. turning?",
            "options": ["A. Yes", "B. No", "C. None of the above / Do not apply"],
            "answer_map": {"A": "yes", "B": "no", "C": "none"}
        }
    ]

    # Honda Scenes Questions - Environmental/contextual evaluation (DEPRECATED - for reference)
    HSD_QUESTIONS = [
        {
            "id": "weather_condition",
            "question": "What is the weather condition?",
            "options": ["A. Clear", "B. Rainy", "C. Cloudy", "D. None of the above / Do not apply"],
            "answer_map": {"A": "clear", "B": "rainy", "C": "cloudy", "D": "none"}
        },
        {
            "id": "road_type",
            "question": "What type of road is this?",
            "options": ["A. Highway", "B. Urban street", "C. Intersection", "D. None of the above / Do not apply"],
            "answer_map": {"A": "highway", "B": "urban street", "C": "intersection", "D": "none"}
        },
        {
            "id": "time_of_day",
            "question": "What time of day is it?",
            "options": ["A. Morning", "B. Afternoon", "C. Evening", "D. Night", "E. None of the above / Do not apply"],
            "answer_map": {"A": "morning", "B": "afternoon", "C": "evening", "D": "night", "E": "none"}
        },
        {
            "id": "traffic_density",
            "question": "How would you describe the traffic density?",
            "options": ["A. Heavy", "B. Moderate", "C. Light", "D. None of the above / Do not apply"],
            "answer_map": {"A": "heavy", "B": "moderate", "C": "light", "D": "none"}
        },
        {
            "id": "infrastructure_visible",
            "question": "Are there visible infrastructure elements (signs, lights, etc.)?",
            "options": ["A. Yes", "B. No", "C. None of the above / Do not apply"],
            "answer_map": {"A": "yes", "B": "no", "C": "none"}
        },
        {
            "id": "pedestrians_present",
            "question": "Are there pedestrians visible in the scene?",
            "options": ["A. Yes", "B. No", "C. None of the above / Do not apply"],
            "answer_map": {"A": "yes", "B": "no", "C": "none"}
        },
        {
            "id": "road_condition",
            "question": "What is the road condition?",
            "options": ["A. Good", "B. Fair", "C. Poor", "D. None of the above / Do not apply"],
            "answer_map": {"A": "good", "B": "fair", "C": "poor", "D": "none"}
        }
    ]

    # Model configurations
    MODELS = {
        "gpt-4-vision-preview": ModelConfig(
            name="GPT-4 Vision",
            provider="openai",
            api_key_env="OPENAI_API_KEY",
            model_id="gpt-4-vision-preview",
            max_tokens=1000,
            temperature=0.0
        ),
        "gpt-4o": ModelConfig(
            name="GPT-4o",
            provider="openai",
            api_key_env="OPENAI_API_KEY",
            model_id="gpt-4o",
            max_tokens=1000,
            temperature=0.0
        ),
        "gpt-4o-mini": ModelConfig(
            name="GPT-4o Mini",
            provider="openai",
            api_key_env="OPENAI_API_KEY",
            model_id="gpt-4o-mini",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-3-opus": ModelConfig(
            name="Claude 3 Opus",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-3-opus-20240229",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-3-sonnet": ModelConfig(
            name="Claude 3 Sonnet",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-3-sonnet-20240229",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-3.5-haiku-latest": ModelConfig(
            name="Claude 3.5 Haiku Latest",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-3-5-haiku-20241022",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-3.5-sonnet-latest": ModelConfig(
            name="Claude 3.5 Sonnet Latest",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-3-5-sonnet-20241022",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.0-flash-exp": ModelConfig(
            name="Gemini 2.0 Flash Experimental",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.0-flash-exp",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-1.5-pro": ModelConfig(
            name="Gemini 1.5 Pro",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-1.5-pro",
            max_tokens=1000,
            temperature=0.0
        ),
        "qwen-vl-max": ModelConfig(
            name="Qwen VL Max",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen-vl-max",
            max_tokens=1000,
            temperature=0.0
        ),
        # Additional Anthropic Models
        "claude-3.7-sonnet-latest": ModelConfig(
            name="Claude 3.7 Sonnet Latest",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-3-7-sonnet-20250219",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-sonnet-4-0": ModelConfig(
            name="Claude Sonnet 4.0",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-sonnet-4-0",
            max_tokens=1000,
            temperature=0.0
        ),
        "claude-opus-4-0": ModelConfig(
            name="Claude Opus 4.0",
            provider="anthropic",
            api_key_env="ANTHROPIC_API_KEY",
            model_id="claude-opus-4-0",
            max_tokens=1000,
            temperature=0.0
        ),
        # Additional Google Models
        "gemini-1.5-flash": ModelConfig(
            name="Gemini 1.5 Flash",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-1.5-flash",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-1.5-flash-8b": ModelConfig(
            name="Gemini 1.5 Flash 8B",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-1.5-flash-8b",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.0-flash": ModelConfig(
            name="Gemini 2.0 Flash",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.0-flash",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.0-flash-lite": ModelConfig(
            name="Gemini 2.0 Flash Lite",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.0-flash-lite",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.5-flash": ModelConfig(
            name="Gemini 2.5 Flash",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.5-flash",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.5-flash-lite": ModelConfig(
            name="Gemini 2.5 Flash Lite",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.5-flash-lite",
            max_tokens=1000,
            temperature=0.0
        ),
        "gemini-2.5-pro": ModelConfig(
            name="Gemini 2.5 Pro",
            provider="google",
            api_key_env="GOOGLE_API_KEY",
            model_id="gemini-2.5-pro",
            max_tokens=1000,
            temperature=0.0
        ),
        # Additional Qwen Models
        "qwen-vl-plus": ModelConfig(
            name="Qwen VL Plus",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen-vl-plus",
            max_tokens=1000,
            temperature=0.0
        ),
        "qwen2.5-vl-3b-instruct": ModelConfig(
            name="Qwen2.5 VL 3B Instruct",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen2.5-vl-3b-instruct",
            max_tokens=1000,
            temperature=0.0
        ),
        "qwen2.5-vl-7b-instruct": ModelConfig(
            name="Qwen2.5 VL 7B Instruct",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen2.5-vl-7b-instruct",
            max_tokens=1000,
            temperature=0.0
        ),
        "qwen2.5-vl-32b-instruct": ModelConfig(
            name="Qwen2.5 VL 32B Instruct",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen2.5-vl-32b-instruct",
            max_tokens=1000,
            temperature=0.0
        ),
        "qwen2.5-vl-72b-instruct": ModelConfig(
            name="Qwen2.5 VL 72B Instruct",
            provider="qwen",
            api_key_env="DASHSCOPE_API_KEY",
            model_id="qwen2.5-vl-72b-instruct",
            max_tokens=1000,
            temperature=0.0
        ),
        # Hugging Face Models
        "deepseek-vl-7b-chat": ModelConfig(
            name="DeepSeek-VL 7B Chat",
            provider="huggingface",
            api_key_env="HUGGINGFACE_API_KEY",
            model_id="deepseek-ai/deepseek-vl-7b-chat",
            max_tokens=1000,
            temperature=0.0
        ),
        "llava-1.5-7b-hf": ModelConfig(
            name="LLaVA-1.5 7B",
            provider="huggingface",
            api_key_env="HUGGINGFACE_API_KEY",
            model_id="llava-hf/llava-1.5-7b-hf",
            max_tokens=1000,
            temperature=0.0
        ),
        "llava-1.5-13b-hf": ModelConfig(
            name="LLaVA-1.5 13B",
            provider="huggingface",
            api_key_env="HUGGINGFACE_API_KEY",
            model_id="llava-hf/llava-1.5-13b-hf",
            max_tokens=1000,
            temperature=0.0
        ),
        "idefics2-8b": ModelConfig(
            name="IDEFICS2 8B",
            provider="huggingface",
            api_key_env="HUGGINGFACE_API_KEY",
            model_id="HuggingFaceM4/idefics2-8b",
            max_tokens=1000,
            temperature=0.0
        ),
        "next-chat": ModelConfig(
            name="NeXT Chat (IDEFICS2 8B Chatty)",
            provider="huggingface",
            api_key_env="HUGGINGFACE_API_KEY",
            model_id="HuggingFaceM4/idefics2-8b-chatty",
            max_tokens=1000,
            temperature=0.0
        )
    }

    def __init__(self, dataset: str = 'covla'):
        """
        Initialize configuration for specific dataset

        Args:
            dataset: Dataset name ('covla' or 'hsd')
        """
        self.dataset = dataset
        self.dataset_config = get_dataset_config(dataset)

        # Set dataset-specific paths
        self.BASE_DIR = Path(__file__).parent.parent.parent
        self.RESULTS_DIR = self.BASE_DIR / "evaluation" / "results" / dataset
        self.LOGS_DIR = self.BASE_DIR / "evaluation" / "logs" / dataset

        # Create directories if they don't exist
        self.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)

        # Dataset-specific files
        self.ANNOTATIONS_FILE = self.dataset_config['scenario_annotations_file']
        self.FRAME_METADATA_FILE = self.dataset_config['frame_metadata_file']

        # Load questions dynamically from scenario_annotations.json
        self.QUESTIONS = self._load_questions_from_annotations()

    # Evaluation settings
    BATCH_SIZE = 10
    MAX_CONCURRENT_REQUESTS = 5
    PROGRESS_SAVE_INTERVAL = 10  # Save progress every N evaluations

    @classmethod
    def get_model_config(cls, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for a specific model"""
        return cls.MODELS.get(model_name)

    def _load_questions_from_annotations(self) -> List[Dict]:
        """
        Load questions dynamically from scenario_annotations.json.

        Uses numeric IDs (1, 2, 3...) which work for any dataset.
        This replaces hardcoded dataset-specific questions.
        """
        import json

        if not self.ANNOTATIONS_FILE.exists():
            raise FileNotFoundError(
                f"\n{'='*70}\n"
                f"ERROR: Annotations file not found\n"
                f"{'='*70}\n\n"
                f"File: {self.ANNOTATIONS_FILE}\n\n"
                f"Please run the dataset preparation pipeline first:\n\n"
                f"  python scripts/generate_annotations.py --dataset {self.dataset}\n\n"
                f"{'='*70}\n"
            )

        with open(self.ANNOTATIONS_FILE, 'r') as f:
            data = json.load(f)

        # Handle different annotation formats
        if isinstance(data, list) and len(data) > 0:
            annotation_questions = data[0]['questions']
        elif isinstance(data, dict) and 'annotations' in data:
            annotation_questions = data['annotations'][0]['questions']
        else:
            raise ValueError(f"Unexpected format in {self.ANNOTATIONS_FILE}")

        # Convert to evaluation format with numeric IDs
        questions = []
        for q in annotation_questions:
            questions.append({
                'id': q['id'],  # Use numeric ID directly (1, 2, 3...)
                'question': q['question'],
                'options': q['options']
            })

        print(f"[Config] Loaded {len(questions)} questions from {self.ANNOTATIONS_FILE.name}")
        return questions

    @classmethod
    def get_available_models(cls) -> List[str]:
        """Get list of available model names"""
        return list(cls.MODELS.keys())

    @classmethod
    def validate_api_keys(cls) -> Dict[str, bool]:
        """Check which API keys are available"""
        results = {}
        for model_name, config in cls.MODELS.items():
            api_key = os.getenv(config.api_key_env)
            results[model_name] = api_key is not None and len(api_key) > 0
        return results

    def get_dataset_info(self) -> Dict:
        """Get information about the current dataset"""
        # Display paths relative to VENUSS_BASE for better portability
        try:
            annotations_rel = self.ANNOTATIONS_FILE.relative_to(self.BASE_DIR)
            frame_metadata_rel = self.FRAME_METADATA_FILE.relative_to(self.BASE_DIR)
            results_rel = self.RESULTS_DIR.relative_to(self.BASE_DIR)
            logs_rel = self.LOGS_DIR.relative_to(self.BASE_DIR)
        except ValueError:
            # Fallback to absolute paths if relative calculation fails
            annotations_rel = self.ANNOTATIONS_FILE
            frame_metadata_rel = self.FRAME_METADATA_FILE
            results_rel = self.RESULTS_DIR
            logs_rel = self.LOGS_DIR

        return {
            'name': self.dataset,
            'config': self.dataset_config,
            'questions': len(self.QUESTIONS),
            'annotations_file': str(annotations_rel),
            'frame_metadata_file': str(frame_metadata_rel),
            'results_dir': str(results_rel),
            'logs_dir': str(logs_rel)
        }