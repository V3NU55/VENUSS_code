#!/usr/bin/env python3
"""
VENUSS Multi-Dataset LLM Evaluation Engine

Core engine for evaluating Vision-Language Models on driving scenario tasks
across multiple datasets (CoVLA and Honda Scenes) with on-demand collage generation.
"""

import os
import json
import csv
import random
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import sys

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from config.config import EvaluationConfig, ModelConfig
from llm_interfaces import OpenAIInterface, AnthropicInterface, GoogleInterface, QwenInterface, HuggingFaceInterface
from utils.collage_manager import CollageManager
from utils.frame_extractor import load_frame_metadata


class VENUSSEvaluator:
    """Multi-dataset evaluation engine for VENUSS framework"""

    def __init__(self, model_name: str, dataset: str, resume: bool = True):
        """
        Initialize the evaluator

        Args:
            model_name: Name of the model to evaluate (from config)
            dataset: Dataset name ('covla' or 'hsd')
            resume: Whether to resume from previous progress
        """
        self.model_name = model_name
        self.dataset = dataset
        self.config = EvaluationConfig(dataset=dataset)
        self.model_config = self.config.get_model_config(model_name)

        if not self.model_config:
            raise ValueError(f"Unknown model: {model_name}")

        # Initialize LLM interface
        self.llm_interface = self._create_interface()

        # Load system prompt
        self.system_prompt = self._load_system_prompt()

        # Load scenario annotations
        self.annotations = self._load_annotations()

        # Load frame metadata for on-demand generation and convert to dict
        frame_metadata_list = load_frame_metadata(self.config.FRAME_METADATA_FILE)
        self.frame_metadata = {item['video_name']: item for item in frame_metadata_list}

        # Get dataset config for collage manager
        from config.datasets import get_dataset_config
        self.dataset_config = get_dataset_config(dataset)

        # Initialize collage manager
        self.collage_manager = CollageManager(
            storage_mode='memory',  # Use memory for evaluation
            temp_lifetime_hours=1,
            dataset_config=self.dataset_config
        )

        # Setup result tracking
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.results_file = self.config.RESULTS_DIR / f"venuss_evaluation_{model_name}_{dataset}_{timestamp}.csv"
        self.progress_file = self.config.RESULTS_DIR / f"evaluation_progress_{model_name}_{dataset}.json"

        # Load or initialize progress
        self.progress = self._load_progress() if resume else self._initialize_progress()

        print(f"VENUSS Evaluator initialized:")
        print(f"  Model: {model_name}")
        print(f"  Dataset: {dataset}")
        print(f"  Questions: {len(self.config.QUESTIONS)}")
        print(f"  Scenarios: {len(self.annotations)}")
        print(f"  Results: {self.results_file}")

    def _create_interface(self):
        """Create appropriate LLM interface based on provider"""
        provider = self.model_config.provider

        if provider == "openai":
            return OpenAIInterface(self.model_config)
        elif provider == "anthropic":
            return AnthropicInterface(self.model_config)
        elif provider == "google":
            return GoogleInterface(self.model_config)
        elif provider == "qwen":
            return QwenInterface(self.model_config)
        elif provider == "huggingface":
            return HuggingFaceInterface(self.model_config)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def _load_system_prompt(self) -> str:
        """Load system prompt from evaluation directory"""
        prompt_file = Path(__file__).parent / "system_prompt.txt"
        if prompt_file.exists():
            with open(prompt_file, 'r') as f:
                return f.read().strip()
        else:
            # Create default system prompt
            return self._create_default_system_prompt()

    def _create_default_system_prompt(self) -> str:
        """Create dataset-specific system prompt"""
        if self.dataset == 'covla':
            focus = "behavioral dynamics such as vehicle movement, direction changes, acceleration patterns, and interactions with other vehicles"
        else:  # hsd
            focus = "environmental context such as weather conditions, road types, infrastructure, traffic density, and overall driving conditions"

        return f"""You are an expert in analyzing driving scenarios from dashboard camera footage.
Your task is to carefully examine the provided image(s) and answer questions about {focus}.

Instructions:
1. Analyze the image(s) carefully, paying attention to temporal sequences if multiple frames are shown
2. Focus on {focus}
3. Answer each question by selecting the most appropriate option (A, B, C, D, or E when available)
4. If you cannot determine the answer from the available visual information, select "None of the above / Do not apply"
5. Base your answers solely on what you can observe in the image(s)

Please be precise and systematic in your analysis."""

    def _load_annotations(self) -> Dict:
        """Load scenario annotations"""
        if not self.config.ANNOTATIONS_FILE.exists():
            raise FileNotFoundError(f"Annotations file not found: {self.config.ANNOTATIONS_FILE}")

        with open(self.config.ANNOTATIONS_FILE, 'r') as f:
            annotations = json.load(f)

        # Ensure annotations is a list
        if isinstance(annotations, dict) and 'annotations' in annotations:
            return annotations['annotations']
        elif isinstance(annotations, list):
            return annotations
        else:
            raise ValueError(f"Invalid annotations format in {self.config.ANNOTATIONS_FILE}")

    def _initialize_progress(self) -> Dict:
        """Initialize new evaluation progress"""
        return {
            "model_name": self.model_name,
            "dataset": self.dataset,
            "start_time": datetime.now().isoformat(),
            "total_evaluations": 0,
            "successful_evaluations": 0,
            "failed_evaluations": 0,
            "current_phase": None,
            "completed_configs": [],
            "current_config": None,
            "current_config_progress": 0
        }

    def _load_progress(self) -> Dict:
        """Load existing progress or create new"""
        if self.progress_file.exists():
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        else:
            return self._initialize_progress()

    def _save_progress(self):
        """Save current progress to file"""
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)

    def evaluate_configuration(self, config_name: str, resolution_level: int,
                             sample_size: int, save_images: bool = False) -> Dict:
        """
        Evaluate a specific configuration

        Args:
            config_name: Grid configuration (e.g., "03x03_500ms")
            resolution_level: Resolution level (1-6)
            sample_size: Number of evaluations to perform
            save_images: Whether to save generated collages

        Returns:
            Dictionary with evaluation results
        """
        print(f"\nEvaluating configuration: {config_name}")
        print(f"   Resolution level: {resolution_level}")
        print(f"   Sample size: {sample_size}")
        print(f"   Dataset: {self.dataset}")

        # Parse configuration
        grid_str, interval = config_name.split('_')
        rows, cols = map(int, grid_str.split('x'))

        # Get resolution
        resolution = self.config.RESOLUTION_LEVELS[resolution_level - 1].resolution

        # Create evaluation plan
        evaluation_plan = self._create_evaluation_plan(sample_size)

        results = []
        successful = 0
        failed = 0

        # Update progress tracking
        self.progress["current_config"] = config_name
        self.progress["current_config_progress"] = 0
        self._save_progress()

        for i, evaluation_item in enumerate(tqdm(evaluation_plan, desc=f"Evaluating {config_name}")):
            try:
                # Generate collage on-demand
                collage_path = self.collage_manager.create_collage(
                    video_name=evaluation_item['video_name'],
                    start_frame=evaluation_item['start_frame'],
                    grid_config=(rows, cols),
                    interval=interval,
                    resolution=resolution,
                    save_to_disk=save_images
                )

                if not collage_path or not Path(collage_path).exists():
                    print(f"Failed to generate collage for {evaluation_item['video_name']}")
                    failed += 1
                    continue

                # Evaluate with VLM
                eval_result = self._evaluate_single_image(
                    collage_path,
                    evaluation_item,
                    config_name,
                    resolution_level
                )

                if eval_result:
                    results.append(eval_result)
                    successful += 1
                else:
                    failed += 1

                # Update progress
                self.progress["current_config_progress"] = i + 1
                self.progress["total_evaluations"] += 1
                self.progress["successful_evaluations"] += (1 if eval_result else 0)
                self.progress["failed_evaluations"] += (1 if not eval_result else 0)

                if (i + 1) % self.config.PROGRESS_SAVE_INTERVAL == 0:
                    self._save_progress()
                    self._save_results_batch(results[-self.config.PROGRESS_SAVE_INTERVAL:])

                # Rate limiting
                time.sleep(self.model_config.rate_limit_delay)

            except Exception as e:
                print(f"Error in evaluation {i}: {e}")
                failed += 1
                continue

        # Mark configuration as completed
        self.progress["completed_configs"].append(config_name)
        self._save_progress()

        # Save final results
        if results:
            self._save_results_batch(results)

        evaluation_summary = {
            'config_name': config_name,
            'resolution_level': resolution_level,
            'total_evaluations': len(evaluation_plan),
            'successful_evaluations': successful,
            'failed_evaluations': failed,
            'success_rate': successful / len(evaluation_plan) if evaluation_plan else 0,
            'results': results
        }

        print(f"Configuration {config_name} completed:")
        print(f"   Success rate: {evaluation_summary['success_rate']:.1%}")
        print(f"   Successful: {successful}")
        print(f"   Failed: {failed}")

        return evaluation_summary

    def _create_evaluation_plan(self, sample_size: int) -> List[Dict]:
        """
        Create randomized evaluation plan

        Args:
            sample_size: Number of evaluations to generate

        Returns:
            List of evaluation items with video and frame information
        """
        # Get available scenarios from frame metadata
        available_scenarios = list(self.frame_metadata.keys())

        if not available_scenarios:
            raise ValueError("No scenarios found in frame metadata")

        evaluation_plan = []

        for _ in range(sample_size):
            # Randomly select a scenario
            video_name = random.choice(available_scenarios)
            video_data = self.frame_metadata[video_name]

            # Randomly select a start frame within the valid range
            max_frame = int(video_data['validated_end_frame']) - 10  # Leave room for sequence
            start_frame = random.randint(int(video_data['validated_start_frame']), max(int(video_data['validated_start_frame']), max_frame))

            # Get corresponding annotation if available
            annotation = None
            for ann in self.annotations:
                if ann.get('video_name') == video_name or ann.get('scenario') in video_name:
                    annotation = ann
                    break

            evaluation_plan.append({
                'video_name': video_name,
                'start_frame': start_frame,
                'annotation': annotation,
                'scenario_id': annotation.get('scenario', 'unknown') if annotation else 'unknown'
            })

        return evaluation_plan

    def _evaluate_single_image(self, image_path: str, evaluation_item: Dict,
                              config_name: str, resolution_level: int) -> Optional[Dict]:
        """
        Evaluate a single image with the VLM

        Args:
            image_path: Path to the collage image
            evaluation_item: Evaluation metadata
            config_name: Configuration name
            resolution_level: Resolution level

        Returns:
            Evaluation result dictionary or None if failed
        """
        try:
            # Prepare questions for this dataset
            questions_text = self._format_questions()

            # Create prompt
            prompt = f"""Please analyze the provided driving scenario image and answer the following questions:

{questions_text}

Please provide your answers in the format:
1. [Your answer choice]
2. [Your answer choice]
...

Base your answers solely on what you can observe in the image."""

            # Query the model
            response = self.llm_interface.evaluate_image(
                image_path=image_path,
                system_prompt=self.system_prompt,
                user_prompt=prompt
            )

            if not response.success:
                return None

            # Parse response
            parsed_answers = self._parse_response(response.raw_response)

            # Create result record
            result = {
                'timestamp': datetime.now().isoformat(),
                'model_name': self.model_name,
                'dataset': self.dataset,
                'config_name': config_name,
                'resolution_level': resolution_level,
                'video_name': evaluation_item['video_name'],
                'start_frame': evaluation_item['start_frame'],
                'scenario_id': evaluation_item['scenario_id'],
                'image_path': image_path,
                'raw_response': response.raw_response,
                'success': len(parsed_answers) == len(self.config.QUESTIONS)
            }

            # Add individual question results
            for i, question in enumerate(self.config.QUESTIONS):
                answer_key = f"q{i+1}_{question['id']}"
                if i < len(parsed_answers):
                    result[answer_key] = parsed_answers[i]
                else:
                    result[answer_key] = "no_answer"

            return result

        except Exception as e:
            print(f"Error evaluating image {image_path}: {e}")
            return None

    def _format_questions(self) -> str:
        """Format questions for the prompt"""
        questions_text = ""
        for i, question in enumerate(self.config.QUESTIONS):
            questions_text += f"{i+1}. {question['question']}\n"
            for option in question['options']:
                questions_text += f"   {option}\n"
            questions_text += "\n"
        return questions_text

    def _parse_response(self, response: str) -> List[str]:
        """Parse VLM response to extract answers"""
        answers = []
        lines = response.strip().split('\n')

        for line in lines:
            line = line.strip()
            # Look for numbered answers
            if line and (line[0].isdigit() or line.startswith(('A.', 'B.', 'C.', 'D.', 'E.'))):
                # Extract the letter choice
                for letter in ['A', 'B', 'C', 'D', 'E']:
                    if letter in line.upper():
                        answers.append(letter)
                        break

        return answers

    def _save_results_batch(self, results: List[Dict]):
        """Save a batch of results to CSV"""
        if not results:
            return

        # Create DataFrame
        df = pd.DataFrame(results)

        # Write to CSV (append if file exists)
        if self.results_file.exists():
            df.to_csv(self.results_file, mode='a', header=False, index=False)
        else:
            df.to_csv(self.results_file, index=False)

    def get_status(self) -> Dict:
        """Get current evaluation status"""
        return {
            'model_name': self.model_name,
            'dataset': self.dataset,
            'total_evaluations': self.progress.get('total_evaluations', 0),
            'successful_evaluations': self.progress.get('successful_evaluations', 0),
            'failed_evaluations': self.progress.get('failed_evaluations', 0),
            'success_rate': (self.progress.get('successful_evaluations', 0) /
                           max(1, self.progress.get('total_evaluations', 1))),
            'current_phase': self.progress.get('current_phase'),
            'current_config': self.progress.get('current_config'),
            'completed_configs': self.progress.get('completed_configs', []),
            'results_file': str(self.results_file)
        }

    def cleanup(self):
        """Cleanup resources"""
        self.collage_manager.cleanup()
        print(f"Evaluation cleanup completed for {self.model_name} on {self.dataset}")


# System prompt creation utility
def create_system_prompt():
    """Create the system prompt file if it doesn't exist"""
    prompt_file = Path(__file__).parent / "system_prompt.txt"
    if not prompt_file.exists():
        prompt_content = """You are an expert in analyzing driving scenarios from dashboard camera footage.
Your task is to carefully examine the provided image(s) and answer questions about driving behavior and environmental context.

Instructions:
1. Analyze the image(s) carefully, paying attention to temporal sequences if multiple frames are shown
2. Focus on both vehicle behavior (movement, acceleration, turning) and environmental factors (weather, road conditions, infrastructure)
3. Answer each question by selecting the most appropriate option (A, B, C, D, or E when available)
4. If you cannot determine the answer from the available visual information, select "None of the above / Do not apply"
5. Base your answers solely on what you can observe in the image(s)

Please be precise and systematic in your analysis."""

        with open(prompt_file, 'w') as f:
            f.write(prompt_content)
        print(f"Created system prompt at {prompt_file}")


if __name__ == "__main__":
    # Create system prompt if it doesn't exist
    create_system_prompt()
    print("VENUSS Multi-Dataset Evaluator initialized")