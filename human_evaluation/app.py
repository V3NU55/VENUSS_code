#!/usr/bin/env python3
"""
VENUSS Human Evaluation Interface

Multi-dataset Flask web application for collecting human performance baselines
on driving scenario understanding tasks. Supports both CoVLA (behavioral dynamics)
and Honda Scenes (environmental classification) datasets with on-demand collage generation.
"""

from flask import Flask, render_template, request, jsonify, send_file, session, redirect, url_for, send_from_directory
import json
import os
import pandas as pd
from datetime import datetime, timedelta
import csv
import random
import re
import secrets
import sys
from pathlib import Path
from typing import Dict, List, Optional
import tempfile
import io
import subprocess

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from config.datasets import get_dataset_config
from utils.collage_manager import CollageManager
from utils.gif_manager import GifManager
from utils.video_manager import VideoManager
from utils.frame_extractor import load_frame_metadata
from utils.media_buffer import MediaBufferManager

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

# Configure session
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=2)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SECURE'] = True  # Enable when using HTTPS
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

@app.before_request
def make_session_permanent():
    session.permanent = False

# Dataset-specific question sets - Questions are loaded from annotations
# Global cache for loaded questions
_QUESTIONS_CACHE = {}

def get_questions_for_dataset(dataset: str) -> List[Dict]:
    """Load questions from scenario annotations file.

    Questions must come from the dataset preparation pipeline, not hardcoded.
    This ensures consistency between VLM evaluation and human evaluation.
    """
    if dataset in _QUESTIONS_CACHE:
        return _QUESTIONS_CACHE[dataset]

    config = get_dataset_config(dataset)
    annotations_file = config['scenario_annotations_file']

    if not annotations_file.exists():
        raise FileNotFoundError(
            f"\n{'='*70}\n"
            f"ERROR: Required file not found\n"
            f"{'='*70}\n\n"
            f"File: {annotations_file}\n\n"
            f"The scenario annotations file is required for human evaluation.\n"
            f"Please run the dataset preparation pipeline first:\n\n"
            f"For {dataset.upper()}:\n"
            f"  python scripts/generate_annotations.py --dataset {dataset}\n"
            f"\n"
            f"For HSD human evaluation, also run:\n"
            f"  python scripts/generate_smart_hsd_intervals.py --output-size 100\n\n"
            f"{'='*70}\n"
        )

    with open(annotations_file, 'r') as f:
        data = json.load(f)

    # Handle different annotation formats
    if isinstance(data, dict) and 'annotations' in data:
        annotations = data['annotations']
    elif isinstance(data, list):
        annotations = data
    else:
        raise ValueError(f"Unexpected annotation file format in {annotations_file}")

    if not annotations:
        raise ValueError(f"No annotations found in {annotations_file}")

    # Extract questions from first annotation (all have same structure)
    first_annotation = annotations[0]

    if 'questions' not in first_annotation:
        raise ValueError(f"No 'questions' field found in {dataset} annotations")

    questions = first_annotation['questions']
    _QUESTIONS_CACHE[dataset] = questions
    return questions

# Resolution levels for progressive evaluation
RESOLUTION_LEVELS = [
    {"value": "160x90", "name": "160x90 (Very Low)", "level": 0},
    {"value": "320x180", "name": "320x180 (Low)", "level": 1},
    {"value": "480x270", "name": "480x270 (Medium)", "level": 2},
    {"value": "640x360", "name": "640x360 (High)", "level": 3},
    {"value": "960x540", "name": "960x540 (Very High)", "level": 4},
]

EVALUATIONS_PER_RESOLUTION = 108  # CoVLA has 108 unique scenarios

class HumanEvaluationManager:
    """Manages human evaluation sessions with on-demand collage generation"""

    def __init__(self, dataset: str):
        self.dataset = dataset
        self.config = get_dataset_config(dataset)

        # Initialize collage manager
        self.collage_manager = CollageManager(
            storage_mode='temp',
            temp_lifetime_hours=2,
            dataset_config=self.config
        )

        # Initialize GIF manager
        self.gif_manager = GifManager(
            storage_mode='temp',
            temp_lifetime_hours=2,
            dataset_config=self.config
        )

        # Initialize Video manager
        self.video_manager = VideoManager(
            storage_mode='temp',
            temp_lifetime_hours=2,
            dataset_config=self.config
        )

        # Load dataset components
        self.frame_metadata = self._load_frame_metadata()
        self.annotations = self._load_annotations()

        # Results directory
        self.results_dir = Path(__file__).parent / "results" / dataset
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _load_frame_metadata(self) -> Dict:
        """Load frame metadata and index by video name"""
        metadata_file = self.config['frame_metadata_file']
        frame_metadata_list = load_frame_metadata(metadata_file)
        return {item['video_name']: item for item in frame_metadata_list}

    def _load_annotations(self) -> Dict:
        """Load scenario annotations"""
        annotations_file = self.config['scenario_annotations_file']

        if not annotations_file.exists():
            return {}

        with open(annotations_file, 'r') as f:
            data = json.load(f)

        # Handle different annotation formats
        if isinstance(data, dict) and 'annotations' in data:
            annotations = data['annotations']
        elif isinstance(data, list):
            annotations = data
        else:
            return {}

        # Index by scenario
        annotations_dict = {}
        for ann in annotations:
            scenario = ann.get('scenario', ann.get('video_name', 'unknown'))
            annotations_dict[scenario] = ann

        return annotations_dict

    def generate_evaluation_plan(self, resolution: str, presentation_mode: str = 'collage') -> List[Dict]:
        """Generate evaluation plan

        For HSD: Requires curated interval list (must be generated via prep scripts)
        For CoVLA: Uses frame metadata to generate evaluation combinations
        """
        # For HSD, load curated intervals (required - will raise error if not found)
        if self.dataset == 'hsd':
            curated_plan = self._load_curated_intervals(resolution, presentation_mode)
            print(f"Using curated interval list: {len(curated_plan)} intervals")
            return curated_plan

        # For CoVLA: Generate combinations from frame metadata
        combinations = self._generate_frame_interval_combinations()
        random.shuffle(combinations)

        evaluation_plan = []
        used_scenarios = set()  # Track which scenarios have been used
        failed_scenarios = {}  # Track scenarios that failed with specific combinations

        # First pass: Try to match each combination with a unique scenario
        for combination in combinations:
            valid_item = self._find_valid_item_for_combination(combination, resolution, used_scenarios)
            if valid_item:
                evaluation_plan.append(valid_item)
                used_scenarios.add(valid_item['scenario'])

            if len(evaluation_plan) >= EVALUATIONS_PER_RESOLUTION:
                break

        # Second pass: If we didn't reach target, try to cover remaining unique scenarios
        # with alternative combinations (smaller grids or different intervals)
        if len(evaluation_plan) < EVALUATIONS_PER_RESOLUTION:
            print(f"First pass: {len(evaluation_plan)} items. Trying to cover more scenarios...")

            # Get all unique scenarios from metadata
            all_scenarios = set(data.get('scenario', 'unknown') for data in self.frame_metadata.values())
            missing_scenarios = all_scenarios - used_scenarios

            # Generate simpler combinations that require fewer frames
            # Ordered from simplest (least frames) to more complex
            simple_combinations = [
                {'frames': '01x01', 'interval': '500ms', 'grid_config': (1, 1), 'interval_str': '500ms'},  # 10 frames
                {'frames': '01x02', 'interval': '100ms', 'grid_config': (1, 2), 'interval_str': '100ms'},  # 4 frames
                {'frames': '01x02', 'interval': '200ms', 'grid_config': (1, 2), 'interval_str': '200ms'},  # 8 frames
                {'frames': '01x02', 'interval': '300ms', 'grid_config': (1, 2), 'interval_str': '300ms'},  # 12 frames
                {'frames': '01x02', 'interval': '500ms', 'grid_config': (1, 2), 'interval_str': '500ms'},  # 20 frames
                {'frames': '01x03', 'interval': '100ms', 'grid_config': (1, 3), 'interval_str': '100ms'},  # 6 frames
                {'frames': '01x03', 'interval': '200ms', 'grid_config': (1, 3), 'interval_str': '200ms'},  # 12 frames
                {'frames': '01x03', 'interval': '500ms', 'grid_config': (1, 3), 'interval_str': '500ms'},  # 30 frames
            ]

            # Try to find items for missing scenarios using simpler combinations
            for scenario in missing_scenarios:
                for combination in simple_combinations:
                    # Temporarily allow this scenario
                    valid_item = self._find_valid_item_for_specific_scenario(
                        combination, resolution, scenario
                    )
                    if valid_item:
                        evaluation_plan.append(valid_item)
                        used_scenarios.add(scenario)
                        break  # Found a valid combination for this scenario

                if len(evaluation_plan) >= EVALUATIONS_PER_RESOLUTION:
                    break

        print(f"Generated evaluation plan with {len(evaluation_plan)} items covering {len(used_scenarios)} unique scenarios for {self.dataset} at {resolution}")
        return evaluation_plan

    def _load_curated_intervals(self, resolution: str, presentation_mode: str = 'collage') -> Optional[List[Dict]]:
        """Load curated HSD interval list if available.

        Returns list of evaluation items or None if file not found.

        For collage mode, generates varied grid configurations like CoVLA.
        For video/GIF modes, uses single frame grid (1, 1).
        """
        # Check for curated intervals file
        curated_file = self.config['output_base'] / 'evaluation_intervals_100.json'

        if not curated_file.exists():
            raise FileNotFoundError(
                f"\n{'='*70}\n"
                f"ERROR: Required file not found\n"
                f"{'='*70}\n\n"
                f"File: {curated_file}\n\n"
                f"The HSD curated intervals file is required for human evaluation.\n"
                f"Please run the dataset preparation pipeline first:\n\n"
                f"  python scripts/generate_smart_hsd_intervals.py --output-size 100\n\n"
                f"This file contains intelligently selected intervals with maximum\n"
                f"diversity across HSD annotation categories.\n\n"
                f"{'='*70}\n"
            )

        try:
            import json
            with open(curated_file, 'r') as f:
                intervals = json.load(f)

            print("\n" + "="*70)
            print("✓ USING CURATED INTERVALS")
            print("="*70)
            print(f"Loaded {len(intervals)} curated intervals")
            print(f"Source: {curated_file.name}")
            print("These intervals were intelligently selected for maximum diversity")
            print("across HSD annotation categories.")
            print("="*70 + "\n")

            # Generate varied grid configurations for collage and GIF modes
            if presentation_mode in ['collage', 'gif']:
                # Generate grid configurations matching CoVLA pattern
                # Single-row grids only (1x1 through 1x10) for human evaluation
                grid_configs = []

                # 1x1 through 1x10 (10 configurations)
                for frames in range(1, 11):
                    grid_configs.append((1, frames))

                # Repeat the pattern to match 100 intervals
                # We have 10 unique single-row configs
                grid_configs = (grid_configs * 10)[:len(intervals)]

                print(f"[HSD {presentation_mode.upper()}] Generated {len(grid_configs)} single-row grid configurations (matching CoVLA)")
            else:
                # For video mode, use single frame grid
                grid_configs = [(1, 1)] * len(intervals)
                print(f"[HSD {presentation_mode.upper()}] Using single frame grid (1, 1)")

            # Convert curated intervals to evaluation items
            evaluation_plan = []
            for idx, interval in enumerate(intervals):
                start_frame = interval['start_frame']
                end_frame = interval['end_frame']
                fps = interval.get('fps', 25.0)

                # Truncate videos longer than 10 seconds to first 10 seconds
                duration_seconds = (end_frame - start_frame) / fps
                if duration_seconds > 10.0:
                    # Limit to first 10 seconds
                    frames_for_10s = int(10.0 * fps)
                    end_frame = start_frame + frames_for_10s
                    print(f"[{self.dataset.upper()}] Truncating interval {interval['video_name']} from {duration_seconds:.1f}s to 10.0s (frames {start_frame}-{end_frame})")

                # Get grid config for this interval
                grid_config = grid_configs[idx]

                eval_item = {
                    'video_name': interval['video_name'],
                    'scenario': interval['scenario'],
                    'start_frame': start_frame,
                    'end_frame': end_frame,
                    'grid_config': grid_config,
                    'interval': '500ms',  # Use 500ms for frame sampling
                    'resolution': resolution,
                    'scenario_id': interval.get('scenario_id', 0)
                }

                # Add annotation if available
                annotation = self.annotations.get(interval['scenario'], {})
                if annotation:
                    eval_item['annotation'] = annotation

                evaluation_plan.append(eval_item)

            return evaluation_plan

        except Exception as e:
            print("\n" + "="*70)
            print("⚠️  ERROR LOADING CURATED INTERVALS")
            print("="*70)
            print(f"File exists but failed to load: {curated_file}")
            print(f"Error: {e}")
            print("\nFalling back to standard evaluation plan generation...")
            print("="*70 + "\n")
            return None

    def _generate_frame_interval_combinations(self) -> List[Dict]:
        """Generate all frame/interval combinations

        Generates 108 combinations to match CoVLA's 108 unique scenarios:
        - 10 frames × 10 intervals = 100 combinations
        - Plus 8 more with varying frame counts = 8 combinations
        Total: 108 combinations

        Note: Single-frame GIFs only use 500ms interval (GifManager optimization)
        """
        combinations = []

        # Frame amounts: 1x1 to 1x10
        for frames in range(1, 11):
            # Time intervals: 100ms to 1000ms in 100ms steps (10 intervals)
            for interval in range(100, 1100, 100):
                # Single-frame GIFs only use 500ms interval (GifManager optimization)
                if frames == 1 and interval != 500:
                    continue

                combinations.append({
                    'frames': f'01x{frames:02d}',
                    'interval': f'{interval}ms',
                    'grid_config': (1, frames),
                    'interval_str': f'{interval}ms'
                })

        # Add 8 more combinations to reach 108 total
        # Use 2-9 frames with 500ms interval
        for frames in range(2, 10):  # 2-9 frames (8 combinations)
            combinations.append({
                'frames': f'01x{frames:02d}',
                'interval': '500ms',
                'grid_config': (1, frames),
                'interval_str': '500ms'
            })

        return combinations

    def _find_valid_item_for_specific_scenario(self, combination: Dict, resolution: str, target_scenario: str) -> Optional[Dict]:
        """Find a valid video/frame combination for a specific scenario

        Similar to _find_valid_item_for_combination but targets a specific scenario
        instead of avoiding used scenarios.

        Args:
            combination: Frame/interval combination to use
            resolution: Target resolution
            target_scenario: The specific scenario to find a video for

        Returns:
            Dict with evaluation item or None if not found
        """
        available_videos = list(self.frame_metadata.keys())
        random.shuffle(available_videos)

        for video_name in available_videos:
            video_data = self.frame_metadata[video_name]

            # Skip invalid videos
            if not video_data.get('valid', True):
                continue

            # Find corresponding scenario
            scenario = video_data.get('scenario', 'unknown')

            # Only use videos with the target scenario
            if scenario != target_scenario:
                continue

            # For video mode: use the full video range (start to end)
            # For collage/gif: we use start_frame + interval, so we just use validated_start_frame
            start_frame = int(video_data['validated_start_frame'])
            end_frame = int(video_data['validated_end_frame'])

            # Validate that we have a reasonable video length (at least 1 frame)
            if end_frame <= start_frame:
                continue

            # Truncate videos longer than 10 seconds to first 10 seconds (both datasets)
            fps = float(video_data.get('fps', 25.0))
            duration_seconds = (end_frame - start_frame) / fps

            if duration_seconds > 10.0:
                # Limit to first 10 seconds
                frames_for_10s = int(10.0 * fps)
                end_frame = start_frame + frames_for_10s
                print(f"[{self.dataset.upper()}] Truncating video {interval['video_name']} from {duration_seconds:.1f}s to 10.0s (frames {start_frame}-{end_frame})")

            # Validate that video segment has enough frames for the combination
            rows, cols = combination['grid_config']
            total_frames_needed = rows * cols

            # Get frame skip from interval
            interval_to_skip = {
                '100ms': 1, '200ms': 3, '300ms': 5, '400ms': 7, '500ms': 9,
                '600ms': 11, '700ms': 13, '800ms': 15, '900ms': 17, '1000ms': 19
            }
            frame_skip = interval_to_skip.get(combination['interval_str'], 9)
            frames_required = total_frames_needed * (frame_skip + 1)
            frames_available = end_frame - start_frame

            if frames_available < frames_required:
                # Not enough frames for this combination, try next video
                continue

            annotation = self.annotations.get(scenario, {})

            return {
                'video_name': video_name,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'grid_config': combination['grid_config'],
                'interval': combination['interval_str'],
                'resolution': resolution,
                'scenario': scenario,
                'annotation': annotation,
                'combination_info': combination
            }

        return None

    def _find_alternative_video_for_scenario(self, scenario: str, used_videos: set) -> Optional[Dict]:
        """Find an alternative video for a given scenario

        Args:
            scenario: The scenario description to find alternative for
            used_videos: Set of video names already used

        Returns:
            Dict with video_name, start_frame, end_frame, or None if no alternative found
        """
        alternatives = []

        for video_name, video_data in self.frame_metadata.items():
            # Skip if video already used
            if video_name in used_videos:
                continue

            # Skip invalid videos
            if not video_data.get('valid', True):
                continue

            # Check if this video has the target scenario
            if video_data.get('scenario') != scenario:
                continue

            start_frame = int(video_data['validated_start_frame'])
            end_frame = int(video_data['validated_end_frame'])

            # Must have valid length
            if end_frame > start_frame:
                alternatives.append({
                    'video_name': video_name,
                    'start_frame': start_frame,
                    'end_frame': end_frame,
                    'length': end_frame - start_frame
                })

        # Return the longest alternative (most content)
        if alternatives:
            alternatives.sort(key=lambda x: x['length'], reverse=True)
            return alternatives[0]

        return None

    def _find_valid_item_for_combination(self, combination: Dict, resolution: str, used_scenarios: set) -> Optional[Dict]:
        """Find a valid video/frame combination for the given parameters

        Args:
            combination: Frame/interval combination to use
            resolution: Target resolution
            used_scenarios: Set of scenarios already used (to ensure uniqueness)
        """
        available_videos = list(self.frame_metadata.keys())
        random.shuffle(available_videos)

        # First pass: try to find unused scenario with valid video length
        for video_name in available_videos:
            video_data = self.frame_metadata[video_name]

            # Skip invalid videos
            if not video_data.get('valid', True):
                continue

            # Find corresponding annotation
            scenario = video_data.get('scenario', 'unknown')

            # Skip if this scenario has already been used
            if scenario in used_scenarios:
                continue

            # For video mode: use the full video range (start to end)
            # For collage/gif: we use start_frame + interval, so we just use validated_start_frame
            start_frame = int(video_data['validated_start_frame'])
            end_frame = int(video_data['validated_end_frame'])

            # Validate that we have a reasonable video length (at least 1 frame)
            if end_frame <= start_frame:
                # Try to find an alternative video for this scenario
                alternative = self._find_alternative_video_for_scenario(scenario, used_videos=set())
                if alternative:
                    start_frame = alternative['start_frame']
                    end_frame = alternative['end_frame']
                    video_name = alternative['video_name']
                    video_data = self.frame_metadata[video_name]
                else:
                    # No valid video for this scenario, skip it
                    continue

            # Truncate videos longer than 10 seconds to first 10 seconds (both datasets)
            fps = float(video_data.get('fps', 25.0))
            duration_seconds = (end_frame - start_frame) / fps

            if duration_seconds > 10.0:
                # Limit to first 10 seconds
                frames_for_10s = int(10.0 * fps)
                end_frame = start_frame + frames_for_10s
                print(f"[{self.dataset.upper()}] Truncating video {video_name} from {duration_seconds:.1f}s to 10.0s (frames {start_frame}-{end_frame})")

            # Validate that video segment has enough frames for the combination
            # Calculate required frames based on grid_config and interval
            rows, cols = combination['grid_config']
            total_frames_needed = rows * cols

            # Get frame skip from interval (matches CollageManager.TIME_INTERVALS)
            interval_to_skip = {
                '100ms': 1, '200ms': 3, '300ms': 5, '400ms': 7, '500ms': 9,
                '600ms': 11, '700ms': 13, '800ms': 15, '900ms': 17, '1000ms': 19
            }
            frame_skip = interval_to_skip.get(combination['interval_str'], 9)
            frames_required = total_frames_needed * (frame_skip + 1)
            frames_available = end_frame - start_frame

            if frames_available < frames_required:
                # Not enough frames for this combination, skip this video
                continue

            annotation = self.annotations.get(scenario, {})

            return {
                'video_name': video_name,
                'start_frame': start_frame,
                'end_frame': end_frame,  # Add end_frame for video mode
                'grid_config': combination['grid_config'],
                'interval': combination['interval_str'],
                'resolution': resolution,
                'scenario': scenario,
                'annotation': annotation,
                'combination_info': combination
            }

        return None

    def generate_collage(self, eval_item: Dict) -> Optional[str]:
        """Generate collage for evaluation item and return temporary path"""
        print(f"[DEBUG] generate_collage called for {eval_item.get('video_name')}")
        sys.stdout.flush()
        try:
            # Parse resolution
            width, height = map(int, eval_item['resolution'].split('x'))
            resolution = (width, height)
            print(f"[DEBUG] Resolution parsed: {resolution}")
            sys.stdout.flush()

            # Debug: Check if collage_manager has dataset_config
            if not hasattr(self.collage_manager, 'dataset_config') or not self.collage_manager.dataset_config:
                print(f"ERROR: CollageManager.dataset_config is None!")
                print(f"  Manager exists: {self.collage_manager is not None}")
                print(f"  Has attribute: {hasattr(self.collage_manager, 'dataset_config')}")
                if hasattr(self.collage_manager, 'dataset_config'):
                    print(f"  Value: {self.collage_manager.dataset_config}")
                print(f"  Self.config: {self.config}")
                sys.stdout.flush()
                return None

            # Generate collage
            print(f"[DEBUG] Calling create_collage with grid_config={eval_item['grid_config']}, interval={eval_item['interval']}")
            sys.stdout.flush()

            collage_path = self.collage_manager.create_collage(
                video_name=eval_item['video_name'],
                start_frame=eval_item['start_frame'],
                grid_config=eval_item['grid_config'],
                interval=eval_item['interval'],
                resolution=resolution,
                save_to_disk=False  # Use memory/temp storage
            )

            print(f"[DEBUG] create_collage returned: {collage_path}")
            sys.stdout.flush()
            return collage_path

        except Exception as e:
            print(f"Error generating collage: {e}")
            import traceback
            traceback.print_exc()
            return None

    def generate_gif(self, eval_item: Dict) -> Optional[str]:
        """Generate GIF for evaluation item and return temporary path"""
        try:
            # Calculate number of frames from grid config
            rows, cols = eval_item['grid_config']
            num_frames = rows * cols

            # Generate GIF
            gif_path = self.gif_manager.create_gif(
                video_name=eval_item['video_name'],
                start_frame=eval_item['start_frame'],
                num_frames=num_frames,
                interval=eval_item['interval']
            )

            return gif_path

        except Exception as e:
            print(f"Error generating GIF: {e}")
            import traceback
            traceback.print_exc()
            return None

    def generate_video_clip(self, eval_item: Dict) -> Optional[str]:
        """Generate video clip for evaluation item and return temporary path"""
        try:
            # Get metadata for FPS
            metadata = self.frame_metadata.get(eval_item['video_name'])
            if not metadata:
                print(f"Warning: No metadata found for {eval_item['video_name']}, using default FPS")
                fps = 20.0  # Default for CoVLA
            else:
                fps = float(metadata.get('fps', 20.0))

            # Generate video clip
            video_path = self.video_manager.create_video_clip(
                video_name=eval_item['video_name'],
                start_frame=eval_item['start_frame'],
                end_frame=eval_item['end_frame'],
                fps=fps
            )

            return video_path

        except Exception as e:
            print(f"Error generating video clip: {e}")
            import traceback
            traceback.print_exc()
            return None

    def find_alternative_scene(self, current_eval: Dict, used_videos: List[str]) -> Optional[Dict]:
        """
        Find an alternative video segment for the same scenario.

        Args:
            current_eval: Current evaluation item
            used_videos: List of video names already tried for this position

        Returns:
            Alternative evaluation item with different video, or None if no alternatives
        """
        try:
            target_scenario = current_eval['scenario']

            # Find all videos with the same scenario
            alternatives = []
            for video_name, metadata in self.frame_metadata.items():
                if video_name not in used_videos and metadata.get('scenario') == target_scenario:
                    start_frame = int(metadata.get('validated_start_frame', metadata.get('start_frame', 0)))
                    end_frame = int(metadata.get('validated_end_frame', metadata.get('end_frame', 100)))

                    # Truncate videos longer than 10 seconds to first 10 seconds
                    fps = float(metadata.get('fps', 25.0))
                    duration_seconds = (end_frame - start_frame) / fps

                    if duration_seconds > 10.0:
                        # Limit to first 10 seconds
                        frames_for_10s = int(10.0 * fps)
                        end_frame = start_frame + frames_for_10s
                        print(f"[{self.dataset.upper()}] Truncating alternative video {video_name} from {duration_seconds:.1f}s to 10.0s (frames {start_frame}-{end_frame})")

                    alternatives.append({
                        'video_name': video_name,
                        'scenario': metadata['scenario'],
                        'start_frame': start_frame,
                        'end_frame': end_frame,
                        'grid_config': current_eval['grid_config'],  # Keep same grid config
                        'interval': current_eval['interval'],  # Keep same interval
                        'resolution': current_eval.get('resolution', '960x540'),  # Keep same resolution
                        'annotation': current_eval.get('annotation')  # Preserve annotation/ground truth
                    })

            if alternatives:
                # Return the first alternative (could be randomized if desired)
                print(f"Found {len(alternatives)} alternative(s) for scenario: {target_scenario}")
                return alternatives[0]
            else:
                print(f"No alternatives found for scenario: {target_scenario}")
                return None

        except Exception as e:
            print(f"Error finding alternative scene: {e}")
            import traceback
            traceback.print_exc()
            return None

    def save_evaluation_result(self, evaluator_id: str, eval_data: Dict):
        """Save evaluation result to CSV"""
        csv_file = self.results_dir / f"human_evaluation_results_{evaluator_id}.csv"

        # Define fixed field order to ensure consistency
        base_fields = [
            'timestamp', 'dataset', 'evaluator_id', 'presentation_mode',
            'video_name', 'scenario', 'start_frame', 'grid_config',
            'interval', 'resolution', 'evaluation_time_seconds',
            'q1_answer', 'q2_answer', 'q3_answer', 'q4_answer',
            'q5_answer', 'q6_answer', 'q7_answer', 'flag_problematic'
        ]

        # Prepare row data
        row_data = {
            'timestamp': datetime.now().isoformat(),
            'dataset': self.dataset,
            'evaluator_id': evaluator_id,
            'presentation_mode': eval_data.get('presentation_mode', 'collage'),
            'video_name': eval_data['video_name'],
            'scenario': eval_data['scenario'],
            'start_frame': eval_data['start_frame'],
            'grid_config': f"{eval_data['grid_config'][0]}x{eval_data['grid_config'][1]}",
            'interval': eval_data['interval'],
            'resolution': eval_data['resolution'],
            'evaluation_time_seconds': eval_data.get('evaluation_time', 0),
            'flag_problematic': eval_data.get('flag_problematic', False)
        }

        # Add answers
        for i, answer in enumerate(eval_data.get('answers', [])):
            row_data[f'q{i+1}_answer'] = answer

        # Add correct answers if available
        annotation = eval_data.get('annotation') or {}
        if annotation and 'ground_truth' in annotation:
            row_data['correct_answers'] = annotation['ground_truth']
            base_fields.append('correct_answers')

        # Check if file exists and read existing header
        file_exists = csv_file.exists()
        if file_exists:
            with open(csv_file, 'r') as f:
                existing_header = f.readline().strip().split(',')
            # If existing file doesn't have flag_problematic, we need to add it
            if 'flag_problematic' not in existing_header:
                # Add the column to existing file by rewriting with new header
                import pandas as pd
                df = pd.read_csv(csv_file)
                df['flag_problematic'] = False  # Default for existing rows
                df.to_csv(csv_file, index=False)
            fieldnames = base_fields
        else:
            fieldnames = base_fields

        # Write to CSV
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)

# Global manager instances
managers = {}

def get_manager(dataset: str) -> HumanEvaluationManager:
    """Get or create evaluation manager for dataset"""
    if dataset not in managers:
        managers[dataset] = HumanEvaluationManager(dataset)
    return managers[dataset]

def get_session_filename(evaluator_id: str, dataset: str, presentation_mode: str = 'collage') -> str:
    """Get session filename for evaluator, dataset, and presentation mode"""
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '', evaluator_id)
    return f'session_{safe_id}_{dataset}_{presentation_mode}.json'

def load_session(evaluator_id: str, dataset: str, presentation_mode: str = 'collage') -> Dict:
    """Load or create session for evaluator and presentation mode"""
    session_file = Path(__file__).parent / "results" / dataset / get_session_filename(evaluator_id, dataset, presentation_mode)

    if session_file.exists():
        with open(session_file, 'r') as f:
            session_data = json.load(f)
    else:
        # Special case for HUMAN_EXPERT: load custom evaluation plan
        if evaluator_id == 'HUMAN_EXPERT' and dataset == 'covla' and presentation_mode == 'video':
            custom_plan_path = Path(__file__).parent / 'custom_plans' / 'HUMAN_EXPERT_missing_videos.json'

            if custom_plan_path.exists():
                print(f"[CUSTOM PLAN] Loading HUMAN_EXPERT custom plan from {custom_plan_path}")
                with open(custom_plan_path, 'r') as f:
                    custom_plan_data = json.load(f)

                # Use the manager to get proper metadata for each video
                manager = get_manager(dataset)
                evaluation_plan = []

                for task in custom_plan_data['tasks']:
                    video_id = task['video_id']
                    scenario = task['scenario']

                    # Get proper metadata from manager's frame_metadata
                    if video_id in manager.frame_metadata:
                        metadata = manager.frame_metadata[video_id]

                        # Use validated_start_frame/validated_end_frame from metadata
                        start_frame = int(metadata['validated_start_frame'])
                        end_frame = int(metadata['validated_end_frame'])

                        # Calculate duration and FPS
                        fps = float(metadata.get('fps', 20.0))
                        duration_seconds = (end_frame - start_frame) / fps

                        # Skip videos shorter than 1 second (they can't be properly evaluated)
                        if duration_seconds < 1.0:
                            print(f"[CUSTOM PLAN] Skipping video {video_id} - too short ({duration_seconds:.2f}s < 1.0s)")
                            continue

                        # Truncate videos longer than 10 seconds to first 10 seconds
                        if duration_seconds > 10.0:
                            # Limit to first 10 seconds
                            frames_for_10s = int(10.0 * fps)
                            end_frame = start_frame + frames_for_10s
                            print(f"[CUSTOM PLAN] Truncating video {video_id} from {duration_seconds:.1f}s to 10.0s (frames {start_frame}-{end_frame})")

                        # Create evaluation plan item with proper metadata
                        eval_item = {
                            'video_name': video_id,
                            'scenario': scenario,
                            'start_frame': start_frame,
                            'end_frame': end_frame,
                            'fps': fps,  # Store FPS for correct time display
                            'grid_config': [1, 6],  # Video mode default
                            'interval': '600ms',
                            'resolution': '160x90',
                        }
                        evaluation_plan.append(eval_item)
                    else:
                        print(f"Warning: No metadata found for video {video_id}")

                session_data = {
                    'evaluator_id': evaluator_id,
                    'dataset': dataset,
                    'current_resolution_level': 0,
                    'resolution_progress': {
                        RESOLUTION_LEVELS[0]["value"]: {
                            'evaluation_plan': evaluation_plan,
                            'current_index': 0,
                            'completed': False
                        }
                    },
                    'evaluation_plan': evaluation_plan,
                    'current_index': 0,
                    'created_at': datetime.now().isoformat(),
                    'custom_plan': True,
                    'custom_plan_source': 'HUMAN_EXPERT_missing_videos'
                }

                print(f"[CUSTOM PLAN] Loaded {len(evaluation_plan)} tasks for HUMAN_EXPERT")

                # Save new session
                session_file.parent.mkdir(parents=True, exist_ok=True)
                with open(session_file, 'w') as f:
                    json.dump(session_data, f, indent=2)

                return session_data

        # Create new session with standard evaluation plan
        manager = get_manager(dataset)
        evaluation_plan = manager.generate_evaluation_plan(RESOLUTION_LEVELS[0]["value"], presentation_mode)

        session_data = {
            'evaluator_id': evaluator_id,
            'dataset': dataset,
            'current_resolution_level': 0,
            'resolution_progress': {
                RESOLUTION_LEVELS[0]["value"]: {
                    'evaluation_plan': evaluation_plan,
                    'current_index': 0,
                    'completed': False
                }
            },
            'evaluation_plan': evaluation_plan,
            'current_index': 0,
            'created_at': datetime.now().isoformat()
        }

        # Save new session
        session_file.parent.mkdir(parents=True, exist_ok=True)
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)

    return session_data

def save_session(evaluator_id: str, dataset: str, session_data: Dict, presentation_mode: str = 'collage'):
    """Save session data"""
    session_file = Path(__file__).parent / "results" / dataset / get_session_filename(evaluator_id, dataset, presentation_mode)
    session_file.parent.mkdir(parents=True, exist_ok=True)

    with open(session_file, 'w') as f:
        json.dump(session_data, f, indent=2)

@app.route('/')
def index():
    """Dataset selection page"""
    return render_template('index.html')

@app.route('/login/<dataset>')
def login(dataset):
    """Login page for specific dataset"""
    # Import here to avoid circular dependency
    from config.datasets import DATASETS

    if dataset not in DATASETS.keys():
        return redirect(url_for('index'))
    return render_template('login.html', dataset=dataset)

@app.route('/start_evaluation', methods=['POST'])
def start_evaluation():
    """Start evaluation session"""
    evaluator_id = request.form.get('evaluator_id', '').strip()
    dataset = request.form.get('dataset', 'covla')
    presentation_mode = request.form.get('presentation_mode', 'collage')

    if not evaluator_id:
        return redirect(url_for('login', dataset=dataset))

    session['evaluator_id'] = evaluator_id
    session['dataset'] = dataset
    session['presentation_mode'] = presentation_mode

    return redirect(url_for('evaluate'))

@app.route('/evaluate')
def evaluate():
    """Main evaluation interface"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')
    presentation_mode = session.get('presentation_mode', 'collage')

    print(f"[EVALUATE] Evaluator: {evaluator_id}, Dataset: {dataset}, Mode: {presentation_mode}")

    if not evaluator_id:
        return redirect(url_for('login', dataset=dataset))

    # Check mode: detect "_CHECK" suffix to review another user's answers
    check_mode = False
    original_evaluator = None
    previous_answers = None

    if evaluator_id.endswith('_CHECK'):
        check_mode = True
        original_evaluator = evaluator_id[:-6]  # Remove "_CHECK" suffix
        print(f"[CHECK MODE] Reviewing answers from: {original_evaluator}")

    # Load session
    if check_mode:
        # In check mode, load the checker's own session (which tracks review progress)
        # but use the original evaluator's evaluation plan
        check_session = load_session(evaluator_id, dataset, presentation_mode)
        original_session = load_session(original_evaluator, dataset, presentation_mode)

        # Copy the evaluation plan from the original user if this is a new check session
        if not check_session.get('evaluation_plan') or check_session.get('original_evaluator') != original_evaluator:
            check_session['evaluation_plan'] = original_session['evaluation_plan']
            check_session['current_index'] = 0
            check_session['original_evaluator'] = original_evaluator
            save_session(evaluator_id, dataset, check_session, presentation_mode)

        session_data = check_session
    else:
        session_data = load_session(evaluator_id, dataset, presentation_mode)

    print(f"[EVALUATE] Loaded session dataset: {session_data.get('dataset')}, First video: {session_data['evaluation_plan'][0]['video_name'] if session_data.get('evaluation_plan') else 'N/A'}")

    # Check if completed
    if session_data['current_index'] >= len(session_data['evaluation_plan']):
        return redirect(url_for('completed'))

    # Get current evaluation item
    current_index = session_data['current_index']
    current_eval = session_data['evaluation_plan'][current_index]

    # In check mode, load previous answers for this scenario
    if check_mode:
        previous_answers = load_previous_answers(
            original_evaluator,
            dataset,
            current_eval['video_name'],
            current_eval['start_frame']
        )
        if previous_answers:
            print(f"[CHECK MODE] Found previous answers: {previous_answers['answers']}")
        else:
            print(f"[CHECK MODE] No previous answers found for this scenario")

    # Generate media using MediaBufferManager for efficient caching/prefetching
    manager = get_manager(dataset)
    buffer = MediaBufferManager(evaluator_id, manager)

    # Get media for current item (uses cache if available)
    media_path = buffer.get_media(current_index, current_eval, presentation_mode)

    if not media_path:
        error_msg = f"Error generating {presentation_mode}"
        return error_msg, 500

    # Prefetch next item in background for smooth experience
    if current_index + 1 < len(session_data['evaluation_plan']):
        next_eval = session_data['evaluation_plan'][current_index + 1]
        buffer.prefetch_next(current_index + 1, next_eval, presentation_mode)

    # Cleanup old cached items to save disk space
    if current_index > 0:
        buffer.cleanup_old(current_index)

    # Store media path in session for serving
    session['current_media_path'] = str(media_path)

    # Get ground truth annotation (always show in check mode, otherwise only for video modes)
    ground_truth = None
    if check_mode and 'annotation' in current_eval:
        ground_truth = current_eval['annotation']
    elif presentation_mode in ['video', 'video-verify'] and 'annotation' in current_eval:
        ground_truth = current_eval['annotation']

    # Calculate progress - for HUMAN_EXPERT show total completed out of 994
    if evaluator_id == 'HUMAN_EXPERT' and dataset == 'covla' and presentation_mode == 'video':
        # Count unique video evaluations from CSV
        csv_file = manager.results_dir / f"human_evaluation_results_{evaluator_id}.csv"
        if csv_file.exists():
            import pandas as pd
            df = pd.read_csv(csv_file)
            df = df[df['presentation_mode'] == 'video']
            completed_count = df['video_name'].nunique()
        else:
            completed_count = 0
        current_progress = completed_count + 1  # +1 for the one we're about to do
        total_progress = 994  # 104 original + 890 missing
    else:
        current_progress = session_data['current_index'] + 1
        total_progress = len(session_data['evaluation_plan'])

    return render_template('evaluate.html',
                         questions=get_questions_for_dataset(dataset),
                         current_image=current_progress,
                         total_images=total_progress,
                         evaluator_id=evaluator_id,
                         dataset=dataset,
                         presentation_mode=presentation_mode,
                         eval_item=current_eval,
                         ground_truth=ground_truth,
                         check_mode=check_mode,
                         original_evaluator=original_evaluator,
                         previous_answers=previous_answers)

@app.route('/current_image')
def serve_current_image():
    """Serve the current evaluation media (collage, GIF, or video)"""
    media_path = session.get('current_media_path')

    if not media_path or not Path(media_path).exists():
        return "Media not found", 404

    # Determine MIME type based on file extension
    if media_path.endswith('.gif'):
        mimetype = 'image/gif'
    elif media_path.endswith('.mp4'):
        mimetype = 'video/mp4'
    else:
        mimetype = 'image/jpeg'

    # Add cache-control headers to prevent browser caching
    response = send_file(media_path, mimetype=mimetype)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/submit_answers', methods=['POST'])
def submit_answers():
    """Submit evaluation answers"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')
    presentation_mode = session.get('presentation_mode', 'collage')

    if not evaluator_id:
        return jsonify({'status': 'error', 'message': 'No active session'})

    # Get form data as JSON (matching original implementation)
    form_data = request.get_json()
    print(f"Received form data: {form_data}")

    # Load session
    session_data = load_session(evaluator_id, dataset, presentation_mode)

    # Check if completed
    if session_data['current_index'] >= len(session_data['evaluation_plan']):
        return jsonify({'status': 'completed'})

    current_eval = session_data['evaluation_plan'][session_data['current_index']]

    # Extract answers using the original field name pattern
    answers = []
    for i, question in enumerate(get_questions_for_dataset(dataset)):
        field_name = f"q{i+1}_{question['id']}"
        answer = form_data.get(field_name, '')
        answers.append(answer)
        print(f"Question {i+1} ({question['id']}): Looking for '{field_name}' = '{answer}'")

    evaluation_time = float(form_data.get('evaluation_time', 0))

    # Extract flag data (for problematic videos)
    flag_problematic = form_data.get('flag_problematic') == 'on'

    # Save result
    manager = get_manager(dataset)
    eval_data = {
        **current_eval,
        'answers': answers,
        'evaluation_time': evaluation_time,
        'presentation_mode': presentation_mode,
        'flag_problematic': flag_problematic
    }
    manager.save_evaluation_result(evaluator_id, eval_data)

    # Update session
    session_data['current_index'] += 1
    save_session(evaluator_id, dataset, session_data, presentation_mode)

    # Check if completed all evaluations
    if session_data['current_index'] >= len(session_data['evaluation_plan']):
        # Cleanup all cached media for this user
        MediaBufferManager.cleanup_user(evaluator_id)
        return jsonify({'status': 'completed'})
    else:
        return jsonify({'status': 'success'})

@app.route('/swap_alternative', methods=['POST'])
def swap_alternative():
    """Swap current video to an alternative scene from the same scenario"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')
    presentation_mode = session.get('presentation_mode', 'collage')

    if not evaluator_id:
        return jsonify({'status': 'error', 'message': 'No active session'})

    # Load session
    session_data = load_session(evaluator_id, dataset, presentation_mode)
    current_index = session_data['current_index']
    current_eval = session_data['evaluation_plan'][current_index]

    # Track used videos for this position
    if 'used_videos' not in session_data:
        session_data['used_videos'] = {}

    position_key = str(current_index)
    if position_key not in session_data['used_videos']:
        session_data['used_videos'][position_key] = [current_eval['video_name']]
    else:
        session_data['used_videos'][position_key].append(current_eval['video_name'])

    # Find alternative scene
    manager = get_manager(dataset)
    alternative = manager.find_alternative_scene(
        current_eval,
        session_data['used_videos'][position_key]
    )

    if alternative:
        # Track swap metadata
        if 'swapped_from' not in alternative:
            alternative['swapped_from'] = current_eval['video_name']
        if 'swap_count' not in alternative:
            alternative['swap_count'] = len(session_data['used_videos'][position_key])

        # Replace current evaluation with alternative
        session_data['evaluation_plan'][current_index] = alternative

        # Clear cached media for this position
        buffer = MediaBufferManager(evaluator_id, manager)
        buffer.clear_position(current_index)

        # Save updated session
        save_session(evaluator_id, dataset, session_data, presentation_mode)

        return jsonify({'status': 'swapped'})
    else:
        # No alternatives available - flag this scene
        current_eval['flagged'] = True
        current_eval['swapped_from'] = current_eval['video_name']
        current_eval['swap_count'] = len(session_data['used_videos'][position_key])

        # Save flagged evaluation and move to next
        manager.save_evaluation_result(evaluator_id, current_eval)
        session_data['current_index'] += 1
        save_session(evaluator_id, dataset, session_data, presentation_mode)

        return jsonify({'status': 'no_alternatives'})

@app.route('/previous_scenario', methods=['POST'])
def previous_scenario():
    """Go to previous scenario in check mode, saving corrected answers"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')
    presentation_mode = session.get('presentation_mode', 'collage')

    if not evaluator_id:
        return jsonify({'status': 'error', 'message': 'No active session'})

    # Check mode: detect "_CHECK" suffix
    if not evaluator_id.endswith('_CHECK'):
        return jsonify({'status': 'error', 'message': 'Not in check mode'})

    original_evaluator = evaluator_id[:-6]  # Remove "_CHECK" suffix

    # Load the checker's session
    session_data = load_session(evaluator_id, dataset, presentation_mode)
    current_index = session_data['current_index']

    # Check if already at start
    if current_index <= 0:
        return jsonify({'status': 'at_start'})

    current_eval = session_data['evaluation_plan'][current_index]

    # Get corrected answers from request
    data = request.get_json() or {}
    corrected_answers = data.get('answers', [])

    # If answers were provided, update the original user's CSV
    if corrected_answers:
        update_user_answers(
            original_evaluator,
            dataset,
            current_eval['video_name'],
            current_eval['start_frame'],
            corrected_answers
        )
        print(f"[CHECK MODE] Updated answers for {original_evaluator}: {corrected_answers}")

    # Go to previous scenario
    session_data['current_index'] -= 1

    # Save updated session for the checker
    save_session(evaluator_id, dataset, session_data, presentation_mode)

    return jsonify({'status': 'success'})


@app.route('/next_scenario', methods=['POST'])
def next_scenario():
    """Advance to next scenario in check mode, optionally saving corrected answers"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')
    presentation_mode = session.get('presentation_mode', 'collage')

    if not evaluator_id:
        return jsonify({'status': 'error', 'message': 'No active session'})

    # Check mode: detect "_CHECK" suffix
    if not evaluator_id.endswith('_CHECK'):
        return jsonify({'status': 'error', 'message': 'Not in check mode'})

    original_evaluator = evaluator_id[:-6]  # Remove "_CHECK" suffix

    # Load the checker's session
    session_data = load_session(evaluator_id, dataset, presentation_mode)
    current_index = session_data['current_index']
    current_eval = session_data['evaluation_plan'][current_index]

    # Get corrected answers from request
    data = request.get_json() or {}
    corrected_answers = data.get('answers', [])

    # If answers were provided, update the original user's CSV
    if corrected_answers:
        update_user_answers(
            original_evaluator,
            dataset,
            current_eval['video_name'],
            current_eval['start_frame'],
            corrected_answers
        )
        print(f"[CHECK MODE] Updated answers for {original_evaluator}: {corrected_answers}")

    # Advance to next scenario
    session_data['current_index'] += 1

    # Check if completed
    if session_data['current_index'] >= len(session_data['evaluation_plan']):
        return jsonify({'status': 'completed'})

    # Save updated session for the checker
    save_session(evaluator_id, dataset, session_data, presentation_mode)

    return jsonify({'status': 'success'})


def update_user_answers(evaluator_id: str, dataset: str, video_name: str, start_frame: int, new_answers: list):
    """Update a user's answers in their CSV file"""
    csv_file = get_evaluator_csv_filename(evaluator_id, dataset)

    if not csv_file.exists():
        print(f"[CHECK MODE] CSV file not found: {csv_file}")
        return False

    try:
        df = pd.read_csv(csv_file)

        # Find the row matching this video and start_frame
        mask = (df['video_name'] == video_name) & (df['start_frame'] == start_frame)

        if not mask.any():
            print(f"[CHECK MODE] No matching row found for {video_name} frame {start_frame}")
            return False

        # Update the answers (q1_answer, q2_answer, etc.)
        for i, answer in enumerate(new_answers):
            col_name = f'q{i+1}_answer'
            if col_name in df.columns:
                df.loc[mask, col_name] = answer

        # Save the updated CSV
        df.to_csv(csv_file, index=False)
        print(f"[CHECK MODE] Successfully updated {csv_file}")
        return True

    except Exception as e:
        print(f"[CHECK MODE] Error updating answers: {e}")
        return False

@app.route('/completed')
def completed():
    """Evaluation completed page"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')

    return render_template('completed.html',
                         evaluator_id=evaluator_id,
                         dataset=dataset)

def load_previous_answers(evaluator_id: str, dataset: str, video_name: str, start_frame: int) -> Dict:
    """Load previous answers from a user's CSV file for a specific video/frame"""
    csv_file = get_evaluator_csv_filename(evaluator_id, dataset)

    if not csv_file.exists():
        return None

    try:
        df = pd.read_csv(csv_file)
        # Find the row matching this video and start_frame
        match = df[(df['video_name'] == video_name) & (df['start_frame'] == start_frame)]

        if match.empty:
            return None

        row = match.iloc[-1]  # Get the last entry if multiple

        # Extract answers (q1_answer, q2_answer, etc.)
        answers = {}
        for col in row.index:
            if col.startswith('q') and col.endswith('_answer'):
                q_num = col.replace('q', '').replace('_answer', '')
                answers[f'q{q_num}'] = row[col]

        # Get correct answers if available
        correct_answers = None
        if 'correct_answers' in row and pd.notna(row['correct_answers']):
            correct_answers = row['correct_answers']

        return {
            'answers': answers,
            'correct_answers': correct_answers,
            'evaluation_time': row.get('evaluation_time_seconds', 0)
        }
    except Exception as e:
        print(f"[CHECK MODE] Error loading previous answers: {e}")
        return None

def get_evaluator_csv_filename(evaluator_id: str, dataset: str) -> Path:
    """Get CSV filename for a specific evaluator and dataset"""
    safe_evaluator_id = re.sub(r'[^a-zA-Z0-9_-]', '', evaluator_id)
    results_dir = Path(__file__).parent / "results" / dataset
    return results_dir / f"human_evaluation_results_{safe_evaluator_id}.csv"

@app.route('/stats')
def stats():
    """Run analysis and display statistics page."""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset', 'covla')

    if not evaluator_id:
        return redirect(url_for('login', dataset=dataset))

    # Define paths
    analysis_script_dir = Path(__file__).parent / 'analysis'
    results_dir = Path(__file__).parent / 'results' / dataset
    analysis_output_dir = results_dir / 'analysis'

    # Run analysis scripts as subprocesses
    # This is a simple way to integrate; for production, a task queue would be better.
    # We run this from the 'human_evaluation' directory context.
    cwd = Path(__file__).parent
    subprocess.run([sys.executable, str(analysis_script_dir / 'analyze_evaluation_times.py'), '--dataset', dataset], cwd=cwd, check=True)
    subprocess.run([sys.executable, str(analysis_script_dir / 'generate_summary_report.py'), '--dataset', dataset], cwd=cwd, check=True)
    subprocess.run([sys.executable, str(analysis_script_dir / 'analyze_human_accuracy.py'), '--dataset', dataset], cwd=cwd, check=True)

    # Read the summary report
    summary_content = ""
    summary_file = analysis_output_dir / 'summary_report.txt'
    if summary_file.exists():
        with open(summary_file, 'r') as f:
            summary_content = f.read()

    # Get list of generated plots
    plots = [f.name for f in analysis_output_dir.glob('*.png')]

    return render_template('stats.html',
                         evaluator_id=evaluator_id,
                         dataset=dataset,
                         summary_content=summary_content,
                         plots=plots)

@app.route('/analysis/<dataset>/<filename>')
def serve_analysis_file(dataset, filename):
    """Serve analysis files (plots, reports)"""
    analysis_dir = Path(__file__).parent / 'results' / dataset / 'analysis'
    return send_from_directory(analysis_dir, filename)

@app.route('/logout')
def logout():
    """Logout current user and redirect to login page"""
    session.clear()
    return redirect(url_for('index'))

@app.route('/reset_session')
def reset_session():
    """Reset session for the current user and dataset"""
    evaluator_id = session.get('evaluator_id')
    dataset = session.get('dataset')

    if evaluator_id and dataset:
        session_file = Path(__file__).parent / "results" / dataset / get_session_filename(evaluator_id, dataset)
        if session_file.exists():
            os.remove(session_file)
    
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    print("VENUSS Human Evaluation Interface")
    print("Available datasets: CoVLA (behavioral), Honda Scenes (environmental)")
    app.run(debug=True, host='0.0.0.0', port=5000)
