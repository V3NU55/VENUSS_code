#!/usr/bin/env python3
"""
VENUSS On-Demand Frame Extractor Utility

Provides functions for extracting video frames on-demand based on metadata.
This utility is used by collage creation, web app, and evaluation scripts.

Usage:
    from utils.frame_extractor import FrameExtractor

    extractor = FrameExtractor()
    frames = extractor.extract_frames_from_metadata(metadata_row)
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import tempfile
import shutil
import sys

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import VENUSS_BASE, COVLA_DATASET_PATH, HSD_DATASET_PATH


def resolve_config_path(path_string: str) -> Path:
    """
    Resolve config variable paths in strings to actual Path objects.

    Args:
        path_string: String containing config variables like "COVLA_DATASET_PATH/videos/file.mp4"

    Returns:
        Resolved Path object
    """
    if isinstance(path_string, Path):
        return path_string

    # Replace config variables with actual paths
    resolved = path_string
    resolved = resolved.replace("VENUSS_BASE", str(VENUSS_BASE))
    resolved = resolved.replace("COVLA_DATASET_PATH", str(COVLA_DATASET_PATH))
    resolved = resolved.replace("HSD_DATASET_PATH", str(HSD_DATASET_PATH))

    return Path(resolved)


class FrameExtractor:
    """On-demand frame extraction utility"""

    def __init__(self, temp_dir: Optional[Path] = None, cache_enabled: bool = True):
        """
        Initialize frame extractor.

        Args:
            temp_dir: Temporary directory for frame caching (None for system temp)
            cache_enabled: Whether to enable frame caching
        """
        self.temp_dir = temp_dir or Path(tempfile.gettempdir()) / 'venuss_frames'
        self.cache_enabled = cache_enabled

        if cache_enabled:
            self.temp_dir.mkdir(parents=True, exist_ok=True)

    def extract_frames_from_metadata(self,
                                   metadata_row: Dict[str, Any],
                                   output_dir: Optional[Path] = None,
                                   return_frames: bool = False) -> Dict[str, Any]:
        """
        Extract frames based on metadata row.

        Args:
            metadata_row: Row from frame_extraction_metadata.csv
            output_dir: Directory to save frames (None for temp directory)
            return_frames: Whether to return frames as numpy arrays

        Returns:
            Dictionary with extraction results and optionally frame arrays
        """
        video_path = resolve_config_path(metadata_row['video_path'])
        start_frame = int(metadata_row['validated_start_frame'])
        end_frame = int(metadata_row['validated_end_frame'])
        frame_count = int(metadata_row['validated_frame_count'])

        if not metadata_row['valid'] or metadata_row['valid'] == 'False':
            return {
                'success': False,
                'error': metadata_row['error'],
                'frame_paths': [],
                'frames': [] if return_frames else None
            }

        # Determine output directory
        if output_dir is None:
            output_dir = self.temp_dir / f"temp_{metadata_row['video_name']}_{start_frame}_{end_frame}"

        output_dir.mkdir(parents=True, exist_ok=True)

        # Extract frames
        return self._extract_frames_from_video(
            video_path=video_path,
            output_dir=output_dir,
            start_frame=start_frame,
            end_frame=end_frame,
            frame_count=frame_count,
            base_name=metadata_row['video_name'],
            return_frames=return_frames
        )

    def extract_frames_for_collage(self,
                                 metadata_rows: List[Dict[str, Any]],
                                 frames_per_video: int = 9) -> Dict[str, List[Path]]:
        """
        Extract frames specifically for collage creation.

        Args:
            metadata_rows: List of metadata rows for one scenario
            frames_per_video: Number of frames to extract per video

        Returns:
            Dictionary mapping video names to lists of frame paths
        """
        collage_frames = {}

        for metadata_row in metadata_rows:
            video_name = metadata_row['video_name']
            start_frame = int(metadata_row['validated_start_frame'])
            end_frame = int(metadata_row['validated_end_frame'])
            total_frames = int(metadata_row['validated_frame_count'])

            if not metadata_row['valid'] or metadata_row['valid'] == 'False':
                print(f"Skipping invalid video: {video_name}")
                continue

            # Calculate frame indices to extract for collage
            if total_frames <= frames_per_video:
                # Use all available frames
                frame_indices = list(range(start_frame, end_frame + 1))
            else:
                # Sample evenly across the interval
                step = total_frames // frames_per_video
                frame_indices = [start_frame + i * step for i in range(frames_per_video)]
                # Ensure we don't exceed end_frame
                frame_indices = [min(idx, end_frame) for idx in frame_indices]

            # Extract selected frames
            temp_dir = self.temp_dir / f"collage_{video_name}_{start_frame}_{end_frame}"
            result = self._extract_specific_frames(
                video_path=resolve_config_path(metadata_row['video_path']),
                output_dir=temp_dir,
                frame_indices=frame_indices,
                base_name=video_name
            )

            if result['success']:
                collage_frames[video_name] = result['frame_paths']

        return collage_frames

    def _extract_frames_from_video(self,
                                 video_path: Path,
                                 output_dir: Path,
                                 start_frame: int,
                                 end_frame: int,
                                 frame_count: int,
                                 base_name: str,
                                 return_frames: bool = False) -> Dict[str, Any]:
        """Extract consecutive frames from video."""
        if not video_path.exists():
            return {
                'success': False,
                'error': f'Video file not found: {video_path}',
                'frame_paths': [],
                'frames': [] if return_frames else None
            }

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                'success': False,
                'error': f'Cannot open video file: {video_path}',
                'frame_paths': [],
                'frames': [] if return_frames else None
            }

        # Set starting position
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_paths = []
        frames = [] if return_frames else None
        extracted_count = 0
        current_frame = start_frame

        while extracted_count < frame_count and current_frame <= end_frame:
            success, frame = cap.read()

            if not success:
                break

            # Save frame
            output_file = output_dir / f"{base_name}_{current_frame:06d}.jpg"
            cv2.imwrite(str(output_file), frame)
            frame_paths.append(output_file)

            # Store frame array if requested
            if return_frames:
                frames.append(frame)

            extracted_count += 1
            current_frame += 1

        cap.release()

        return {
            'success': extracted_count > 0,
            'error': None if extracted_count > 0 else 'No frames extracted',
            'frame_paths': frame_paths,
            'frames': frames,
            'extracted_count': extracted_count
        }

    def _extract_specific_frames(self,
                               video_path: Path,
                               output_dir: Path,
                               frame_indices: List[int],
                               base_name: str) -> Dict[str, Any]:
        """Extract specific frame indices from video."""
        if not video_path.exists():
            return {
                'success': False,
                'error': f'Video file not found: {video_path}',
                'frame_paths': []
            }

        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {
                'success': False,
                'error': f'Cannot open video file: {video_path}',
                'frame_paths': []
            }

        frame_paths = []

        for frame_idx in sorted(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame = cap.read()

            if success:
                output_file = output_dir / f"{base_name}_{frame_idx:06d}.jpg"
                cv2.imwrite(str(output_file), frame)
                frame_paths.append(output_file)

        cap.release()

        return {
            'success': len(frame_paths) > 0,
            'error': None if len(frame_paths) > 0 else 'No frames extracted',
            'frame_paths': frame_paths
        }

    def cleanup_temp_files(self, older_than_hours: int = 24):
        """Clean up temporary frame files older than specified hours."""
        if not self.cache_enabled or not self.temp_dir.exists():
            return

        import time
        current_time = time.time()
        cutoff_time = current_time - (older_than_hours * 3600)

        for item in self.temp_dir.iterdir():
            if item.is_dir():
                try:
                    # Check directory modification time
                    if item.stat().st_mtime < cutoff_time:
                        shutil.rmtree(item)
                        print(f"Cleaned up temp directory: {item}")
                except Exception as e:
                    print(f"Warning: Could not clean up {item}: {e}")

    def get_frame_cache_info(self) -> Dict[str, Any]:
        """Get information about cached frames."""
        if not self.temp_dir.exists():
            return {'cache_enabled': self.cache_enabled, 'total_size': 0, 'directories': 0, 'files': 0}

        total_size = 0
        directories = 0
        files = 0

        for item in self.temp_dir.rglob('*'):
            if item.is_file():
                total_size += item.stat().st_size
                files += 1
            elif item.is_dir():
                directories += 1

        return {
            'cache_enabled': self.cache_enabled,
            'cache_directory': str(self.temp_dir),
            'total_size': total_size,
            'total_size_mb': total_size / (1024 * 1024),
            'directories': directories,
            'files': files
        }


def load_frame_metadata(metadata_file: Path) -> List[Dict[str, Any]]:
    """
    Load frame extraction metadata from CSV file.

    Args:
        metadata_file: Path to frame_extraction_metadata.csv

    Returns:
        List of metadata dictionaries
    """
    import csv

    if not metadata_file.exists():
        # Determine dataset from path
        dataset = "unknown"
        if "covla" in str(metadata_file).lower():
            dataset = "covla"
        elif "hsd" in str(metadata_file).lower():
            dataset = "hsd"

        raise FileNotFoundError(
            f"\n{'='*70}\n"
            f"ERROR: Required file not found\n"
            f"{'='*70}\n\n"
            f"File: {metadata_file}\n\n"
            f"The frame extraction metadata file is required for human evaluation.\n"
            f"Please run the dataset preparation pipeline first:\n\n"
            f"  python dataset_creation_scripts/generate_frame_metadata.py --dataset {dataset}\n\n"
            f"{'='*70}\n"
        )

    metadata = []
    with open(metadata_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata.append(row)

    return metadata


def get_metadata_by_scenario(metadata: List[Dict[str, Any]], scenario_id: str) -> List[Dict[str, Any]]:
    """
    Filter metadata by scenario ID.

    Args:
        metadata: List of metadata dictionaries
        scenario_id: Scenario ID to filter by

    Returns:
        List of metadata dictionaries for the specified scenario
    """
    return [row for row in metadata if row['scenario_id'] == scenario_id]


def get_valid_metadata_only(metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Filter to only valid metadata entries.

    Args:
        metadata: List of metadata dictionaries

    Returns:
        List of valid metadata dictionaries
    """
    return [row for row in metadata if row['valid'] == 'True' or row['valid'] is True]


# Example usage functions
if __name__ == "__main__":
    # Example: Extract frames for a specific scenario
    extractor = FrameExtractor()

    # This would normally load actual metadata
    example_metadata = {
        'video_path': '/path/to/video.mp4',
        'validated_start_frame': 100,
        'validated_end_frame': 200,
        'validated_frame_count': 101,
        'video_name': 'example_video',
        'valid': 'True',
        'error': ''
    }

    # result = extractor.extract_frames_from_metadata(example_metadata)
    print("FrameExtractor utility ready for use")
    print("Cache info:", extractor.get_frame_cache_info())