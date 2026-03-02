#!/usr/bin/env python3
"""
VENUSS Collage Management System v2 - Following Original CoVLA Pattern

Creates collages following the exact same approach as the original CoVLA code:
- Multiple grid configurations (2x2 to 5x2)
- Multiple time intervals (100ms to 1000ms)
- No ground truth descriptions or overlays
- Clean image concatenation using OpenCV
- Configurable storage strategies

Usage:
    from utils.collage_manager import CollageManager

    manager = CollageManager(storage_mode="temp")
    collages = manager.create_all_collages_for_scenario(metadata_rows, scenario_id)
"""

import os
import time
import hashlib
import shutil
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
import tempfile
import sys

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.frame_extractor import FrameExtractor, load_frame_metadata, get_metadata_by_scenario, get_valid_metadata_only


class CollageManager:
    """Manages collage creation following original CoVLA pattern"""

    # Grid configurations from original code (complete set used in evaluations)
    GRID_CONFIGS = [
        # 1 row configurations (horizontal timelines)
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (1, 10),
        # 2 rows configurations
        (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),
        # 3 rows configurations
        (3, 1), (3, 2), (3, 3), (3, 4),
        # 4 rows configurations
        (4, 1), (4, 2), (4, 3),
        # 5 rows configurations
        (5, 1), (5, 2),
        # Vertical stacks (6-10 rows)
        (6, 1), (7, 1), (8, 1), (9, 1), (10, 1)
    ]

    # Time intervals and their corresponding frame skips from original code
    TIME_INTERVALS = {
        '100ms': 1,   # Skip 1 frame
        '200ms': 3,   # Skip 3 frames
        '300ms': 5,   # Skip 5 frames
        '400ms': 7,   # Skip 7 frames
        '500ms': 9,   # Skip 9 frames
        '600ms': 11,  # Skip 11 frames
        '700ms': 13,  # Skip 13 frames
        '800ms': 15,  # Skip 15 frames
        '900ms': 17,  # Skip 17 frames
        '1000ms': 19  # Skip 19 frames
    }

    def __init__(self,
                 storage_mode: str = "temp",
                 temp_lifetime_hours: int = 2,
                 max_cache_size_gb: float = 5.0,
                 temp_dir: Optional[Path] = None,
                 dataset_config: Optional[Dict] = None):
        """Initialize CollageManager with original CoVLA approach."""
        self.storage_mode = storage_mode
        self.temp_lifetime_hours = temp_lifetime_hours
        self.max_cache_size_gb = max_cache_size_gb

        # Store dataset configuration for later use
        self.dataset_config = dataset_config

        # Set up directories with dataset-specific subdirectory
        if temp_dir:
            self.temp_dir = temp_dir
        else:
            # Get dataset name from config, default to 'unknown'
            dataset_name = dataset_config.get('name', 'unknown').lower().replace(' ', '_') if dataset_config else 'unknown'
            self.temp_dir = Path(tempfile.gettempdir()) / 'venuss_collages' / dataset_name

        # Use dataset-specific collages directory if provided
        if dataset_config and 'collages_dir' in dataset_config:
            self.persistent_dir = dataset_config['collages_dir']
        else:
            # Fallback to old location for backwards compatibility
            self.persistent_dir = Path("collages")

        # Create directories if needed
        if storage_mode in ["temp", "persistent"]:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            if storage_mode == "persistent":
                self.persistent_dir.mkdir(parents=True, exist_ok=True)

        # Initialize frame extractor
        self.frame_extractor = FrameExtractor()

        # Cache management
        self._cache_stats = {'hits': 0, 'misses': 0, 'created': 0}

    def create_all_collages_for_scenario(self,
                                        metadata_rows: List[Dict[str, Any]],
                                        scenario_id: str) -> Dict[str, Union[Path, np.ndarray]]:
        """
        Create all collage variations for a scenario (all grids x all intervals).

        Returns:
            Dictionary with keys like "03x03_300ms" mapping to collage paths or arrays
        """
        print(f"Creating all collage variations for scenario {scenario_id}...")

        # Extract all frames for this scenario first
        all_frame_paths = self._extract_scenario_frames(metadata_rows)

        if not all_frame_paths:
            raise ValueError(f"No frames extracted for scenario {scenario_id}")

        print(f"Extracted {len(all_frame_paths)} frames for processing")

        results = {}
        created_count = 0

        # Process each grid configuration
        for rows, cols in self.GRID_CONFIGS:
            # Process each time interval
            for interval_name, frame_skip in self.TIME_INTERVALS.items():
                config_key = f"{rows:02d}x{cols:02d}_{interval_name}"

                try:
                    collage = self._create_single_collage(
                        all_frame_paths, scenario_id, rows, cols,
                        interval_name, frame_skip, config_key
                    )

                    if collage is not None:
                        results[config_key] = collage
                        created_count += 1

                except Exception as e:
                    print(f"  Warning: Could not create {config_key}: {e}")

        print(f"Created {created_count} collage variations for scenario {scenario_id}")
        return results

    def _extract_scenario_frames(self, metadata_rows: List[Dict[str, Any]]) -> List[Path]:
        """Extract all frames for a scenario and return sorted paths."""
        all_frame_paths = []

        # Group by video to maintain order
        videos = {}
        for row in metadata_rows:
            video_name = row['video_name']
            if video_name not in videos:
                videos[video_name] = []
            videos[video_name].append(row)

        # Extract frames for each video
        for video_name, video_metadata in videos.items():
            for metadata_row in video_metadata:
                try:
                    result = self.frame_extractor.extract_frames_from_metadata(
                        metadata_row, return_frames=False
                    )

                    if result['success']:
                        all_frame_paths.extend(result['frame_paths'])

                except Exception as e:
                    print(f"  Warning: Could not extract frames for {video_name}: {e}")

        # Sort by frame number (assuming naming pattern includes frame numbers)
        all_frame_paths.sort(key=lambda p: str(p))
        return all_frame_paths

    def _create_single_collage(self,
                              all_frame_paths: List[Path],
                              scenario_id: str,
                              rows: int,
                              cols: int,
                              interval_name: str,
                              frame_skip: int,
                              config_key: str) -> Optional[Union[Path, np.ndarray]]:
        """Create a single collage with specific grid and interval configuration."""

        # Calculate total images needed
        total_images = rows * cols

        # Calculate the indices needed with the specified frame skip
        indices = []
        for i in range(total_images):
            index = i * (frame_skip + 1)
            indices.append(index)

        # Check if we have enough images
        if not indices or indices[-1] >= len(all_frame_paths):
            # print(f"    Not enough images for {config_key} (need index {indices[-1] if indices else 0}, have {len(all_frame_paths)})")
            return None

        # Get the images for this grid
        selected_frame_paths = [all_frame_paths[i] for i in indices]

        # Check if already exists (for non-memory modes)
        if self.storage_mode != "memory":
            collage_id = self._generate_collage_id_v2(selected_frame_paths, rows, cols, interval_name)
            existing_path = self._check_existing_collage_v2(collage_id, scenario_id, config_key)
            if existing_path:
                self._cache_stats['hits'] += 1
                return existing_path

        # Create the collage using original approach
        collage_array = self._concatenate_images_grid(selected_frame_paths, rows, cols)

        if collage_array is None:
            return None

        self._cache_stats['misses'] += 1
        self._cache_stats['created'] += 1

        # Handle based on storage mode
        if self.storage_mode == "memory":
            return collage_array
        else:
            # Save to disk
            save_path = self._save_collage_v2(collage_array, scenario_id, config_key,
                                            selected_frame_paths[0].name)

            # Cleanup if needed
            if self.storage_mode == "temp":
                self._cleanup_old_files()
                self._enforce_cache_size_limit()

            return save_path

    def _concatenate_images_grid(self, image_paths: List[Path], rows: int, cols: int) -> Optional[np.ndarray]:
        """Concatenate images in a grid exactly like the original code."""

        # Read all images
        images = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                print(f"    Warning: Could not read image: {path}")
                return None
            images.append(img)

        if not images:
            return None

        # Resize all images to have the same dimensions (use the first image as reference)
        height, width = images[0].shape[:2]

        resized_images = []
        for img in images:
            resized = cv2.resize(img, (width, height))
            resized_images.append(resized)

        # Create the grid row by row
        rows_of_images = []
        for r in range(rows):
            start_idx = r * cols
            end_idx = start_idx + cols
            # Concatenate images horizontally for this row
            row_images = resized_images[start_idx:end_idx]
            row_concat = np.hstack(row_images)
            rows_of_images.append(row_concat)

        # Concatenate all rows vertically
        grid = np.vstack(rows_of_images)

        return grid

    def _generate_collage_id_v2(self,
                               frame_paths: List[Path],
                               rows: int,
                               cols: int,
                               interval_name: str) -> str:
        """Generate unique ID for collage based on frame paths and config."""
        content = [str(p.name) for p in frame_paths]
        content_str = "|".join(content) + f"|{rows}x{cols}|{interval_name}"
        return hashlib.md5(content_str.encode()).hexdigest()[:16]

    def _check_existing_collage_v2(self, collage_id: str, scenario_id: str, config_key: str) -> Optional[Path]:
        """Check if collage already exists."""
        if self.storage_mode == "temp":
            temp_path = self.temp_dir / f"scenario_{scenario_id}" / f"{config_key}_{collage_id}.jpg"
            if temp_path.exists():
                return temp_path
        elif self.storage_mode == "persistent":
            persistent_path = self.persistent_dir / f"scenario_{scenario_id}" / config_key / f"collage_{collage_id}.jpg"
            if persistent_path.exists():
                return persistent_path
        return None

    def _save_collage_v2(self,
                        collage_array: np.ndarray,
                        scenario_id: str,
                        config_key: str,
                        base_filename: str) -> Path:
        """Save collage following original directory structure."""

        if self.storage_mode == "temp":
            # Simpler structure for temp files
            save_dir = self.temp_dir / f"scenario_{scenario_id}"
            filename = f"{config_key}_{base_filename}"
        else:  # persistent
            # Original structure: scenario_X/GridxGrid_Interval/filename
            save_dir = self.persistent_dir / f"scenario_{scenario_id}" / config_key
            filename = base_filename

        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / filename

        # Save with OpenCV (matching original)
        success = cv2.imwrite(str(save_path), collage_array)

        if not success:
            raise RuntimeError(f"Failed to save collage: {save_path}")

        # Set timestamp for cleanup purposes
        if self.storage_mode == "temp":
            os.utime(save_path, None)

        return save_path

    def _cleanup_old_files(self):
        """Remove temporary files older than temp_lifetime_hours."""
        if not self.temp_dir.exists():
            return

        cutoff_time = time.time() - (self.temp_lifetime_hours * 3600)
        cleaned = 0

        for file_path in self.temp_dir.rglob("*.jpg"):
            try:
                if file_path.stat().st_mtime < cutoff_time:
                    file_path.unlink()
                    cleaned += 1
            except Exception as e:
                print(f"Warning: Could not clean up {file_path}: {e}")

        if cleaned > 0:
            print(f"Cleaned up {cleaned} old collage files")

    def _enforce_cache_size_limit(self):
        """Enforce cache size limit using LRU eviction."""
        if not self.temp_dir.exists():
            return

        # Calculate current cache size
        total_size = 0
        file_info = []

        for file_path in self.temp_dir.rglob("*.jpg"):
            try:
                stat = file_path.stat()
                total_size += stat.st_size
                file_info.append((file_path, stat.st_mtime, stat.st_size))
            except Exception:
                continue

        # Check if we need to evict
        max_size_bytes = self.max_cache_size_gb * 1024 * 1024 * 1024

        if total_size > max_size_bytes:
            # Sort by modification time (LRU)
            file_info.sort(key=lambda x: x[1])

            evicted = 0
            for file_path, mtime, size in file_info:
                try:
                    file_path.unlink()
                    total_size -= size
                    evicted += 1

                    if total_size <= max_size_bytes * 0.8:  # Leave some headroom
                        break
                except Exception as e:
                    print(f"Warning: Could not evict {file_path}: {e}")

            if evicted > 0:
                print(f"Evicted {evicted} collage files due to cache size limit")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics."""
        stats = self._cache_stats.copy()

        if stats['hits'] + stats['misses'] > 0:
            stats['hit_rate'] = stats['hits'] / (stats['hits'] + stats['misses'])
        else:
            stats['hit_rate'] = 0.0

        # Get disk usage stats
        if self.storage_mode != "memory" and self.temp_dir.exists():
            disk_stats = self._get_disk_usage()
            stats.update(disk_stats)

        return stats

    def _get_disk_usage(self) -> Dict[str, Any]:
        """Get disk usage statistics."""
        total_size = 0
        file_count = 0

        for file_path in self.temp_dir.rglob("*.jpg"):
            try:
                total_size += file_path.stat().st_size
                file_count += 1
            except Exception:
                continue

        return {
            'disk_usage_bytes': total_size,
            'disk_usage_mb': total_size / (1024 * 1024),
            'cached_files': file_count
        }

    def create_collage(self,
                      video_name: str,
                      start_frame: int,
                      grid_config: Tuple[int, int],
                      interval: str,
                      resolution: Tuple[int, int] = None,
                      save_to_disk: bool = False) -> Optional[Union[Path, str]]:
        """
        Create a single collage for evaluation (interface expected by evaluator).

        Args:
            video_name: Name of the video file
            start_frame: Starting frame number
            grid_config: (rows, cols) tuple
            interval: Time interval string (e.g., "500ms")
            resolution: Optional resolution override
            save_to_disk: Whether to save to disk

        Returns:
            Path to collage file or None if failed
        """
        rows, cols = grid_config
        total_frames = rows * cols

        try:
            # Get frame skip from interval
            frame_skip = self.TIME_INTERVALS.get(interval, 9)

            # Construct video path based on dataset configuration
            if not self.dataset_config:
                raise ValueError("CollageManager not initialized with dataset_config")

            video_path = self.dataset_config['input_videos'] / f"{video_name}"
            if not video_path.suffix:
                video_path = video_path.with_suffix('.mp4')

            # Create a metadata row for this specific extraction
            metadata_row = {
                'video_name': video_name,
                'video_path': str(video_path),
                'validated_start_frame': start_frame,
                'validated_end_frame': start_frame + (total_frames * (frame_skip + 1)),
                'validated_frame_count': total_frames * (frame_skip + 1),
                'valid': 'True',
                'error': ''
            }

            # Extract frames
            result = self.frame_extractor.extract_frames_from_metadata(
                metadata_row, return_frames=False
            )

            if not result['success'] or not result['frame_paths']:
                print(f"[COLLAGE DEBUG] Frame extraction failed: {result.get('error', 'Unknown error')}")
                print(f"[COLLAGE DEBUG] Result: {result}")
                sys.stdout.flush()
                return None

            # Select frames based on interval
            selected_frames = []
            for i in range(total_frames):
                frame_index = i * (frame_skip + 1)
                if frame_index < len(result['frame_paths']):
                    selected_frames.append(result['frame_paths'][frame_index])

            print(f"[COLLAGE DEBUG] Selected {len(selected_frames)} frames, needed {total_frames}")
            sys.stdout.flush()

            if len(selected_frames) < total_frames:
                print(f"[COLLAGE DEBUG] Not enough frames!")
                sys.stdout.flush()
                return None

            # Create collage using existing method
            collage_array = self._concatenate_images_grid(selected_frames, rows, cols)

            if collage_array is None:
                return None

            # Apply resolution if specified
            if resolution is not None:
                target_width = resolution[0] * cols
                target_height = resolution[1] * rows
                collage_array = cv2.resize(collage_array, (target_width, target_height),
                                          interpolation=cv2.INTER_AREA)

            # Handle storage based on mode or save_to_disk flag
            if self.storage_mode == "memory" and not save_to_disk:
                # For memory mode during evaluation, save to a temp file for the VLM to read
                temp_file = self.temp_dir / f"eval_collage_{video_name}_{start_frame}_{rows}x{cols}_{interval}.jpg"
                temp_file.parent.mkdir(parents=True, exist_ok=True)

                success = cv2.imwrite(str(temp_file), collage_array)
                if success:
                    return str(temp_file)
                else:
                    return None
            else:
                # Save to persistent location
                config_key = f"{rows:02d}x{cols:02d}_{interval}"
                save_path = self._save_collage_v2(
                    collage_array,
                    video_name,
                    config_key,
                    f"frame_{start_frame}.jpg"
                )
                return str(save_path)

        except Exception as e:
            print(f"Error creating collage for {video_name}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def cleanup(self):
        """Cleanup method expected by evaluator."""
        self.cleanup_all()

    def cleanup_all(self):
        """Clean up all temporary files."""
        if self.storage_mode == "temp" and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print(f"Cleaned up all temporary collages from {self.temp_dir}")
            except Exception as e:
                print(f"Warning: Could not clean up temp directory: {e}")


# Convenience functions for easy usage

def create_scenario_collages(dataset_name: str,
                               scenario_ids: List[str] = None,
                               storage_mode: str = "temp",
                               max_scenarios: int = None,
                               grid_configs: List[Tuple[int, int]] = None,
                               time_intervals: Dict[str, int] = None) -> Dict[str, Dict[str, Union[Path, np.ndarray]]]:
    """
    Create collages for multiple scenarios using original CoVLA approach.

    Returns:
        Dictionary with scenario_id -> {config_key: collage_path/array}
    """
    from config.datasets import get_dataset_config

    config = get_dataset_config(dataset_name)
    metadata_file = config['frame_metadata_file']

    # Load metadata
    metadata = load_frame_metadata(metadata_file)
    valid_metadata = get_valid_metadata_only(metadata)

    # Get unique scenarios
    available_scenarios = list(set(row['scenario_id'] for row in valid_metadata))

    if scenario_ids:
        scenarios_to_process = [sid for sid in scenario_ids if sid in available_scenarios]
    else:
        scenarios_to_process = available_scenarios

    if max_scenarios:
        scenarios_to_process = scenarios_to_process[:max_scenarios]

    # Override configurations if provided
    manager = CollageManager(storage_mode=storage_mode, dataset_config=config)
    if grid_configs:
        manager.GRID_CONFIGS = grid_configs
    if time_intervals:
        manager.TIME_INTERVALS = time_intervals

    results = {}

    print(f"Creating collages for {len(scenarios_to_process)} scenarios from {dataset_name}...")

    for i, scenario_id in enumerate(scenarios_to_process):
        scenario_metadata = get_metadata_by_scenario(valid_metadata, scenario_id)

        if not scenario_metadata:
            print(f"Warning: No valid metadata for scenario {scenario_id}")
            continue

        try:
            collages = manager.create_all_collages_for_scenario(scenario_metadata, scenario_id)
            results[scenario_id] = collages

            print(f"[{i+1}/{len(scenarios_to_process)}] Completed scenario {scenario_id}: {len(collages)} collages")

        except Exception as e:
            print(f"Error processing scenario {scenario_id}: {e}")

    # Print final stats
    stats = manager.get_cache_stats()
    total_collages = sum(len(collages) for collages in results.values())

    print(f"\nCollage creation complete:")
    print(f"  Scenarios processed: {len(results)}")
    print(f"  Total collages created: {total_collages}")
    print(f"  Cache hits: {stats['hits']}")
    print(f"  Hit rate: {stats['hit_rate']:.1%}")
    if 'disk_usage_mb' in stats:
        print(f"  Disk usage: {stats['disk_usage_mb']:.1f} MB")

    return results


if __name__ == "__main__":
    # Example usage
    print("VENUSS Collage Manager V2 - Following Original CoVLA Pattern")
    print("Grid configurations:", CollageManager.GRID_CONFIGS)
    print("Time intervals:", list(CollageManager.TIME_INTERVALS.keys()))

    # Simple test
    manager = CollageManager(storage_mode="memory")
    print(f"Manager created with {manager.storage_mode} mode")