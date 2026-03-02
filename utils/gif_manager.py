#!/usr/bin/env python3
"""
VENUSS GIF Management System

Creates animated GIFs for human evaluation following the same pattern as the old CoVLA code:
- Gray ending frames (125, 125, 125) for smooth loop transitions
- At least 500ms of gray frames (ceiling division)
- Single-frame optimization (only 01_500ms, not all intervals)
- On-demand creation with temporary storage
- Same caching strategy as CollageManager

Usage:
    from utils.gif_manager import GifManager

    manager = GifManager(storage_mode="temp")
    gif_path = manager.create_gif(video_name, start_frame, num_frames, interval)
"""

import os
import time
import hashlib
import shutil
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import tempfile
import math
import sys

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.frame_extractor import FrameExtractor


class GifManager:
    """Manages GIF creation with gray ending frames and on-demand generation"""

    # Time intervals matching CollageManager
    TIME_INTERVALS = {
        '100ms': 100,
        '200ms': 200,
        '300ms': 300,
        '400ms': 400,
        '500ms': 500,
        '600ms': 600,
        '700ms': 700,
        '800ms': 800,
        '900ms': 900,
        '1000ms': 1000
    }

    def __init__(self,
                 storage_mode: str = "temp",
                 temp_lifetime_hours: int = 2,
                 max_cache_size_gb: float = 5.0,
                 temp_dir: Optional[Path] = None,
                 dataset_config: Optional[Dict] = None):
        """Initialize GifManager."""
        self.storage_mode = storage_mode
        self.temp_lifetime_hours = temp_lifetime_hours
        self.max_cache_size_gb = max_cache_size_gb

        # Store dataset configuration
        self.dataset_config = dataset_config

        # Set up directories with dataset-specific subdirectory
        if temp_dir:
            self.temp_dir = temp_dir
        else:
            # Get dataset name from config, default to 'unknown'
            dataset_name = dataset_config.get('name', 'unknown').lower().replace(' ', '_') if dataset_config else 'unknown'
            self.temp_dir = Path(tempfile.gettempdir()) / 'venuss_gifs' / dataset_name

        # Use dataset-specific GIF directory if provided
        if dataset_config and 'gifs_dir' in dataset_config:
            self.persistent_dir = dataset_config['gifs_dir']
        else:
            self.persistent_dir = Path("gifs")

        # Create directories if needed
        if storage_mode in ["temp", "persistent"]:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            if storage_mode == "persistent":
                self.persistent_dir.mkdir(parents=True, exist_ok=True)

        # Initialize frame extractor
        self.frame_extractor = FrameExtractor()

        # Cache management
        self._cache_stats = {'hits': 0, 'misses': 0, 'created': 0}

    def create_gif(self,
                   video_name: str,
                   start_frame: int,
                   num_frames: int,
                   interval: str,
                   resolution: Optional[Tuple[int, int]] = None) -> Optional[Path]:
        """
        Create a single GIF for evaluation.

        Args:
            video_name: Name of the video file
            start_frame: Starting frame number
            num_frames: Number of content frames in the GIF
            interval: Time interval string (e.g., "500ms")
            resolution: Optional resolution override (width, height)

        Returns:
            Path to GIF file or None if failed
        """
        try:
            # For single frame, only create 500ms version
            if num_frames == 1 and interval != '500ms':
                return None

            # Get interval duration in ms
            duration_ms = self.TIME_INTERVALS.get(interval)
            if duration_ms is None:
                print(f"Invalid interval: {interval}")
                return None

            # Check if already exists
            gif_id = self._generate_gif_id(video_name, start_frame, num_frames, interval)
            existing_path = self._check_existing_gif(gif_id)
            if existing_path:
                self._cache_stats['hits'] += 1
                return existing_path

            # Construct video path
            if not self.dataset_config:
                raise ValueError("GifManager not initialized with dataset_config")

            video_path = self.dataset_config['input_videos'] / f"{video_name}"
            if not video_path.suffix:
                video_path = video_path.with_suffix('.mp4')

            # Extract frames
            frame_paths = self._extract_frames_for_gif(
                video_path, start_frame, num_frames, interval
            )

            if not frame_paths or len(frame_paths) < num_frames:
                print(f"Not enough frames extracted: got {len(frame_paths)}, need {num_frames}")
                return None

            # Create GIF with gray ending frames
            gif_path = self._create_gif_with_gray_frames(
                frame_paths, duration_ms, gif_id, video_name, num_frames, interval
            )

            if gif_path:
                self._cache_stats['misses'] += 1
                self._cache_stats['created'] += 1

                # Cleanup if needed
                if self.storage_mode == "temp":
                    self._cleanup_old_files()
                    self._enforce_cache_size_limit()

            return gif_path

        except Exception as e:
            print(f"Error creating GIF for {video_name}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _extract_frames_for_gif(self,
                                video_path: Path,
                                start_frame: int,
                                num_frames: int,
                                interval: str) -> List[Path]:
        """Extract frames for GIF creation matching collage interval logic."""
        # Calculate frame skip based on interval (same as CollageManager)
        interval_to_skip = {
            '100ms': 1,   '200ms': 3,   '300ms': 5,   '400ms': 7,   '500ms': 9,
            '600ms': 11,  '700ms': 13,  '800ms': 15,  '900ms': 17,  '1000ms': 19
        }
        frame_skip = interval_to_skip.get(interval, 9)

        # Calculate total frames needed including skips
        total_frames_needed = num_frames * (frame_skip + 1)

        # Create metadata for extraction
        metadata_row = {
            'video_name': video_path.stem,
            'video_path': str(video_path),
            'validated_start_frame': start_frame,
            'validated_end_frame': start_frame + total_frames_needed,
            'validated_frame_count': total_frames_needed,
            'valid': 'True',
            'error': ''
        }

        # Extract frames
        result = self.frame_extractor.extract_frames_from_metadata(
            metadata_row, return_frames=False
        )

        if not result['success']:
            return []

        # Select frames based on interval
        selected_frames = []
        for i in range(num_frames):
            frame_index = i * (frame_skip + 1)
            if frame_index < len(result['frame_paths']):
                selected_frames.append(result['frame_paths'][frame_index])

        return selected_frames

    def _create_gif_with_gray_frames(self,
                                     frame_paths: List[Path],
                                     duration_ms: int,
                                     gif_id: str,
                                     video_name: str,
                                     num_frames: int,
                                     interval: str) -> Optional[Path]:
        """Create GIF with gray ending frames following old CoVLA pattern."""
        try:
            frames = []

            # Load and process content frames
            for frame_path in frame_paths:
                img = cv2.imread(str(frame_path))
                if img is None:
                    print(f"Could not load frame: {frame_path}")
                    continue

                # Resize to 360p (matching old code)
                img_resized = self._resize_to_360p(img)

                # Convert BGR to RGB for PIL
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)

                # Convert to palette mode with better color quality (256 colors max)
                pil_img = pil_img.convert('P', palette=Image.ADAPTIVE, colors=256)
                frames.append(pil_img)

            if not frames:
                return None

            # Add gray ending frames - at least 500ms worth
            num_gray_frames = max(1, math.ceil(500 / duration_ms))
            width, height = frames[0].size

            print(f"Adding {num_gray_frames} gray frames ({num_gray_frames * duration_ms}ms) for interval {duration_ms}ms")

            # Create distinct gray frames to prevent deduplication
            for i in range(num_gray_frames):
                gray_frame_rgb = Image.new('RGB', (width, height), (125, 125, 125))

                # Add tiny variation to prevent frame deduplication by PIL
                pixels = gray_frame_rgb.load()
                pixels[i % width, i % height] = (124, 124, 124)

                gray_frame = gray_frame_rgb.convert('P', palette=Image.ADAPTIVE, colors=256)
                frames.append(gray_frame)

            # Save GIF
            save_path = self._get_save_path(gif_id, video_name, num_frames, interval)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            frames[0].save(
                str(save_path),
                save_all=True,
                append_images=frames[1:],
                duration=duration_ms,
                loop=0,
                optimize=False  # Disable to preserve all gray frames
            )

            print(f"Created GIF: {save_path} ({len(frames)} frames total)")
            return save_path

        except Exception as e:
            print(f"Error creating GIF: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _resize_to_360p(self, image: np.ndarray) -> np.ndarray:
        """Resize image to 360p while maintaining aspect ratio."""
        height, width = image.shape[:2]
        target_height = 360
        target_width = int((width * target_height) / height)

        if target_width > 640:
            target_width = 640
            target_height = int((height * target_width) / width)

        return cv2.resize(image, (target_width, target_height))

    def _generate_gif_id(self, video_name: str, start_frame: int,
                        num_frames: int, interval: str) -> str:
        """Generate unique ID for GIF."""
        content = f"{video_name}_{start_frame}_{num_frames}_{interval}"
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def _check_existing_gif(self, gif_id: str) -> Optional[Path]:
        """Check if GIF already exists."""
        if self.storage_mode == "temp":
            # Search for any GIF with this ID in temp dir
            for gif_path in self.temp_dir.rglob(f"*{gif_id}*.gif"):
                if gif_path.exists():
                    return gif_path
        elif self.storage_mode == "persistent":
            for gif_path in self.persistent_dir.rglob(f"*{gif_id}*.gif"):
                if gif_path.exists():
                    return gif_path
        return None

    def _get_save_path(self, gif_id: str, video_name: str,
                      num_frames: int, interval: str) -> Path:
        """Get save path for GIF."""
        filename = f"{video_name}_{num_frames:02d}_{interval}_{gif_id}.gif"

        if self.storage_mode == "temp":
            return self.temp_dir / filename
        else:  # persistent
            return self.persistent_dir / f"{num_frames:02d}_{interval}" / filename

    def _cleanup_old_files(self):
        """Remove temporary files older than temp_lifetime_hours."""
        if not self.temp_dir.exists():
            return

        cutoff_time = time.time() - (self.temp_lifetime_hours * 3600)
        cleaned = 0

        for file_path in self.temp_dir.rglob("*.gif"):
            try:
                if file_path.stat().st_mtime < cutoff_time:
                    file_path.unlink()
                    cleaned += 1
            except Exception as e:
                print(f"Warning: Could not clean up {file_path}: {e}")

        if cleaned > 0:
            print(f"Cleaned up {cleaned} old GIF files")

    def _enforce_cache_size_limit(self):
        """Enforce cache size limit using LRU eviction."""
        if not self.temp_dir.exists():
            return

        # Calculate current cache size
        total_size = 0
        file_info = []

        for file_path in self.temp_dir.rglob("*.gif"):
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

                    if total_size <= max_size_bytes * 0.8:
                        break
                except Exception as e:
                    print(f"Warning: Could not evict {file_path}: {e}")

            if evicted > 0:
                print(f"Evicted {evicted} GIF files due to cache size limit")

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

        for file_path in self.temp_dir.rglob("*.gif"):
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

    def cleanup_all(self):
        """Clean up all temporary files."""
        if self.storage_mode == "temp" and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print(f"Cleaned up all temporary GIFs from {self.temp_dir}")
            except Exception as e:
                print(f"Warning: Could not clean up temp directory: {e}")


if __name__ == "__main__":
    print("VENUSS GIF Manager")
    print("Time intervals:", list(GifManager.TIME_INTERVALS.keys()))

    # Simple test
    manager = GifManager(storage_mode="temp")
    print(f"Manager created with {manager.storage_mode} mode")
    print(f"Temp directory: {manager.temp_dir}")
