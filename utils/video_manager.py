"""
VideoManager - Extract and serve video segments for human evaluation

Similar to GifManager but for video clips extracted from full videos.
"""

import subprocess
import cv2
from pathlib import Path
from typing import Optional, Dict
import tempfile
import time
import logging

logger = logging.getLogger(__name__)


class VideoManager:
    """
    Manages on-demand video segment extraction and caching.

    Extracts specific portions of videos based on start/end frames,
    stores them temporarily, and provides paths for serving.
    """

    def __init__(self, storage_mode: str = 'temp', temp_lifetime_hours: int = 2,
                 dataset_config: Dict = None):
        """
        Initialize VideoManager.

        Args:
            storage_mode: 'temp' for temporary storage with auto-cleanup
            temp_lifetime_hours: Hours to keep cached videos before cleanup
            dataset_config: Dataset configuration with paths
        """
        self.storage_mode = storage_mode
        self.temp_lifetime_hours = temp_lifetime_hours
        self.dataset_config = dataset_config

        # Setup temporary directory with dataset-specific subdirectory
        if storage_mode == 'temp':
            # Get dataset name from config, default to 'unknown'
            dataset_name = dataset_config.get('name', 'unknown').lower().replace(' ', '_') if dataset_config else 'unknown'
            self.temp_dir = Path(tempfile.gettempdir()) / 'venuss_videos' / dataset_name
            self.temp_dir.mkdir(parents=True, exist_ok=True)

        # Cache to avoid recreating the same video
        self.cache: Dict[str, Path] = {}

        # Get videos directory from dataset config
        self.videos_dir = dataset_config.get('input_videos') if dataset_config else None

        logger.info(f"VideoManager initialized: mode={storage_mode}, "
                   f"cache_dir={self.temp_dir if storage_mode == 'temp' else 'N/A'}")

    def create_video_clip(self, video_name: str, start_frame: int, end_frame: int,
                         fps: float = 20.0) -> Optional[Path]:
        """
        Extract a video segment from the full video using FFmpeg direct seek.

        This method uses FFmpeg's -ss (seek) flag to jump directly to the start frame,
        avoiding slow frame-by-frame iteration through long videos.

        Args:
            video_name: Name of the video file (e.g., 'fc3cef630140b512')
            start_frame: Starting frame number
            end_frame: Ending frame number
            fps: Frames per second (default 20.0 for CoVLA)

        Returns:
            Path to the extracted video clip, or None if extraction failed
        """
        # Create cache key
        cache_key = f"{video_name}_{start_frame}_{end_frame}"

        # Check cache
        if cache_key in self.cache and self.cache[cache_key].exists():
            logger.debug(f"Video clip cache hit: {cache_key}")
            return self.cache[cache_key]

        # Build paths
        if not self.videos_dir:
            logger.error("Videos directory not configured")
            return None

        input_video = Path(self.videos_dir) / f"{video_name}.mp4"
        if not input_video.exists():
            logger.error(f"Input video not found: {input_video}")
            return None

        # Output path
        output_video = self.temp_dir / f"{video_name}_{start_frame}_{end_frame}.mp4"

        logger.info(f"Extracting video clip: {video_name} frames {start_frame}-{end_frame}")

        try:
            # First, get video properties using OpenCV (fast, no frame reading)
            cap = cv2.VideoCapture(str(input_video))
            if not cap.isOpened():
                logger.error(f"Could not open video: {input_video}")
                return None

            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            # Use actual FPS from the video file to avoid speed changes
            output_fps = actual_fps if actual_fps > 0 else fps

            if abs(actual_fps - fps) > 0.1:
                logger.warning(f"  FPS mismatch: metadata={fps:.1f}, actual={actual_fps:.1f}, using actual={actual_fps:.1f}")

            # Calculate time positions
            start_time = start_frame / output_fps
            frame_count = end_frame - start_frame + 1
            duration = frame_count / output_fps

            logger.info(f"  Seeking to {start_time:.2f}s, extracting {duration:.2f}s ({frame_count} frames) @ {output_fps:.1f} fps")

            # Use FFmpeg with direct seek (-ss before -i for fast seeking)
            # -ss: seek to start position
            # -i: input file
            # -t: duration to extract
            # -c:v libx264: H.264 codec (browser-compatible)
            # -preset fast: encoding speed
            # -crf 23: quality (lower = better, 23 is good balance)
            # -r: output frame rate (preserve original)
            # -avoid_negative_ts make_zero: fix timestamp issues
            cmd = [
                'ffmpeg', '-y',
                '-ss', str(start_time),           # Seek to start (BEFORE -i for fast seek)
                '-i', str(input_video),            # Input file
                '-t', str(duration),               # Duration to extract
                '-c:v', 'libx264',                 # H.264 codec
                '-preset', 'fast',                 # Fast encoding
                '-crf', '23',                      # Quality
                '-r', str(output_fps),             # Output FPS (preserve original)
                '-avoid_negative_ts', 'make_zero', # Fix timestamp issues
                str(output_video)
            ]

            # Run FFmpeg
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=60,  # Increased timeout for larger segments
                text=True
            )

            if result.returncode != 0:
                logger.error(f"FFmpeg extraction failed: {result.stderr}")
                return None

            if not output_video.exists():
                logger.error(f"Output video not created: {output_video}")
                return None

            # Cache the result
            self.cache[cache_key] = output_video

            file_size_kb = output_video.stat().st_size / 1024
            logger.info(f"Video clip created: {output_video.name} ({frame_count} frames, "
                       f"{file_size_kb:.1f} KB)")
            return output_video

        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg extraction timed out for {video_name}")
            return None
        except Exception as e:
            logger.error(f"Error extracting video clip: {e}")
            import traceback
            traceback.print_exc()
            return None

    def cleanup_old_videos(self):
        """Remove cached videos older than temp_lifetime_hours"""
        if self.storage_mode != 'temp':
            return

        current_time = time.time()
        cutoff_time = current_time - (self.temp_lifetime_hours * 3600)

        removed_count = 0
        for video_path in self.temp_dir.glob('*.mp4'):
            if video_path.stat().st_mtime < cutoff_time:
                try:
                    video_path.unlink()
                    removed_count += 1
                    # Remove from cache
                    self.cache = {k: v for k, v in self.cache.items() if v != video_path}
                except Exception as e:
                    logger.warning(f"Failed to remove old video {video_path}: {e}")

        if removed_count > 0:
            logger.info(f"Cleaned up {removed_count} old video clips")

    def clear_cache(self):
        """Clear all cached videos"""
        if self.storage_mode != 'temp':
            return

        removed_count = 0
        for video_path in self.temp_dir.glob('*.mp4'):
            try:
                video_path.unlink()
                removed_count += 1
            except Exception as e:
                logger.warning(f"Failed to remove video {video_path}: {e}")

        self.cache.clear()
        logger.info(f"Cleared cache: removed {removed_count} video clips")

    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        if self.storage_mode != 'temp':
            return {'mode': self.storage_mode}

        videos = list(self.temp_dir.glob('*.mp4'))
        total_size = sum(v.stat().st_size for v in videos)

        return {
            'mode': self.storage_mode,
            'cached_videos': len(videos),
            'cache_size_mb': total_size / (1024 * 1024),
            'cache_dir': str(self.temp_dir),
            'lifetime_hours': self.temp_lifetime_hours
        }
