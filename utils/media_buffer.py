#!/usr/bin/env python3
"""
VENUSS Media Buffer Manager

Implements efficient media pre-generation to eliminate loading delays:
- Pre-generates item #0 for each mode at startup (if not exists)
- Maintains per-user rolling buffer (current + next)
- Background thread generates N+1 while user evaluates N
- Automatic cleanup of old items
"""

import threading
import time
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime


class MediaBufferManager:
    """Manages media pre-generation and buffering for smooth evaluation experience"""

    # Class-level cache for first items (one per dataset + mode)
    # Key format: "{dataset}_{mode}" e.g., "covla_gif", "hsd_video"
    _first_item_cache = {}
    _first_item_lock = threading.Lock()

    # Per-user buffers
    _user_buffers = {}  # {evaluator_id: {index: media_path}}
    _user_locks = {}  # {evaluator_id: threading.Lock}
    _prefetch_threads = {}  # {evaluator_id: threading.Thread}

    def __init__(self, evaluator_id: str, evaluation_manager):
        """Initialize buffer for specific evaluator"""
        self.evaluator_id = evaluator_id
        self.evaluation_manager = evaluation_manager

        # Create per-user lock if doesn't exist
        if evaluator_id not in MediaBufferManager._user_locks:
            MediaBufferManager._user_locks[evaluator_id] = threading.Lock()

        # Create per-user buffer if doesn't exist
        if evaluator_id not in MediaBufferManager._user_buffers:
            MediaBufferManager._user_buffers[evaluator_id] = {}

    @classmethod
    def initialize_first_items(cls, evaluation_manager, dataset: str):
        """
        Initialize item #0 for all modes at startup.
        This is now a no-op since we generate on-demand.
        Kept for API compatibility.

        Args:
            evaluation_manager: HumanEvaluationManager instance
            dataset: Dataset name (covla/hsd)
        """
        print(f"[MediaBuffer] Buffer system initialized for dataset: {dataset}")
        print(f"[MediaBuffer] Item #0 will be cached on first generation per mode")

    def get_media(self, index: int, eval_item: Dict, presentation_mode: str) -> Optional[str]:
        """
        Get media for specific index. Returns immediately if cached, waits if generating, generates if needed.

        Args:
            index: Evaluation item index
            eval_item: Evaluation item dictionary
            presentation_mode: video/gif/collage

        Returns:
            Path to media file or None
        """
        # Check if it's the first item and in global cache
        if index == 0:
            dataset = self.evaluation_manager.dataset
            cache_key = f"{dataset}_{presentation_mode}"
            with MediaBufferManager._first_item_lock:
                cached_path = MediaBufferManager._first_item_cache.get(cache_key)
                if cached_path:
                    # Verify file still exists before using cache
                    if Path(cached_path).exists():
                        print(f"[MediaBuffer] Using globally cached item #0 for {dataset} {presentation_mode} mode")
                        return cached_path
                    else:
                        print(f"[MediaBuffer] Cached item #0 for {dataset} {presentation_mode} no longer exists, regenerating...")
                        MediaBufferManager._first_item_cache[cache_key] = None

        # Check user's buffer (key includes dataset and presentation mode to avoid cross-dataset conflicts)
        dataset = self.evaluation_manager.dataset
        buffer_key = f"{dataset}_{index}_{presentation_mode}"
        with MediaBufferManager._user_locks[self.evaluator_id]:
            if buffer_key in MediaBufferManager._user_buffers[self.evaluator_id]:
                media_path = MediaBufferManager._user_buffers[self.evaluator_id][buffer_key]
                print(f"[MediaBuffer] Using buffered item #{index} ({dataset} {presentation_mode}) for user {self.evaluator_id}")
                return media_path

        # Check if background thread is already generating this item
        thread_key = f"{self.evaluator_id}_{index}_{presentation_mode}"
        if thread_key in MediaBufferManager._prefetch_threads:
            thread = MediaBufferManager._prefetch_threads[thread_key]
            if thread.is_alive():
                print(f"[MediaBuffer] Waiting for background generation of item #{index}...")
                thread.join(timeout=30)  # Wait up to 30 seconds

                # Check if it's now in the buffer
                buffer_key = f"{dataset}_{index}_{presentation_mode}"
                with MediaBufferManager._user_locks[self.evaluator_id]:
                    if buffer_key in MediaBufferManager._user_buffers[self.evaluator_id]:
                        media_path = MediaBufferManager._user_buffers[self.evaluator_id][buffer_key]
                        print(f"[MediaBuffer] Background generation completed for item #{index}")
                        return media_path

        # Not cached and not generating, generate now (blocking)
        print(f"[MediaBuffer] Cache miss for item #{index} ({dataset} {presentation_mode}), generating now...")
        media_path = self._generate_media(eval_item, presentation_mode)

        if media_path:
            # Cache it in user's buffer
            buffer_key = f"{dataset}_{index}_{presentation_mode}"
            with MediaBufferManager._user_locks[self.evaluator_id]:
                MediaBufferManager._user_buffers[self.evaluator_id][buffer_key] = media_path

            # If it's item #0, also cache globally for all future users
            if index == 0:
                dataset = self.evaluation_manager.dataset
                cache_key = f"{dataset}_{presentation_mode}"
                with MediaBufferManager._first_item_lock:
                    MediaBufferManager._first_item_cache[cache_key] = media_path
                    print(f"[MediaBuffer] Cached item #0 globally for {dataset} {presentation_mode} mode")

        return media_path

    def prefetch_next(self, next_index: int, next_eval_item: Dict, presentation_mode: str):
        """
        Start background thread to generate next item.

        Args:
            next_index: Index of next evaluation item
            next_eval_item: Next evaluation item dictionary
            presentation_mode: video/gif/collage
        """
        # Check if already cached
        dataset = self.evaluation_manager.dataset
        buffer_key = f"{dataset}_{next_index}_{presentation_mode}"
        with MediaBufferManager._user_locks[self.evaluator_id]:
            if buffer_key in MediaBufferManager._user_buffers[self.evaluator_id]:
                print(f"[MediaBuffer] Item #{next_index} ({dataset} {presentation_mode}) already in buffer")
                return

        # Check if already generating
        thread_key = f"{self.evaluator_id}_{next_index}_{presentation_mode}"
        if thread_key in MediaBufferManager._prefetch_threads:
            if MediaBufferManager._prefetch_threads[thread_key].is_alive():
                print(f"[MediaBuffer] Already generating item #{next_index}")
                return

        # Start background generation
        print(f"[MediaBuffer] Starting background generation of item #{next_index}")
        thread = threading.Thread(
            target=self._prefetch_worker,
            args=(next_index, next_eval_item, presentation_mode),
            daemon=True
        )
        MediaBufferManager._prefetch_threads[thread_key] = thread
        thread.start()

    def _prefetch_worker(self, index: int, eval_item: Dict, presentation_mode: str):
        """Background worker that generates media"""
        try:
            dataset = self.evaluation_manager.dataset
            start_time = time.time()
            print(f"[MediaBuffer] Background: Generating item #{index} ({dataset} {presentation_mode})...")

            media_path = self._generate_media(eval_item, presentation_mode)

            if media_path:
                # Store in buffer with dataset-specific key
                buffer_key = f"{dataset}_{index}_{presentation_mode}"
                with MediaBufferManager._user_locks[self.evaluator_id]:
                    MediaBufferManager._user_buffers[self.evaluator_id][buffer_key] = media_path

                elapsed = time.time() - start_time
                print(f"[MediaBuffer] Background: ✓ Item #{index} ({dataset} {presentation_mode}) ready in {elapsed:.2f}s")
            else:
                print(f"[MediaBuffer] Background: ✗ Failed to generate item #{index} ({dataset} {presentation_mode})")

        except Exception as e:
            print(f"[MediaBuffer] Background: Error generating item #{index} ({presentation_mode}): {e}")
            import traceback
            traceback.print_exc()

    def _generate_media(self, eval_item: Dict, presentation_mode: str) -> Optional[str]:
        """Generate media based on presentation mode"""
        try:
            if presentation_mode == 'video':
                return self.evaluation_manager.generate_video_clip(eval_item)
            elif presentation_mode == 'gif':
                return self.evaluation_manager.generate_gif(eval_item)
            else:  # collage
                return self.evaluation_manager.generate_collage(eval_item)
        except Exception as e:
            print(f"[MediaBuffer] Error generating {presentation_mode}: {e}")
            return None

    def clear_position(self, index: int):
        """
        Clear cached media for a specific position (used when swapping scenes).
        Clears all presentation modes and datasets for this index.

        Args:
            index: Evaluation index to clear
        """
        with MediaBufferManager._user_locks[self.evaluator_id]:
            user_buffer = MediaBufferManager._user_buffers[self.evaluator_id]

            # Find all keys for this index (across all presentation modes and datasets)
            # Key format: "dataset_index_mode" (e.g., "covla_5_gif")
            keys_to_remove = []
            for key in user_buffer.keys():
                try:
                    parts = key.split('_')
                    # Index is second part in new format, or first part in old format
                    key_index = int(parts[1]) if len(parts) >= 3 else int(parts[0])
                    if key_index == index:
                        keys_to_remove.append(key)
                except (ValueError, IndexError):
                    continue

            if keys_to_remove:
                for key in keys_to_remove:
                    media_path = user_buffer.pop(key)

                    # Try to delete the file
                    try:
                        path = Path(media_path)
                        if path.exists() and path.parent.name.startswith('venuss_'):
                            # Only delete if in temp directory
                            path.unlink()
                            print(f"[MediaBuffer] Cleared cached media for position {index} ({key}): {media_path}")
                    except Exception as e:
                        print(f"[MediaBuffer] Warning: Could not delete {media_path}: {e}")
            else:
                print(f"[MediaBuffer] No cached media to clear for position {index}")

    def cleanup_old(self, current_index: int):
        """
        Remove old media files that are no longer needed.
        Keeps only current and next item.

        Args:
            current_index: Current evaluation index
        """
        with MediaBufferManager._user_locks[self.evaluator_id]:
            user_buffer = MediaBufferManager._user_buffers[self.evaluator_id]

            # Find keys to remove (anything < current_index - 1)
            # Buffer keys are now in format "dataset_index_mode" (e.g., "covla_5_gif")
            to_remove = []
            for key in user_buffer.keys():
                # Extract index from key (format: "dataset_index_mode")
                try:
                    parts = key.split('_')
                    # Key format: dataset_index_mode, so index is second part
                    key_index = int(parts[1]) if len(parts) >= 3 else int(parts[0])
                    if key_index < current_index - 1:
                        to_remove.append(key)
                except (ValueError, IndexError):
                    # Skip malformed keys
                    continue

            for key in to_remove:
                media_path = user_buffer.pop(key)

                # Try to delete the file
                try:
                    path = Path(media_path)
                    if path.exists() and path.parent.name.startswith('venuss_'):
                        # Only delete if in temp directory
                        path.unlink()
                        print(f"[MediaBuffer] Cleaned up old media ({key}): {media_path}")
                except Exception as e:
                    print(f"[MediaBuffer] Warning: Could not delete {media_path}: {e}")

    @classmethod
    def get_buffer_stats(cls) -> Dict[str, Any]:
        """Get statistics about buffer usage"""
        stats = {
            'first_items_cached': sum(1 for v in cls._first_item_cache.values() if v),
            'active_users': len(cls._user_buffers),
            'total_cached_items': sum(len(buf) for buf in cls._user_buffers.values()),
            'active_prefetch_threads': sum(1 for t in cls._prefetch_threads.values() if t.is_alive())
        }
        return stats

    @classmethod
    def cleanup_user(cls, evaluator_id: str):
        """Clean up all data for a specific user"""
        with cls._user_locks.get(evaluator_id, threading.Lock()):
            if evaluator_id in cls._user_buffers:
                buffer = cls._user_buffers.pop(evaluator_id)
                print(f"[MediaBuffer] Cleaned up buffer for user {evaluator_id} ({len(buffer)} items)")

            if evaluator_id in cls._user_locks:
                del cls._user_locks[evaluator_id]
