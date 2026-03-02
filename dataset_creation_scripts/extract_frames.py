#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Frame Extraction

Extracts video frames from different datasets based on longest temporal intervals:
- CoVLA: From MP4 videos using temporal segments
- Honda Scenes: From MP4 videos using temporal annotations

Usage:
    python dataset_creation_scripts/extract_frames.py --dataset covla
    python dataset_creation_scripts/extract_frames.py --dataset hsd
"""

import argparse
import csv
import cv2
import os
import sys
from pathlib import Path
from typing import Dict, Any

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, DATASETS


def create_directory(directory: Path):
    """Create directory if it doesn't exist"""
    directory.mkdir(parents=True, exist_ok=True)


def extract_frames_from_video(video_path: Path, output_dir: Path, start_frame: int, end_frame: int, frame_count: int, base_name: str) -> bool:
    """
    Extract frames from video and save them as JPG images.

    Args:
        video_path: Path to the input video file
        output_dir: Directory to save extracted frames
        start_frame: Starting frame number
        end_frame: Ending frame number
        frame_count: Expected number of frames
        base_name: Base name for output files

    Returns:
        True if extraction successful, False otherwise
    """
    if not video_path.exists():
        print(f"Warning: Video file not found: {video_path}")
        return False

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Cannot open video file: {video_path}")
        return False

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"    Processing: {video_path.name}")
    print(f"    FPS: {fps:.2f}, Total frames: {total_frames}")
    print(f"    Extracting frames {start_frame}-{end_frame} ({frame_count} frames)")

    # Validate frame range
    if end_frame >= total_frames:
        print(f"    Warning: End frame {end_frame} exceeds video length {total_frames}")
        end_frame = total_frames - 1
        frame_count = end_frame - start_frame + 1

    # Set frame position to start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Create output directory
    create_directory(output_dir)

    # Extract frames
    extracted_count = 0
    current_frame = start_frame

    while extracted_count < frame_count and current_frame <= end_frame:
        # Read frame
        success, frame = cap.read()

        if not success:
            print(f"    Warning: Failed to read frame {current_frame}")
            break

        # Save frame as JPG with format: basename_framenum.jpg
        output_file = output_dir / f"{base_name}_{current_frame:06d}.jpg"
        cv2.imwrite(str(output_file), frame)

        extracted_count += 1
        current_frame += 1

    # Release video capture
    cap.release()

    print(f"    Extracted {extracted_count} frames to {output_dir}")
    return extracted_count > 0


def extract_covla_frames(config: Dict[str, Any], max_segments: int = None) -> Dict[str, Any]:
    """
    Extract frames from CoVLA videos based on longest intervals.
    """
    print("Extracting frames from CoVLA videos...")

    # Read the longest intervals CSV
    intervals_file = config['top_intervals_file']
    if not intervals_file.exists():
        raise FileNotFoundError(f"Intervals file not found: {intervals_file}")

    videos_dir = config['input_videos']
    frames_dir = config['output_frames']

    # Create frames directory
    create_directory(frames_dir)

    stats = {
        'total_segments': 0,
        'successful_extractions': 0,
        'failed_extractions': 0,
        'total_frames_extracted': 0
    }

    with open(intervals_file, 'r', encoding='utf-8') as csvfile:
        csv_reader = csv.DictReader(csvfile)
        rows = list(csv_reader)

        if max_segments:
            rows = rows[:max_segments]
            print(f"Processing first {max_segments} segments (test mode)")

        for i, row in enumerate(rows):
            # Parse CSV row
            file_name = row['file_name'].strip()
            scenario_id = row['scenario_id'].strip()
            start_frame = int(row['start_timestamp'])
            end_frame = int(row['end_timestamp'])
            frame_count = int(row['frame_count'])

            # Remove .jsonl extension to get video base name
            base_name = file_name.replace('.jsonl', '')

            # Create directory structure: frames/scenario_id/video_name/all_frames/
            scenario_dir = frames_dir / scenario_id
            video_dir = scenario_dir / base_name
            all_frames_dir = video_dir / 'all_frames'

            # Video file path
            video_path = videos_dir / f"{base_name}.mp4"

            print(f"\n[{i+1}/{len(rows)}] Processing segment:")
            print(f"  Scenario: {scenario_id}")
            print(f"  Video: {base_name}")
            print(f"  Frames: {start_frame}-{end_frame} ({frame_count} frames)")

            # Extract frames
            success = extract_frames_from_video(
                video_path, all_frames_dir, start_frame, end_frame, frame_count, base_name
            )

            # Update statistics
            stats['total_segments'] += 1
            if success:
                stats['successful_extractions'] += 1
                stats['total_frames_extracted'] += frame_count
            else:
                stats['failed_extractions'] += 1

            # Progress update every 10 segments
            if (i + 1) % 10 == 0:
                print(f"\nProgress: {i+1}/{len(rows)} segments processed")

    return stats


def extract_hsd_frames(config: Dict[str, Any], max_segments: int = None) -> Dict[str, Any]:
    """
    Extract frames from Honda Scenes videos based on longest intervals.
    """
    print("Extracting frames from Honda Scenes videos...")

    # Read the longest intervals CSV
    intervals_file = config['top_intervals_file']
    if not intervals_file.exists():
        raise FileNotFoundError(f"Intervals file not found: {intervals_file}")

    videos_dir = config['input_videos']  # This might need to be updated for Honda Scenes
    frames_dir = config['output_frames']

    # Create frames directory
    create_directory(frames_dir)

    stats = {
        'total_segments': 0,
        'successful_extractions': 0,
        'failed_extractions': 0,
        'total_frames_extracted': 0
    }

    with open(intervals_file, 'r', encoding='utf-8') as csvfile:
        csv_reader = csv.DictReader(csvfile)
        rows = list(csv_reader)

        if max_segments:
            rows = rows[:max_segments]
            print(f"Processing first {max_segments} segments (test mode)")

        for i, row in enumerate(rows):
            # Parse CSV row
            file_name = row['file_name'].strip()
            scenario_id = row['scenario_id'].strip()
            start_frame = int(row['start_timestamp'])
            end_frame = int(row['end_timestamp'])
            frame_count = int(row['frame_count'])

            # Remove .json extension to get video base name
            base_name = file_name.replace('.json', '')

            # Create directory structure: frames/scenario_id/video_name/all_frames/
            scenario_dir = frames_dir / scenario_id
            video_dir = scenario_dir / base_name
            all_frames_dir = video_dir / 'all_frames'

            # Video file path (assuming MP4 format)
            video_path = videos_dir / f"{base_name}.mp4"

            print(f"\n[{i+1}/{len(rows)}] Processing segment:")
            print(f"  Scenario: {scenario_id}")
            print(f"  Video: {base_name}")
            print(f"  Frames: {start_frame}-{end_frame} ({frame_count} frames)")

            # Extract frames
            success = extract_frames_from_video(
                video_path, all_frames_dir, start_frame, end_frame, frame_count, base_name
            )

            # Update statistics
            stats['total_segments'] += 1
            if success:
                stats['successful_extractions'] += 1
                stats['total_frames_extracted'] += frame_count
            else:
                stats['failed_extractions'] += 1

            # Progress update every 5 segments (Honda Scenes has fewer segments)
            if (i + 1) % 5 == 0:
                print(f"\nProgress: {i+1}/{len(rows)} segments processed")

    return stats


def print_extraction_summary(stats: Dict[str, Any], dataset_name: str, config: Dict[str, Any]):
    """
    Print a summary of the frame extraction results.
    """
    print(f"\n=== Frame Extraction Summary ===")
    print(f"Dataset: {dataset_name}")
    print(f"Output directory: {config['output_frames']}")
    print(f"")
    print(f"Total segments processed: {stats['total_segments']}")
    print(f"Successful extractions: {stats['successful_extractions']}")
    print(f"Failed extractions: {stats['failed_extractions']}")
    print(f"Success rate: {(stats['successful_extractions'] / stats['total_segments'] * 100):.1f}%")
    print(f"Total frames extracted: {stats['total_frames_extracted']:,}")
    print(f"")
    print(f"Frames directory structure:")
    print(f"  {config['output_frames']}/")
    print(f"  ├── scenario_id/")
    print(f"  │   ├── video_name/")
    print(f"  │   │   └── all_frames/")
    print(f"  │   │       ├── video_000001.jpg")
    print(f"  │   │       └── ...")
    print(f"Done!")


def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos based on longest intervals')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')
    parser.add_argument('--max-segments', type=int, default=None,
                       help='Maximum number of segments to process (for testing)')

    args = parser.parse_args()

    print(f"=== VENUSS Frame Extraction for {args.dataset.upper()} ===")

    # Get dataset configuration
    try:
        config = get_dataset_config(args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Check prerequisites
    intervals_file = config['top_intervals_file']
    if not intervals_file.exists():
        print(f"Error: Longest intervals file not found: {intervals_file}")
        print(f"Please run: python dataset_creation_scripts/extract_longest_intervals.py --dataset {args.dataset}")
        sys.exit(1)

    videos_dir = config['input_videos']
    if not videos_dir.exists():
        print(f"Warning: Videos directory not found: {videos_dir}")
        print(f"Please ensure videos are available at the configured path")

    # Extract frames based on dataset type
    try:
        if args.dataset == 'covla':
            stats = extract_covla_frames(config, args.max_segments)
        elif args.dataset == 'hsd':
            stats = extract_hsd_frames(config, args.max_segments)

        # Print summary
        print_extraction_summary(stats, config['name'], config)

    except Exception as e:
        print(f"Error during frame extraction: {e}")
        sys.exit(1)

    print(f"\nReady for: python scripts/create_collages.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()