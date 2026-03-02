#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Frame Metadata Generation

Generates metadata files for on-demand frame extraction from different datasets:
- CoVLA: From MP4 videos using temporal segments
- Honda Scenes: From MP4 videos using temporal annotations

This approach saves disk space by storing only metadata instead of extracting actual frames.
Frames are extracted on-demand during evaluation or collage creation.

Usage:
    python dataset_creation_scripts/generate_frame_metadata.py --dataset covla
    python dataset_creation_scripts/generate_frame_metadata.py --dataset hsd
"""

import argparse
import csv
import cv2
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, DATASETS


def create_directory(directory: Path):
    """Create directory if it doesn't exist"""
    directory.mkdir(parents=True, exist_ok=True)


def validate_video_segment(video_path: Path, start_frame: int, end_frame: int, relative_path: str = None) -> Dict[str, Any]:
    """
    Validate video segment and return metadata.

    Args:
        video_path: Path to the input video file
        start_frame: Starting frame number
        end_frame: Ending frame number
        relative_path: Configurable path string for error messages

    Returns:
        Dictionary with validation results and video metadata
    """
    # Use relative path for error messages if provided, otherwise use filename only
    display_path = relative_path if relative_path else video_path.name

    if not video_path.exists():
        return {
            'valid': False,
            'error': f'Video file not found: {display_path}',
            'fps': None,
            'total_frames': None,
            'validated_start': start_frame,
            'validated_end': end_frame,
            'validated_count': 0
        }

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            'valid': False,
            'error': f'Cannot open video file: {display_path}',
            'fps': None,
            'total_frames': None,
            'validated_start': start_frame,
            'validated_end': end_frame,
            'validated_count': 0
        }

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Validate and adjust frame range if necessary

    # Check if start_frame is beyond video length
    if start_frame >= total_frames:
        return {
            'valid': False,
            'error': f'Start frame {start_frame} is beyond video length ({total_frames} frames)',
            'fps': fps,
            'total_frames': total_frames,
            'validated_start': start_frame,
            'validated_end': total_frames - 1,
            'validated_count': 0
        }

    validated_start = start_frame
    validated_end = min(end_frame, total_frames - 1)

    # Check if validated range is valid (end must be after start)
    if validated_end <= validated_start:
        return {
            'valid': False,
            'error': f'Invalid frame range: start={start_frame}, end={end_frame}, video has {total_frames} frames',
            'fps': fps,
            'total_frames': total_frames,
            'validated_start': validated_start,
            'validated_end': validated_end,
            'validated_count': 0
        }

    validated_count = validated_end - validated_start + 1

    return {
        'valid': True,
        'error': None,
        'fps': fps,
        'total_frames': total_frames,
        'validated_start': validated_start,
        'validated_end': validated_end,
        'validated_count': validated_count
    }


def generate_covla_frame_metadata(config: Dict[str, Any], max_segments: int = None) -> Dict[str, Any]:
    """
    Generate frame metadata for CoVLA videos based on longest intervals.
    """
    print("Generating frame metadata for CoVLA videos...")

    # Read the longest intervals CSV
    intervals_file = config['top_intervals_file']
    if not intervals_file.exists():
        raise FileNotFoundError(f"Intervals file not found: {intervals_file}")

    videos_dir = config['input_videos']
    metadata_dir = config['output_base']
    create_directory(metadata_dir)

    # Output metadata file
    metadata_file = metadata_dir / 'frame_extraction_metadata.csv'

    stats = {
        'total_segments': 0,
        'valid_segments': 0,
        'invalid_segments': 0,
        'total_frames_planned': 0
    }

    metadata_rows = []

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

            # Video file path
            video_path = videos_dir / f"{base_name}.mp4"
            relative_video_path = f"COVLA_DATASET_PATH/videos/{base_name}.mp4"

            print(f"\n[{i+1}/{len(rows)}] Validating segment:")
            print(f"  Scenario: {scenario_id}")
            print(f"  Video: {base_name}")
            print(f"  Planned frames: {start_frame}-{end_frame} ({frame_count} frames)")

            # Validate video segment
            validation = validate_video_segment(video_path, start_frame, end_frame, relative_video_path)

            # Create metadata row with relative path from config
            metadata_row = {
                'dataset': 'covla',
                'file_name': file_name,
                'video_name': base_name,
                'scenario_id': scenario_id,
                'scenario': row.get('scenario', ''),
                'video_path': relative_video_path,
                'original_start_frame': start_frame,
                'original_end_frame': end_frame,
                'original_frame_count': frame_count,
                'validated_start_frame': validation['validated_start'],
                'validated_end_frame': validation['validated_end'],
                'validated_frame_count': validation['validated_count'],
                'fps': validation['fps'],
                'total_video_frames': validation['total_frames'],
                'valid': validation['valid'],
                'error': validation['error'] or '',
                'output_dir': f"VENUSS_BASE/datasets/covla/frames/{scenario_id}/{base_name}/all_frames",
                'frame_name_pattern': f"{base_name}_{{frame_num:06d}}.jpg"
            }

            metadata_rows.append(metadata_row)

            # Update statistics
            stats['total_segments'] += 1
            if validation['valid']:
                stats['valid_segments'] += 1
                stats['total_frames_planned'] += validation['validated_count']
                print(f"    ✓ Valid: {validation['validated_count']} frames (FPS: {validation['fps']:.2f})")
            else:
                stats['invalid_segments'] += 1
                print(f"    ✗ Invalid: {validation['error']}")

            # Progress update every 10 segments
            if (i + 1) % 10 == 0:
                print(f"\nProgress: {i+1}/{len(rows)} segments validated")

    # Write metadata CSV
    with open(metadata_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'dataset', 'file_name', 'video_name', 'scenario_id', 'scenario',
            'video_path', 'original_start_frame', 'original_end_frame', 'original_frame_count',
            'validated_start_frame', 'validated_end_frame', 'validated_frame_count',
            'fps', 'total_video_frames', 'valid', 'error',
            'output_dir', 'frame_name_pattern'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    stats['metadata_file'] = str(metadata_file)
    return stats


def generate_hsd_frame_metadata(config: Dict[str, Any], max_segments: int = None) -> Dict[str, Any]:
    """
    Generate frame metadata for Honda Scenes videos based on longest intervals.
    """
    print("Generating frame metadata for Honda Scenes videos...")

    # Read the longest intervals CSV
    intervals_file = config['top_intervals_file']
    if not intervals_file.exists():
        raise FileNotFoundError(f"Intervals file not found: {intervals_file}")

    videos_dir = config['input_videos']
    metadata_dir = config['output_base']
    create_directory(metadata_dir)

    # Output metadata file
    metadata_file = metadata_dir / 'frame_extraction_metadata.csv'

    stats = {
        'total_segments': 0,
        'valid_segments': 0,
        'invalid_segments': 0,
        'total_frames_planned': 0
    }

    metadata_rows = []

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

            # Video file path (assuming MP4 format)
            video_path = videos_dir / f"{base_name}.mp4"
            relative_video_path = f"HSD_DATASET_PATH/VIDS/{base_name}.mp4"

            print(f"\n[{i+1}/{len(rows)}] Validating segment:")
            print(f"  Scenario: {scenario_id}")
            print(f"  Video: {base_name}")
            print(f"  Planned frames: {start_frame}-{end_frame} ({frame_count} frames)")

            # Validate video segment
            validation = validate_video_segment(video_path, start_frame, end_frame, relative_video_path)

            # Create metadata row with relative path from config
            metadata_row = {
                'dataset': 'hsd',
                'file_name': file_name,
                'video_name': base_name,
                'scenario_id': scenario_id,
                'scenario': row.get('scenario', ''),
                'video_path': relative_video_path,
                'original_start_frame': start_frame,
                'original_end_frame': end_frame,
                'original_frame_count': frame_count,
                'validated_start_frame': validation['validated_start'],
                'validated_end_frame': validation['validated_end'],
                'validated_frame_count': validation['validated_count'],
                'fps': validation['fps'],
                'total_video_frames': validation['total_frames'],
                'valid': validation['valid'],
                'error': validation['error'] or '',
                'output_dir': f"VENUSS_BASE/datasets/hsd/frames/{scenario_id}/{base_name}/all_frames",
                'frame_name_pattern': f"{base_name}_{{frame_num:06d}}.jpg"
            }

            metadata_rows.append(metadata_row)

            # Update statistics
            stats['total_segments'] += 1
            if validation['valid']:
                stats['valid_segments'] += 1
                stats['total_frames_planned'] += validation['validated_count']
                print(f"    ✓ Valid: {validation['validated_count']} frames (FPS: {validation['fps']:.2f})")
            else:
                stats['invalid_segments'] += 1
                print(f"    ✗ Invalid: {validation['error']}")

            # Progress update every 5 segments
            if (i + 1) % 5 == 0:
                print(f"\nProgress: {i+1}/{len(rows)} segments validated")

    # Write metadata CSV
    with open(metadata_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'dataset', 'file_name', 'video_name', 'scenario_id', 'scenario',
            'video_path', 'original_start_frame', 'original_end_frame', 'original_frame_count',
            'validated_start_frame', 'validated_end_frame', 'validated_frame_count',
            'fps', 'total_video_frames', 'valid', 'error',
            'output_dir', 'frame_name_pattern'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    stats['metadata_file'] = str(metadata_file)
    return stats


def print_metadata_summary(stats: Dict[str, Any], dataset_name: str, config: Dict[str, Any]):
    """
    Print a summary of the metadata generation results.
    """
    print(f"\n=== Frame Metadata Generation Summary ===")
    print(f"Dataset: {dataset_name}")
    print(f"Metadata file: {stats['metadata_file']}")
    print(f"")
    print(f"Total segments processed: {stats['total_segments']}")
    print(f"Valid segments: {stats['valid_segments']}")
    print(f"Invalid segments: {stats['invalid_segments']}")
    print(f"Success rate: {(stats['valid_segments'] / stats['total_segments'] * 100):.1f}%")
    print(f"Total frames available for extraction: {stats['total_frames_planned']:,}")
    print(f"")
    print(f"Metadata includes:")
    print(f"  • Video validation results")
    print(f"  • Frame range adjustments")
    print(f"  • FPS and total frame counts")
    print(f"  • Output directory structure")
    print(f"  • Frame naming patterns")
    print(f"Done! Ready for on-demand frame extraction.")


def main():
    parser = argparse.ArgumentParser(description='Generate frame extraction metadata for on-demand processing')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')
    parser.add_argument('--max-segments', type=int, default=None,
                       help='Maximum number of segments to process (for testing)')

    args = parser.parse_args()

    print(f"=== VENUSS Frame Metadata Generation for {args.dataset.upper()} ===")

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

    # Generate metadata based on dataset type
    try:
        if args.dataset == 'covla':
            stats = generate_covla_frame_metadata(config, args.max_segments)
        elif args.dataset == 'hsd':
            stats = generate_hsd_frame_metadata(config, args.max_segments)

        # Print summary
        print_metadata_summary(stats, config['name'], config)

    except Exception as e:
        print(f"Error during metadata generation: {e}")
        sys.exit(1)

    print(f"\nNext: Create on-demand frame extraction utility")
    print(f"      Generate collages using metadata: python scripts/create_collages.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()