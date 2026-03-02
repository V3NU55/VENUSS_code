#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Longest Intervals Extraction

Extracts the longest temporal intervals for each scenario type from different datasets:
- CoVLA: From scenario analysis of caption sequences
- Honda Scenes: From scenario analysis of JSON temporal annotations

Usage:
    python dataset_creation_scripts/extract_longest_intervals.py --dataset covla
    python dataset_creation_scripts/extract_longest_intervals.py --dataset hsd
"""

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, DATASETS


def extract_longest_intervals(input_csv: Path, output_csv: Path, top_n: int = 10) -> Dict[str, Any]:
    """
    Extract the top N longest intervals for each scenario_id from scenario_analysis.csv

    Args:
        input_csv: Path to the input scenario_analysis.csv file
        output_csv: Path to write the output CSV with top longest intervals
        top_n: Number of top intervals to extract per scenario_id (default: 10)

    Returns:
        Dictionary with extraction statistics
    """
    print(f"Processing {input_csv}")
    print(f"Extracting top {top_n} longest intervals per scenario...")

    # Dictionary to store intervals by scenario_id
    scenario_intervals = defaultdict(list)

    # Get the CSV header for later use
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)

    # Read the input CSV and organize data by scenario_id
    total_segments = 0
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                scenario_id = int(row['scenario_id'])
                frame_count = int(row['frame_count'])

                # Store row with its frame count for sorting
                scenario_intervals[scenario_id].append((frame_count, row))
                total_segments += 1

            except (ValueError, KeyError) as e:
                print(f"Warning: Skipping malformed row: {e}")
                continue

    print(f"Loaded {total_segments} total segments across {len(scenario_intervals)} scenarios")

    # Create output directory if it doesn't exist
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Write the output CSV with top intervals for each scenario_id
    total_extracted = 0
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        # Process scenario_ids in numeric order
        for scenario_id in sorted(scenario_intervals.keys()):
            # Sort intervals by frame_count in descending order
            sorted_intervals = sorted(scenario_intervals[scenario_id],
                                     key=lambda x: x[0],
                                     reverse=True)

            # Get top N longest intervals
            top_intervals = sorted_intervals[:top_n]

            # Write the top intervals for this scenario_id
            for frame_count, row in top_intervals:
                writer.writerow(row)
                total_extracted += 1

            # Report progress for scenarios with many segments
            if len(sorted_intervals) > 50:
                print(f"Scenario {scenario_id}: {len(top_intervals)} intervals extracted (from {len(sorted_intervals)} total)")

    # Generate statistics
    stats = {
        'total_input_segments': total_segments,
        'unique_scenarios': len(scenario_intervals),
        'total_extracted_segments': total_extracted,
        'top_n': top_n,
        'input_file': str(input_csv),
        'output_file': str(output_csv)
    }

    return stats


def print_extraction_summary(stats: Dict[str, Any], dataset_name: str):
    """
    Print a summary of the extraction results.
    """
    print(f"\n=== Longest Intervals Extraction Summary ===")
    print(f"Dataset: {dataset_name}")
    print(f"Input file: {stats['input_file']}")
    print(f"Output file: {stats['output_file']}")
    print(f"")
    print(f"Total input segments: {stats['total_input_segments']:,}")
    print(f"Unique scenarios: {stats['unique_scenarios']}")
    print(f"Top N per scenario: {stats['top_n']}")
    print(f"Total extracted segments: {stats['total_extracted_segments']:,}")
    print(f"Extraction ratio: {(stats['total_extracted_segments'] / stats['total_input_segments'] * 100):.1f}%")
    print(f"Done!")


def main():
    parser = argparse.ArgumentParser(description='Extract longest temporal intervals for scenarios')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')
    parser.add_argument('--top-n', type=int, default=10,
                       help='Number of top intervals to extract per scenario (default: 10)')

    args = parser.parse_args()

    print(f"=== VENUSS Longest Intervals Extraction for {args.dataset.upper()} ===")

    # Get dataset configuration
    try:
        config = get_dataset_config(args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Check for input file
    if args.dataset == 'covla':
        input_csv = config['output_base'] / 'scenario_analysis.csv'
        output_csv = config['top_intervals_file']
    elif args.dataset == 'hsd':
        input_csv = config['output_base'] / 'scenario_analysis.csv'
        output_csv = config['top_intervals_file']

    if not input_csv.exists():
        print(f"Error: Input file not found: {input_csv}")
        print(f"Please run: python dataset_creation_scripts/scenario_analysis.py --dataset {args.dataset}")
        sys.exit(1)

    # Extract longest intervals
    stats = extract_longest_intervals(input_csv, output_csv, args.top_n)

    # Print summary
    print_extraction_summary(stats, config['name'])

    # Additional dataset-specific information
    if args.dataset == 'covla':
        print(f"\nNext step: Frame extraction from CoVLA videos")
        print(f"Video source: {config['input_videos']}")
    elif args.dataset == 'hsd':
        print(f"\nNext step: Frame extraction from Honda Scenes videos")
        print(f"Video source: {config['input_videos']}")

    print(f"\nReady for: python dataset_creation_scripts/extract_frames.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()