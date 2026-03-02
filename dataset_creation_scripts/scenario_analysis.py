#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Scenario Analysis

Analyzes temporal patterns in driving scenarios for different datasets:
- CoVLA: From temporal caption sequences
- Honda Scenes: From JSON temporal annotations

Usage:
    python dataset_creation_scripts/scenario_analysis.py --dataset covla
    python dataset_creation_scripts/scenario_analysis.py --dataset hsd
"""

import argparse
import json
import csv
import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, create_output_directories, DATASETS


def load_unique_scenarios(file_path: Path) -> Tuple[List[str], Dict[str, int]]:
    """
    Load unique scenarios from the scenarios file.
    Returns scenarios list and scenario_id mapping.
    """
    scenarios = []
    scenario_ids = {}

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                scenario = data['scenario']
                scenario_id = data['id']
                scenarios.append(scenario)
                scenario_ids[scenario] = scenario_id
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not parse line in {file_path}: {e}")

    return scenarios, scenario_ids


def process_covla_caption_file(file_path: str, unique_scenarios: List[str], scenario_ids: Dict[str, int]) -> List[Dict[str, Any]]:
    """
    Process a single CoVLA JSONL caption file to extract scenario temporal segments.
    """
    scenario_segments = []
    current_scenario = None
    start_timestamp = None

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                # Parse the JSON line
                data = json.loads(line.strip())
                # Get the frame number (key) and extract plain caption
                frame_number = list(data.keys())[0]
                plain_caption = data[frame_number]["plain_caption"]

                # Extract the first phrase (everything up to the first period)
                first_phrase = plain_caption.split(".")[0].strip() + "."

                # If this is a new scenario or the first line
                if current_scenario != first_phrase:
                    # If we already had a scenario, add it to our results
                    if current_scenario is not None:
                        # Find the scenario in our unique scenarios list
                        scenario_id = scenario_ids.get(current_scenario)
                        if scenario_id is not None:
                            scenario_segments.append({
                                'scenario_id': scenario_id,
                                'scenario': current_scenario,
                                'start_timestamp': start_timestamp,
                                'end_timestamp': line_num - 1,
                                'frame_count': (line_num - 1) - start_timestamp + 1
                            })

                    # Start tracking the new scenario
                    current_scenario = first_phrase
                    start_timestamp = line_num

            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not parse line {line_num} in {file_path}: {e}")
                continue

    # Add the last scenario
    if current_scenario is not None:
        scenario_id = scenario_ids.get(current_scenario)
        if scenario_id is not None:
            scenario_segments.append({
                'scenario_id': scenario_id,
                'scenario': current_scenario,
                'start_timestamp': start_timestamp,
                'end_timestamp': line_num,
                'frame_count': line_num - start_timestamp + 1
            })

    return scenario_segments


def process_hsd_annotation_file(json_file: str, csv_file: str, unique_scenarios: List[str], scenario_ids: Dict[str, int]) -> List[Dict[str, Any]]:
    """
    Process Honda Scenes JSON and CSV annotation files to extract scenario temporal segments
    with structured annotations from CSV for comprehensive question generation.
    """
    scenario_segments = []

    # Read JSON temporal annotations
    if not os.path.exists(json_file):
        print(f"Warning: JSON file not found: {json_file}")
        return scenario_segments

    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Warning: Could not parse JSON file {json_file}: {e}")
        return scenario_segments

    # Extract annotations from data wrapper
    annotations = json_data.get('data', [])

    # Check if CSV file exists for structured annotations
    csv_path = Path(csv_file)
    has_csv = csv_path.exists()

    # Import CSV parser if available
    if has_csv:
        try:
            # Import the CSV parser
            from hsd_csv_parser import parse_csv_annotations, format_structured_scenario_text
        except ImportError:
            print(f"Warning: CSV parser not available, using text-based scenario descriptions")
            has_csv = False

    # Extract temporal intervals from JSON annotations
    for annotation in annotations:
        if annotation.get('timestampType') == 'interval':
            category = annotation.get('category', '')
            attributes = annotation.get('attributes', [])

            # Extract start and end times
            start_time = None
            end_time = None
            condition_type = None
            locality = None

            for attr in attributes:
                if attr['name'] == 'Start time':
                    start_time = attr['value']
                elif attr['name'] == 'End time':
                    end_time = attr['value']
                elif attr['name'] == 'Condition Type':
                    condition_type = attr['value']
                elif attr['name'] in ['Intersection Type', 'Locality']:
                    locality = attr['value']

            if start_time and end_time:
                # Convert time to frame numbers (assuming 30fps)
                start_frame = time_to_frame(start_time)
                end_frame = time_to_frame(end_time)

                # Parse CSV annotations for this interval if available
                structured_annotations = None
                if has_csv:
                    structured_annotations = parse_csv_annotations(csv_path, start_frame, end_frame)

                # Generate scenario description
                if structured_annotations:
                    # Use structured CSV data to generate scenario text
                    scenario_text = format_structured_scenario_text(structured_annotations)
                else:
                    # Fallback to old text-based method
                    if locality:
                        scenario_text = f"{locality} {category}"
                    else:
                        scenario_text = f"{category}"

                    if condition_type:
                        scenario_text += f" in {condition_type} conditions"

                # Find matching scenario in our unique scenarios
                matching_scenario = None
                for scenario in unique_scenarios:
                    if category.lower().replace('_', ' ').replace('(', '').replace(')', '') in scenario.lower():
                        if not locality or locality.lower() in scenario.lower():
                            matching_scenario = scenario
                            break

                if matching_scenario:
                    scenario_id = scenario_ids.get(matching_scenario)
                    if scenario_id is not None:
                        segment = {
                            'scenario_id': scenario_id,
                            'scenario': matching_scenario,
                            'start_timestamp': start_frame,
                            'end_timestamp': end_frame,
                            'frame_count': end_frame - start_frame + 1
                        }

                        # Add structured annotations if available
                        if structured_annotations:
                            segment['structured_annotations'] = structured_annotations

                        scenario_segments.append(segment)

    return scenario_segments


def time_to_frame(time_str: str, fps: int = 30) -> int:
    """
    Convert time string (HH:MM:SS) to frame number.
    """
    try:
        parts = time_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2])
        total_seconds = hours * 3600 + minutes * 60 + seconds
        return int(total_seconds * fps)
    except (ValueError, IndexError):
        return 0


def generate_covla_analysis(config: Dict[str, Any], unique_scenarios: List[str], scenario_ids: Dict[str, int], max_files: int = None) -> str:
    """
    Generate scenario analysis CSV for CoVLA dataset.
    """
    print("Generating CoVLA scenario analysis...")

    output_file = config['output_base'] / 'scenario_analysis.csv'
    captions_dir = config['input_captions']

    # Create output directory
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write header
        csv_writer.writerow([
            'file_name',
            'scenario_id',
            'scenario',
            'start_timestamp',
            'end_timestamp',
            'frame_count'
        ])

        # Process JSONL files in the captions directory
        files_processed = 0
        total_segments_found = 0

        all_files = [f for f in os.listdir(captions_dir) if f.endswith('.jsonl')]
        total_files = len(all_files)

        if max_files:
            all_files = all_files[:max_files]

        for filename in all_files:
            file_path = os.path.join(captions_dir, filename)

            # Report progress every 100 files
            if files_processed % 100 == 0:
                print(f"Processing file {files_processed}/{len(all_files)} ({filename})...")

            # Get scenario segments for this file
            segments = process_covla_caption_file(file_path, unique_scenarios, scenario_ids)

            # Write results to CSV
            for segment in segments:
                csv_writer.writerow([
                    filename,
                    segment['scenario_id'],
                    segment['scenario'],
                    segment['start_timestamp'],
                    segment['end_timestamp'],
                    segment['frame_count']
                ])
                total_segments_found += 1

            files_processed += 1

        print(f"Processed {files_processed} files.")
        print(f"Total scenario segments found: {total_segments_found}")

    return str(output_file)


def generate_hsd_analysis(config: Dict[str, Any], unique_scenarios: List[str], scenario_ids: Dict[str, int], max_files: int = None) -> str:
    """
    Generate scenario analysis CSV for Honda Scenes dataset.
    """
    print("Generating Honda Scenes scenario analysis...")

    output_file = config['output_base'] / 'scenario_analysis.csv'
    annotations_dir = config['input_annotations_json']

    # Create output directory
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write header with structured annotation fields
        csv_writer.writerow([
            'file_name',
            'scenario_id',
            'scenario',
            'start_timestamp',
            'end_timestamp',
            'frame_count',
            # Environmental conditions
            'road_type', 'weather', 'surface', 'ambient',
            # Place classes and phases
            'intersection_3way', 'intersection_4way', 'intersection_5way',
            'construction_zone', 'overhead_bridge', 'rail_crossing', 'tunnel',
            'zebra_crossing', 'no_signal_intersection', 'stop_intersection',
            'merge_gore_left', 'merge_gore_right', 'branch_gore_left', 'branch_gore_right',
            # Derived fields
            'primary_scenario', 'scene_complexity'
        ])

        # Process JSON annotation files
        files_processed = 0
        total_segments_found = 0

        json_files = glob.glob(str(annotations_dir / "*.json"))

        if max_files:
            json_files = json_files[:max_files]

        for json_file in json_files:
            filename = os.path.basename(json_file)
            # Construct CSV file path - CSV files are in different directory
            base_name = filename.replace('.json', '.csv')
            csv_annotations_dir = config.get('input_annotations_csv')
            if csv_annotations_dir:
                csv_file = str(csv_annotations_dir / base_name)
            else:
                csv_file = json_file.replace('.json', '.csv')

            # Report progress - show every file for better visibility
            print(f"Processing file {files_processed}/{len(json_files)} ({filename})...")

            # Get scenario segments for this file
            segments = process_hsd_annotation_file(json_file, csv_file, unique_scenarios, scenario_ids)
            print(f"  -> Found {len(segments)} segments in {filename}")

            # Write results to CSV
            for segment in segments:
                # Get structured annotations if available
                structured = segment.get('structured_annotations', {})

                csv_writer.writerow([
                    filename,
                    segment['scenario_id'],
                    segment['scenario'],
                    segment['start_timestamp'],
                    segment['end_timestamp'],
                    segment['frame_count'],
                    # Environmental conditions
                    structured.get('Types', 0),
                    structured.get('Weather', 0),
                    structured.get('Surface', 0),
                    structured.get('Ambient', 0),
                    # Place classes
                    structured.get('Intersection (3 way)', 0),
                    structured.get('Intersection (4 way)', 0),
                    structured.get('Intersection (5 way & more)', 0),
                    structured.get('Construction_zone', 0),
                    structured.get('Overhead_bridge/under_overpass', 0),
                    structured.get('Rail_crossing', 0),
                    structured.get('Tunnel', 0),
                    structured.get('ZebraCrossing', 0),
                    structured.get('NoSignalIntersection', 0),
                    structured.get('StopIntersection', 0),
                    structured.get('Merge_GoreOnLeft', 0),
                    structured.get('Merge_GoreOnRight', 0),
                    structured.get('Branch_GoreOnLeft', 0),
                    structured.get('Branch_GoreOnRight', 0),
                    # Derived fields
                    structured.get('primary_scenario', ''),
                    structured.get('scene_complexity', 0)
                ])
                total_segments_found += 1

            files_processed += 1

        print(f"Processed {files_processed} files.")
        print(f"Total scenario segments found: {total_segments_found}")

    return str(output_file)


def main():
    parser = argparse.ArgumentParser(description='Analyze scenario temporal patterns in datasets')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')
    parser.add_argument('--max-files', type=int, default=None,
                       help='Maximum number of files to process (for testing)')

    args = parser.parse_args()

    print(f"=== VENUSS Scenario Analysis for {args.dataset.upper()} ===")

    # Get dataset configuration
    try:
        config = get_dataset_config(args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Load unique scenarios
    scenarios_file = config['unique_scenarios_file']
    if not scenarios_file.exists():
        print(f"Error: Scenarios file not found: {scenarios_file}")
        print(f"Please run: python scripts/extract_scenarios.py --dataset {args.dataset}")
        sys.exit(1)

    print(f"Loading scenarios from {scenarios_file}")
    unique_scenarios, scenario_ids = load_unique_scenarios(scenarios_file)
    print(f"Loaded {len(unique_scenarios)} unique scenarios")

    # Generate analysis based on dataset type
    if args.dataset == 'covla':
        output_file = generate_covla_analysis(config, unique_scenarios, scenario_ids, args.max_files)
    elif args.dataset == 'hsd':
        output_file = generate_hsd_analysis(config, unique_scenarios, scenario_ids, args.max_files)

    print(f"\n=== Summary ===")
    print(f"Dataset: {config['name']}")
    print(f"Output file: {output_file}")
    print(f"Done!")


if __name__ == "__main__":
    main()