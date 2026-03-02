#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Scenario Extraction

Extracts unique driving scenarios from different datasets:
- CoVLA: From natural language captions
- Honda Scenes: From categorical scene annotations

Usage:
    python scripts/extract_scenarios.py --dataset covla
    python scripts/extract_scenarios.py --dataset hsd
"""

import argparse
import json
import glob
import os
import sys
from pathlib import Path
from typing import Set, List, Dict, Any
import itertools

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, create_output_directories, DATASETS


def extract_covla_scenarios(config: Dict[str, Any]) -> List[str]:
    """
    Extract unique driving scenarios from CoVLA captions.
    """
    print("Extracting scenarios from CoVLA captions...")

    unique_phrases = set()
    input_folder = config['input_captions']

    # Get all JSONL files in the input folder
    jsonl_files = glob.glob(str(input_folder / "*.jsonl"))

    if not jsonl_files:
        raise FileNotFoundError(f"No JSONL files found in {input_folder}")

    processed_files = 0

    # Process each file
    for file_path in jsonl_files:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                try:
                    # Parse JSON line
                    data = json.loads(line.strip())

                    # Extract plain caption from the first key (assumes structure like {"0": {...}})
                    first_key = next(iter(data))
                    plain_caption = data[first_key]['plain_caption']

                    # Get the first phrase (sentence before first period)
                    first_phrase = plain_caption.split('.')[0] + '.'
                    unique_phrases.add(first_phrase)

                except (json.JSONDecodeError, KeyError, StopIteration) as e:
                    print(f"Error processing line in {file_path}: {e}")
                    continue

        processed_files += 1
        if processed_files % 100 == 0:
            print(f"Processed {processed_files}/{len(jsonl_files)} files...")

    print(f"CoVLA processing complete. Found {len(unique_phrases)} unique scenarios.")
    return sorted(list(unique_phrases))


def extract_hsd_scenarios(config: Dict[str, Any]) -> List[str]:
    """
    Extract unique driving scenarios from Honda Scenes categorical annotations.
    """
    print("Extracting scenarios from Honda Scenes annotations...")

    # Get Honda Scenes categories from config
    categories = config['categories']

    # Generate scenario combinations
    scenarios = set()

    # Core scenario components
    road_places = categories['road_places']
    temporal_states = categories['temporal_states']
    road_types = categories['road_types']
    weather_conditions = categories['weather']
    surface_conditions = categories['surface']
    ambient_conditions = categories['ambient']

    # Generate realistic combinations
    # Not all combinations make sense (e.g., snow + sunny), so we'll be selective

    print("Generating scenario combinations...")

    # Strategy 1: Generate all road place + temporal combinations
    for place in road_places:
        for temporal in temporal_states:
            # Skip invalid combinations based on Honda Scenes structure
            if place in ['Merge_GoreOnLeft', 'Merge_GoreOnRight', 'Branch_GoreOnLeft', 'Branch_GoreOnRight']:
                if temporal == 'Entering':  # These only have approaching/passing
                    continue
            elif place == 'ZebraCrossing':
                if temporal in ['Entering', 'Passing']:  # Only has approaching
                    continue

            # Basic scenario with place + temporal
            base_scenario = f"{temporal} {place.replace('_', ' ')}"
            scenarios.add(base_scenario)

            # Add environmental context for major scenarios
            if place in ['Intersection (3 way)', 'Intersection (4 way)', 'Construction_zone']:
                for road_type in road_types[:3]:  # Local, Highway, Urban
                    for weather in weather_conditions[:4]:  # Sunny, Cloudy, Rain, Snow
                        for surface in surface_conditions[:2]:  # Dry, Wet
                            scenario = f"{temporal} {place.replace('_', ' ')} on {road_type.lower()} road in {weather.lower()} weather on {surface.lower()} surface"
                            scenarios.add(scenario)

    # Strategy 2: Generate environmental combinations without specific places
    for road_type in road_types:
        for weather in weather_conditions:
            for surface in surface_conditions:
                for ambient in ambient_conditions:
                    # Skip unrealistic combinations
                    if weather == 'Snow' and surface in ['Dry', 'Icy'] and ambient == 'Day':
                        continue
                    if weather == 'Sunny' and surface in ['Wet', 'Snow']:
                        continue

                    scenario = f"Driving on {road_type.lower()} road in {weather.lower()} weather on {surface.lower()} surface during {ambient.lower().replace('/', ' or ')}"
                    scenarios.add(scenario)

    # Convert to sorted list
    scenarios_list = sorted(list(scenarios))

    print(f"Honda Scenes processing complete. Generated {len(scenarios_list)} unique scenarios.")
    return scenarios_list


def save_scenarios(scenarios: List[str], output_file: Path, dataset_name: str):
    """
    Save scenarios to JSON file in VENUSS format.
    """
    print(f"Saving {len(scenarios)} scenarios to {output_file}")

    # Create output directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save in JSONL format (one JSON object per line) for compatibility
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, scenario in enumerate(scenarios):
            json_obj = {
                "id": i,
                "scenario": scenario,
                "dataset": dataset_name,
                "source": "extracted" if dataset_name == "covla" else "generated"
            }
            f.write(json.dumps(json_obj) + '\n')

    print(f"Scenarios saved successfully to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Extract driving scenarios from datasets')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')

    args = parser.parse_args()

    print(f"=== VENUSS Scenario Extraction for {args.dataset.upper()} ===")

    # Get dataset configuration
    try:
        config = get_dataset_config(args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Create output directories
    create_output_directories(args.dataset)

    # Extract scenarios based on dataset type
    if args.dataset == 'covla':
        scenarios = extract_covla_scenarios(config)
    elif args.dataset == 'hsd':
        scenarios = extract_hsd_scenarios(config)

    # Save results
    output_file = config['unique_scenarios_file']
    save_scenarios(scenarios, output_file, args.dataset)

    print(f"\n=== Summary ===")
    print(f"Dataset: {config['name']}")
    print(f"Total scenarios: {len(scenarios)}")
    print(f"Output file: {output_file}")
    print(f"Done!")


if __name__ == "__main__":
    main()