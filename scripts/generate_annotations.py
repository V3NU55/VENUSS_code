#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Annotation Generator

Generates ground truth annotations and answer keys for different datasets:
- CoVLA: Based on driving behavior scenarios
- Honda Scenes: Based on environmental classification scenarios

Usage:
    python scripts/generate_annotations.py --dataset covla
    python scripts/generate_annotations.py --dataset hsd
"""

import argparse
import json
import sys
import re
from pathlib import Path
from typing import Dict, List, Any

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, create_output_directories, DATASETS


def generate_covla_annotations(scenarios: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate CoVLA annotations based on driving behavior phrases.
    Uses the original 7-category classification system.
    """
    print("Generating CoVLA behavioral annotations...")

    annotations = []

    # CoVLA 7-Question System
    questions = [
        {
            "id": 1,
            "question": "Is the described object moving or stationary?",
            "options": ["A) Moving", "B) Stopping", "C) Stopped"]
        },
        {
            "id": 2,
            "question": "What direction is the described object moving?",
            "options": ["A) Straight", "B) Left", "C) Right"]
        },
        {
            "id": 3,
            "question": "How fast is the described object moving?",
            "options": ["A) Very high speed", "B) High speed", "C) Moderate speed", "D) Slowly"]
        },
        {
            "id": 4,
            "question": "Is there a car following the described object?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 5,
            "question": "Is the described object accelerating or decelerating?",
            "options": ["A) Accelerating", "B) Decelerating", "C) Constant speed"]
        },
        {
            "id": 6,
            "question": "What color is the traffic light?",
            "options": ["A) Red", "B) Yellow", "C) Green", "D) No traffic light"]
        },
        {
            "id": 7,
            "question": "Is the described object moving along a curve?",
            "options": ["A) Yes", "B) No"]
        }
    ]

    for scenario_data in scenarios:
        scenario = scenario_data['scenario']

        # Generate answer key based on scenario text
        answer_key = generate_covla_answer_key(scenario)

        annotation = {
            "id": scenario_data['id'],
            "scenario": scenario,
            "dataset": "covla",
            "questions": questions,
            "answer_key": answer_key,
            "evaluation_type": "behavioral_dynamics"
        }

        annotations.append(annotation)

    return annotations


def generate_hsd_annotations(scenarios: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate Honda Scenes annotations based on environmental classification.
    Uses the comprehensive 16-question system based on HSD CSV data.

    All 16 questions correspond to actual data available in the HSD CSV files:
    - Q1-Q4: Environmental conditions (road type, weather, surface, lighting)
    - Q5-Q14: Infrastructure features (intersection, traffic control, merge/branch,
              bridge/overpass, railway, tunnel, construction, zebra crossing,
              crosswalk, driveway)
    - Q15-Q16: Scenario context (primary scenario, vehicle position)
    """
    print("Generating Honda Scenes environmental annotations...")

    annotations = []

    # Honda Scenes 16-Question System (Direct CSV Data Only)
    questions = [
        # Environmental Conditions (4 questions - directly from CSV)
        {
            "id": 1,
            "question": "What type of road environment is this?",
            "options": ["A) Local", "B) Highway", "C) Ramp", "D) Urban", "E) Rural"]
        },
        {
            "id": 2,
            "question": "What are the current weather conditions?",
            "options": ["A) Sunny", "B) Cloudy", "C) Rain", "D) Snow", "E) Fog", "F) Hail"]
        },
        {
            "id": 3,
            "question": "What is the road surface condition?",
            "options": ["A) Dry", "B) Wet", "C) Icy", "D) Snow"]
        },
        {
            "id": 4,
            "question": "What is the lighting/time of day?",
            "options": ["A) Day", "B) Dawn/Dusk", "C) Night"]
        },

        # Infrastructure Questions (10 questions - directly from CSV)
        {
            "id": 5,
            "question": "Is there an intersection present in this scene?",
            "options": ["A) Yes, 3-way", "B) Yes, 4-way", "C) Yes, 5+ way", "D) No intersection"]
        },
        {
            "id": 6,
            "question": "What type of traffic control exists at the intersection (if present)?",
            "options": ["A) Traffic lights", "B) Stop sign", "C) No signal", "D) No intersection"]
        },
        {
            "id": 7,
            "question": "Is there a merge or branch scenario visible?",
            "options": ["A) Merge - gore on left", "B) Merge - gore on right", "C) Branch - gore on left", "D) Branch - gore on right", "E) No merge/branch"]
        },
        {
            "id": 8,
            "question": "Is there a bridge or overpass in this scene?",
            "options": ["A) Yes - overhead bridge", "B) Yes - under overpass", "C) No"]
        },
        {
            "id": 9,
            "question": "Is there a railway crossing visible?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 10,
            "question": "Is there a tunnel in this scene?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 11,
            "question": "Is there a construction zone visible?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 12,
            "question": "Is there a zebra crossing (marked pedestrian crossing) visible?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 13,
            "question": "Is there a regular crosswalk visible?",
            "options": ["A) Yes", "B) No"]
        },
        {
            "id": 14,
            "question": "Is there a driveway entrance/exit visible?",
            "options": ["A) Yes", "B) No"]
        },

        # Scenario Context (2 questions - from scenario text)
        {
            "id": 15,
            "question": "What is the primary road scenario in this scene?",
            "options": ["A) Intersection", "B) Merge/Branch", "C) Railway crossing", "D) Tunnel", "E) Bridge/Overpass", "F) Construction zone", "G) Zebra crossing", "H) Regular road"]
        },
        {
            "id": 16,
            "question": "What is the vehicle's position relative to the primary scenario?",
            "options": ["A) Approaching", "B) Entering/At", "C) Passing/Exiting", "D) No special scenario"]
        }
    ]

    for scenario_data in scenarios:
        scenario = scenario_data['scenario']

        # Generate answer key based on scenario text
        answer_key = generate_hsd_answer_key(scenario)

        annotation = {
            "id": scenario_data['id'],
            "scenario": scenario,
            "dataset": "hsd",
            "questions": questions,
            "answer_key": answer_key,
            "evaluation_type": "environmental_classification"
        }

        annotations.append(annotation)

    return annotations


def generate_covla_answer_key(scenario: str) -> str:
    """
    Generate answer key for CoVLA scenarios based on text analysis.
    Returns 7-character string (e.g., "ABCDBAC")
    """
    # Initialize with default answers
    answers = ["A", "A", "C", "B", "C", "D", "B"]  # Default reasonable answers

    scenario_lower = scenario.lower()

    # Question 1: Movement state
    if "stopped" in scenario_lower:
        answers[0] = "C"
    elif "stopping" in scenario_lower:
        answers[0] = "B"
    else:
        answers[0] = "A"  # Moving

    # Question 2: Direction
    if "left" in scenario_lower or "turning left" in scenario_lower:
        answers[1] = "B"
    elif "right" in scenario_lower or "turning right" in scenario_lower:
        answers[1] = "C"
    else:
        answers[1] = "A"  # Straight

    # Question 3: Speed
    if "very high speed" in scenario_lower:
        answers[2] = "A"
    elif "high speed" in scenario_lower:
        answers[2] = "B"
    elif "moderate speed" in scenario_lower or "moderate" in scenario_lower:
        answers[2] = "C"
    elif "slowly" in scenario_lower or "slow" in scenario_lower:
        answers[2] = "D"
    else:
        answers[2] = "C"  # Default moderate

    # Question 4: Following car
    if "following" in scenario_lower or "leading car" in scenario_lower:
        answers[3] = "A"
    else:
        answers[3] = "B"

    # Question 5: Acceleration
    if "acceleration" in scenario_lower and "deceleration" not in scenario_lower:
        answers[4] = "A"
    elif "deceleration" in scenario_lower:
        answers[4] = "B"
    else:
        answers[4] = "C"  # Constant

    # Question 6: Traffic light (mostly not mentioned in CoVLA)
    answers[5] = "D"  # No traffic light

    # Question 7: Curve
    if "curve" in scenario_lower or "curv" in scenario_lower:
        answers[6] = "A"
    else:
        answers[6] = "B"

    return "".join(answers)


def generate_hsd_answer_key(scenario: str) -> str:
    """
    Generate answer key for Honda Scenes scenarios based on text analysis.
    Returns 16-character string (e.g., "ABCDABCDABCDABCD")

    This function parses scenario text to generate answers.
    All 16 questions correspond to actual data in the HSD CSV files.
    """
    # Initialize with default answers (16 questions)
    answers = ["A"] * 16

    scenario_lower = scenario.lower()

    # Q1: Road environment type (CSV column: Types)
    if "local" in scenario_lower:
        answers[0] = "A"
    elif "highway" in scenario_lower:
        answers[0] = "B"
    elif "ramp" in scenario_lower:
        answers[0] = "C"
    elif "urban" in scenario_lower:
        answers[0] = "D"
    elif "rural" in scenario_lower:
        answers[0] = "E"
    else:
        answers[0] = "A"  # Default local

    # Q2: Weather conditions (CSV column: Weather)
    if "sunny" in scenario_lower:
        answers[1] = "A"
    elif "cloudy" in scenario_lower:
        answers[1] = "B"
    elif "rain" in scenario_lower:
        answers[1] = "C"
    elif "snow" in scenario_lower:
        answers[1] = "D"
    elif "fog" in scenario_lower:
        answers[1] = "E"
    elif "hail" in scenario_lower:
        answers[1] = "F"
    else:
        answers[1] = "A"  # Default sunny

    # Q3: Road surface condition (CSV column: Surface)
    if "dry" in scenario_lower:
        answers[2] = "A"
    elif "wet" in scenario_lower:
        answers[2] = "B"
    elif "icy" in scenario_lower:
        answers[2] = "C"
    elif "snow" in scenario_lower and "surface" in scenario_lower:
        answers[2] = "D"
    else:
        answers[2] = "A"  # Default dry

    # Q4: Lighting/time of day (CSV column: Ambient)
    # Note: Most scenario texts don't include this, so we default to Day
    # The actual CSV data has this information (1=Day, 2=Dawn/Dusk, 3=Night)
    if "night" in scenario_lower:
        answers[3] = "C"
    elif "dawn" in scenario_lower or "dusk" in scenario_lower:
        answers[3] = "B"
    else:
        answers[3] = "A"  # Default day

    # Q5: Intersection present (CSV columns: Intersection (3 way), (4 way), (5 way & more))
    has_3way = "intersection (3 way)" in scenario_lower or "3-way" in scenario_lower
    has_4way = "intersection (4 way)" in scenario_lower or "4-way" in scenario_lower
    has_5way = "intersection (5 way" in scenario_lower or "5+ way" in scenario_lower

    if has_3way:
        answers[4] = "A"
    elif has_4way:
        answers[4] = "B"
    elif has_5way:
        answers[4] = "C"
    elif "intersection" in scenario_lower:
        answers[4] = "A"  # Generic intersection, default to 3-way
    else:
        answers[4] = "D"  # No intersection

    # Q6: Traffic control at intersection (CSV columns: StopIntersection, NoSignalIntersection)
    if answers[4] != "D":  # If there's an intersection
        if "stopintersection" in scenario_lower or "stop sign" in scenario_lower:
            answers[5] = "B"
        elif "nosignalintersection" in scenario_lower or "no signal" in scenario_lower:
            answers[5] = "C"
        else:
            answers[5] = "A"  # Default to traffic lights
    else:
        answers[5] = "D"  # No intersection

    # Q7: Merge/branch scenario (CSV columns: Merge_GoreOnLeft/Right, Branch_GoreOnLeft/Right)
    if "merge_goreonleft" in scenario_lower or ("merge" in scenario_lower and "left" in scenario_lower):
        answers[6] = "A"
    elif "merge_goreonright" in scenario_lower or ("merge" in scenario_lower and "right" in scenario_lower):
        answers[6] = "B"
    elif "branch_goreonleft" in scenario_lower or ("branch" in scenario_lower and "left" in scenario_lower):
        answers[6] = "C"
    elif "branch_goreonright" in scenario_lower or ("branch" in scenario_lower and "right" in scenario_lower):
        answers[6] = "D"
    else:
        answers[6] = "E"  # No merge/branch

    # Q8: Bridge/overpass (CSV column: Overhead_bridge/under_overpass, values 1=overhead, 2=under)
    if "overhead_bridge" in scenario_lower or "overhead bridge" in scenario_lower:
        answers[7] = "A"  # Overhead bridge
    elif "under_overpass" in scenario_lower or "under overpass" in scenario_lower or "underpass" in scenario_lower:
        answers[7] = "B"  # Under overpass
    elif "bridge" in scenario_lower or "overpass" in scenario_lower:
        answers[7] = "A"  # Default to overhead if not specified
    else:
        answers[7] = "C"  # No bridge/overpass

    # Q9: Railway crossing (CSV column: Rail_crossing)
    if "rail_crossing" in scenario_lower or "railway" in scenario_lower:
        answers[8] = "A"
    else:
        answers[8] = "B"

    # Q10: Tunnel (CSV column: Tunnel)
    if "tunnel" in scenario_lower:
        answers[9] = "A"
    else:
        answers[9] = "B"

    # Q11: Construction zone (CSV column: Construction_zone)
    if "construction_zone" in scenario_lower or "construction" in scenario_lower:
        answers[10] = "A"
    else:
        answers[10] = "B"

    # Q12: Zebra crossing (CSV column: ZebraCrossing)
    if "zebracrossing" in scenario_lower or "zebra crossing" in scenario_lower:
        answers[11] = "A"
    else:
        answers[11] = "B"

    # Q13: Regular crosswalk (CSV column: Cross_walk)
    if "cross_walk" in scenario_lower or "crosswalk" in scenario_lower:
        answers[12] = "A"
    else:
        answers[12] = "B"

    # Q14: Driveway (CSV column: Driveway)
    if "driveway" in scenario_lower:
        answers[13] = "A"
    else:
        answers[13] = "B"

    # Q15: Primary road scenario (derived from scenario text)
    if "intersection" in scenario_lower:
        answers[14] = "A"
    elif "merge" in scenario_lower or "branch" in scenario_lower:
        answers[14] = "B"
    elif "rail_crossing" in scenario_lower or "railway" in scenario_lower:
        answers[14] = "C"
    elif "tunnel" in scenario_lower:
        answers[14] = "D"
    elif "bridge" in scenario_lower or "overpass" in scenario_lower:
        answers[14] = "E"
    elif "construction" in scenario_lower:
        answers[14] = "F"
    elif "zebracrossing" in scenario_lower or "zebra crossing" in scenario_lower:
        answers[14] = "G"
    else:
        answers[14] = "H"  # Regular road

    # Q16: Vehicle position relative to primary scenario (from scenario text)
    if "approaching" in scenario_lower:
        answers[15] = "A"
    elif "entering" in scenario_lower:
        answers[15] = "B"
    elif "passing" in scenario_lower:
        answers[15] = "C"
    else:
        answers[15] = "D"  # No special scenario

    return "".join(answers)


def generate_hsd_answer_key_from_csv(structured_annotations: Dict[str, Any]) -> str:
    """
    DEPRECATED: This function was for the old 11-question system.

    The new system uses 21 questions (see generate_hsd_annotations function).
    Answer keys are now generated from scenario text, not CSV data directly.

    This function is kept for reference but is no longer used in the pipeline.

    For CSV-based answer key generation, the logic should be integrated into
    scripts/generate_smart_hsd_intervals.py which reads CSV data directly.
    """
    raise NotImplementedError(
        "This function is deprecated. The new 21-question system uses "
        "text-based answer key generation in generate_hsd_answer_key()."
    )


def save_annotations(annotations: List[Dict[str, Any]], output_file: Path, dataset_name: str):
    """
    Save annotations to JSON file.
    """
    print(f"Saving {len(annotations)} annotations to {output_file}")

    # Create output directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save as JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)

    print(f"Annotations saved successfully to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate scenario annotations for datasets')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')

    args = parser.parse_args()

    print(f"=== VENUSS Annotation Generation for {args.dataset.upper()} ===")

    # Get dataset configuration
    try:
        config = get_dataset_config(args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Load scenarios
    scenarios_file = config['unique_scenarios_file']
    if not scenarios_file.exists():
        print(f"Error: Scenarios file not found: {scenarios_file}")
        print(f"Please run: python scripts/extract_scenarios.py --dataset {args.dataset}")
        sys.exit(1)

    print(f"Loading scenarios from {scenarios_file}")
    scenarios = []
    with open(scenarios_file, 'r', encoding='utf-8') as f:
        for line in f:
            scenarios.append(json.loads(line.strip()))

    print(f"Loaded {len(scenarios)} scenarios")

    # Generate annotations based on dataset type
    if args.dataset == 'covla':
        annotations = generate_covla_annotations(scenarios)
    elif args.dataset == 'hsd':
        annotations = generate_hsd_annotations(scenarios)

    # Save results
    output_file = config['scenario_annotations_file']
    save_annotations(annotations, output_file, args.dataset)

    # Generate summary statistics
    answer_keys = [ann['answer_key'] for ann in annotations]
    unique_answer_keys = set(answer_keys)

    print(f"\n=== Summary ===")
    print(f"Dataset: {config['name']}")
    print(f"Total annotations: {len(annotations)}")
    print(f"Unique answer keys: {len(unique_answer_keys)}")
    print(f"Answer key collision rate: {(len(answer_keys) - len(unique_answer_keys)) / len(answer_keys) * 100:.1f}%")
    print(f"Output file: {output_file}")
    print(f"Done!")


if __name__ == "__main__":
    main()