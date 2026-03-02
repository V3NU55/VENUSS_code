#!/usr/bin/env python3
"""
Smart HSD Interval Selection for Human Evaluation

Intelligently selects N intervals from HSD dataset to maximize coverage across
all annotation categories (place classes, weather, surface, road types, etc.).

This ensures diverse evaluation scenarios for generating ground truth data.

Usage:
    python scripts/generate_smart_hsd_intervals.py --output-size 100
    python scripts/generate_smart_hsd_intervals.py --output-size 100 --output-file custom_intervals.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Set
from collections import defaultdict, Counter

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config


# Annotation categories to track for diversity
ANNOTATION_CATEGORIES = {
    'place_classes': [
        'Intersection (3 way)', 'Intersection (4 way)', 'Intersection (5 way & more)',
        'Construction_zone', 'Overhead_bridge/under_overpass', 'Rail_crossing',
        'Tunnel', 'ZebraCrossing', 'NoSignalIntersection', 'StopIntersection',
        'Merge_GoreOnLeft', 'Merge_GoreOnRight', 'Branch_GoreOnLeft', 'Branch_GoreOnRight'
    ],
    'road_types': {1: 'Local', 2: 'Highway', 3: 'Ramp', 4: 'Urban', 5: 'Rural'},
    'weather': {1: 'Sunny', 2: 'Cloudy', 3: 'Rain', 4: 'Snow', 5: 'Fog', 6: 'Hail'},
    'surface': {1: 'Dry', 2: 'Wet', 3: 'Icy', 4: 'Snow'},
    'ambient': {1: 'Day', 2: 'Dawn/Dusk', 3: 'Night'}
}

# Temporal phase labels
PHASE_LABELS = {
    1: 'Approaching',
    2: 'Entering',
    3: 'Passing'
}


def parse_hsd_csv_for_interval(csv_file: Path, start_frame: int, end_frame: int) -> Dict[str, Any]:
    """
    Parse HSD CSV annotations for a specific frame range.
    Simplified version - just counts which categories are present.
    """
    if not csv_file.exists():
        return {}

    try:
        with open(csv_file, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames

            # Collect data for the frame range
            frame_data = []
            for row_idx, row in enumerate(reader):
                if start_frame <= row_idx <= end_frame:
                    frame_data.append(row)

            if not frame_data:
                return {}

            # Aggregate annotations
            annotations = {}

            # Environmental conditions - get most common value
            for field in ['Types', 'Weather', 'Surface', 'Ambient']:
                if field in columns:
                    values = [int(row.get(field, 0)) for row in frame_data if row.get(field)]
                    if values:
                        counter = Counter(values)
                        annotations[field] = counter.most_common(1)[0][0]

            # Place classes - check if present
            active_places = []
            for place in ANNOTATION_CATEGORIES['place_classes']:
                if place in columns:
                    values = [int(row.get(place, 0)) for row in frame_data if row.get(place)]
                    non_zero = [v for v in values if v > 0]
                    if non_zero:
                        phase = Counter(non_zero).most_common(1)[0][0]
                        annotations[place] = phase
                        active_places.append(place)

            annotations['active_place_classes'] = active_places
            annotations['complexity'] = len(active_places)

            return annotations

    except Exception as e:
        print(f"Warning: Error parsing CSV {csv_file}: {e}")
        return {}


def load_frame_metadata(config: Dict) -> List[Dict]:
    """Load frame extraction metadata."""
    metadata_file = config['frame_metadata_file']

    if not metadata_file.exists():
        print(f"Error: Frame metadata not found: {metadata_file}")
        print("Please run: python dataset_creation_scripts/generate_frame_metadata.py --dataset hsd")
        sys.exit(1)

    segments = []
    skipped_invalid_ranges = 0
    with open(metadata_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('valid') == 'True':
                # Additional validation: ensure end_frame > start_frame
                start_frame = int(row.get('validated_start_frame', 0))
                end_frame = int(row.get('validated_end_frame', 0))
                if end_frame > start_frame:
                    segments.append(row)
                else:
                    skipped_invalid_ranges += 1

    if skipped_invalid_ranges > 0:
        print(f"Warning: Skipped {skipped_invalid_ranges} segments with invalid frame ranges (end <= start)")
    print(f"Loaded {len(segments)} valid segments from frame metadata")
    return segments


def calculate_diversity_score(segment: Dict, annotations: Dict, coverage_tracker: Dict[str, Set]) -> float:
    """
    Calculate diversity score for a segment based on how much it adds to coverage.
    Higher score = more valuable for diversity.
    """
    score = 0.0

    # 1. Road type diversity (weight: 2.0)
    road_type = annotations.get('Types', 0)
    if road_type > 0:
        road_type_label = ANNOTATION_CATEGORIES['road_types'].get(road_type, '')
        if road_type_label and road_type_label not in coverage_tracker['road_types']:
            score += 2.0

    # 2. Weather diversity (weight: 2.0)
    weather = annotations.get('Weather', 0)
    if weather > 0:
        weather_label = ANNOTATION_CATEGORIES['weather'].get(weather, '')
        if weather_label and weather_label not in coverage_tracker['weather']:
            score += 2.0

    # 3. Surface diversity (weight: 1.5)
    surface = annotations.get('Surface', 0)
    if surface > 0:
        surface_label = ANNOTATION_CATEGORIES['surface'].get(surface, '')
        if surface_label and surface_label not in coverage_tracker['surface']:
            score += 1.5

    # 4. Ambient lighting diversity (weight: 1.0)
    ambient = annotations.get('Ambient', 0)
    if ambient > 0:
        ambient_label = ANNOTATION_CATEGORIES['ambient'].get(ambient, '')
        if ambient_label and ambient_label not in coverage_tracker['ambient']:
            score += 1.0

    # 5. Place class diversity (weight: 3.0 per unique place)
    active_places = annotations.get('active_place_classes', [])
    for place in active_places:
        phase = annotations.get(place, 0)
        place_phase_key = f"{place}_{PHASE_LABELS.get(phase, 'unknown')}"
        if place_phase_key not in coverage_tracker['place_classes']:
            score += 3.0

    # 6. Complexity bonus (weight: 0.5 per additional feature)
    complexity = annotations.get('complexity', 0)
    score += complexity * 0.5

    # 7. Video duration scoring (prefer moderate lengths, penalize extremes)
    duration = int(segment.get('validated_frame_count', 0))
    fps = float(segment.get('fps', 25.0))
    duration_seconds = duration / fps

    if duration_seconds < 5:
        # Too short - small penalty
        score -= 0.5
    elif 5 <= duration_seconds <= 30:
        # Ideal length - bonus
        score += 2.0
    elif 30 < duration_seconds <= 60:
        # Still good
        score += 1.0
    elif 60 < duration_seconds <= 300:
        # Getting long - small penalty
        score -= 1.0
    else:
        # Extremely long (>5 minutes) - huge penalty (slow to process)
        score -= 10.0

    return score


def update_coverage_tracker(annotations: Dict, coverage_tracker: Dict[str, Set]):
    """Update coverage tracker with newly selected segment."""

    # Road type
    road_type = annotations.get('Types', 0)
    if road_type > 0:
        road_type_label = ANNOTATION_CATEGORIES['road_types'].get(road_type, '')
        if road_type_label:
            coverage_tracker['road_types'].add(road_type_label)

    # Weather
    weather = annotations.get('Weather', 0)
    if weather > 0:
        weather_label = ANNOTATION_CATEGORIES['weather'].get(weather, '')
        if weather_label:
            coverage_tracker['weather'].add(weather_label)

    # Surface
    surface = annotations.get('Surface', 0)
    if surface > 0:
        surface_label = ANNOTATION_CATEGORIES['surface'].get(surface, '')
        if surface_label:
            coverage_tracker['surface'].add(surface_label)

    # Ambient
    ambient = annotations.get('Ambient', 0)
    if ambient > 0:
        ambient_label = ANNOTATION_CATEGORIES['ambient'].get(ambient, '')
        if ambient_label:
            coverage_tracker['ambient'].add(ambient_label)

    # Place classes with phases
    active_places = annotations.get('active_place_classes', [])
    for place in active_places:
        phase = annotations.get(place, 0)
        place_phase_key = f"{place}_{PHASE_LABELS.get(phase, 'unknown')}"
        coverage_tracker['place_classes'].add(place_phase_key)


def select_smart_intervals(segments: List[Dict], csv_dir: Path, target_count: int = 100) -> List[Dict]:
    """
    Intelligently select N intervals to maximize annotation coverage.

    Algorithm:
    1. Parse CSV annotations for all valid segments
    2. Score each segment based on diversity contribution
    3. Iteratively select highest-scoring segment
    4. Update coverage tracker and re-score remaining segments
    5. Repeat until target count reached
    """
    print(f"\nSelecting {target_count} diverse intervals from {len(segments)} available segments...")

    # Coverage tracker
    coverage_tracker = {
        'road_types': set(),
        'weather': set(),
        'surface': set(),
        'ambient': set(),
        'place_classes': set()
    }

    # Parse annotations for all segments
    print("\nParsing CSV annotations for all segments...")
    segment_annotations = []
    for i, segment in enumerate(segments):
        if i % 20 == 0:
            print(f"  Parsing {i+1}/{len(segments)}...")

        video_name = segment['video_name']
        csv_file = csv_dir / f"{video_name}.csv"
        start_frame = int(segment['validated_start_frame'])
        end_frame = int(segment['validated_end_frame'])

        annotations = parse_hsd_csv_for_interval(csv_file, start_frame, end_frame)
        segment_annotations.append({
            'segment': segment,
            'annotations': annotations
        })

    print(f"Parsed annotations for {len(segment_annotations)} segments")

    # Iteratively select diverse intervals
    selected = []
    available = list(range(len(segment_annotations)))

    print(f"\nSelecting intervals (target: {target_count})...")
    iteration = 0
    while len(selected) < target_count and available:
        iteration += 1

        # Score all available segments
        scores = []
        for idx in available:
            item = segment_annotations[idx]
            score = calculate_diversity_score(item['segment'], item['annotations'], coverage_tracker)
            scores.append((score, idx))

        # Sort by score (descending)
        scores.sort(reverse=True, key=lambda x: x[0])

        # Select highest scoring
        best_score, best_idx = scores[0]
        selected.append(best_idx)
        available.remove(best_idx)

        # Update coverage tracker
        best_item = segment_annotations[best_idx]
        update_coverage_tracker(best_item['annotations'], coverage_tracker)

        # Progress report every 10 selections
        if iteration % 10 == 0:
            print(f"  Selected {len(selected)}/{target_count} intervals")
            print(f"    Coverage: {len(coverage_tracker['place_classes'])} place+phase combos, "
                  f"{len(coverage_tracker['road_types'])} road types, "
                  f"{len(coverage_tracker['weather'])} weather types")

    print(f"\nSelection complete: {len(selected)} intervals selected")

    # Print final coverage summary
    print("\n=== Coverage Summary ===")
    print(f"Road types: {sorted(coverage_tracker['road_types'])}")
    print(f"Weather: {sorted(coverage_tracker['weather'])}")
    print(f"Surface: {sorted(coverage_tracker['surface'])}")
    print(f"Ambient: {sorted(coverage_tracker['ambient'])}")
    print(f"Place classes (with phases): {len(coverage_tracker['place_classes'])} unique combinations")

    # Return selected segments
    return [segment_annotations[idx]['segment'] for idx in selected]


def save_intervals(intervals: List[Dict], output_file: Path, config: Dict):
    """Save selected intervals to JSON file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Convert to simplified format for evaluation
    evaluation_intervals = []
    for segment in intervals:
        evaluation_intervals.append({
            'video_name': segment['video_name'],
            'scenario': segment['scenario'],
            'start_frame': int(segment['validated_start_frame']),
            'end_frame': int(segment['validated_end_frame']),
            'fps': float(segment['fps']),
            'scenario_id': int(segment['scenario_id'])
        })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_intervals, f, indent=2)

    print(f"\n✓ Saved {len(evaluation_intervals)} intervals to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate smart HSD interval selection for human evaluation')
    parser.add_argument('--output-size', type=int, default=100,
                       help='Number of intervals to select (default: 100)')
    parser.add_argument('--output-file', type=str, default=None,
                       help='Output JSON file path (default: datasets/hsd/evaluation_intervals_N.json)')

    args = parser.parse_args()

    print(f"=== Smart HSD Interval Selection ===")
    print(f"Target: {args.output_size} diverse intervals\n")

    # Get HSD configuration
    try:
        config = get_dataset_config('hsd')
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Load frame metadata
    segments = load_frame_metadata(config)

    if len(segments) < args.output_size:
        print(f"Warning: Only {len(segments)} valid segments available, less than target {args.output_size}")
        print(f"Selecting all {len(segments)} segments...")
        selected_intervals = segments
    else:
        # Select smart intervals
        csv_dir = config['input_annotations_csv']
        selected_intervals = select_smart_intervals(segments, csv_dir, args.output_size)

    # Determine output file
    if args.output_file:
        output_file = Path(args.output_file)
    else:
        output_file = config['output_base'] / f'evaluation_intervals_{args.output_size}.json'

    # Save results
    save_intervals(selected_intervals, output_file, config)

    print("\n=== Next Steps ===")
    print("The human evaluation app will automatically use this curated interval list.")
    print(f"File location: {output_file}")
    print("\nReady for human evaluation!")


if __name__ == "__main__":
    main()
