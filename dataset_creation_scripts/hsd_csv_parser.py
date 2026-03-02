#!/usr/bin/env python3
"""
Honda Scenes Dataset CSV Annotation Parser

Parses frame-level CSV annotations and aggregates them into interval-level structured data.
This provides ground truth for the 20-question comprehensive evaluation.
"""

import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import Counter


# HSD label mappings (from dataset README)
LABEL_INDICES = {
    'Ambient': {'Day': 1, 'Dawn/Dusk': 2, 'Night': 3},
    'Attributes': {'Straight_road': 1, 'Round_about': 2, 'Hilly_road': 3},
    'Construction_zone': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Cross_walk': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Driveway': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Intersection (3 way)': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Intersection (4 way)': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Intersection (5 way & more)': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Overhead_bridge/under_overpass': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Tunnel': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Rail_crossing': {'Approaching': 1, 'Entering': 2, 'Passing': 3},
    'Surface': {'Dry': 1, 'Wet': 2, 'Icy': 3, 'Snow': 4},
    'Types': {'Local': 1, 'Highway': 2, 'Ramp': 3, 'Urban': 4, 'Rural': 5},
    'Weather': {'Sunny': 1, 'Cloudy': 2, 'Rain': 3, 'Snow': 4, 'Fog': 5, 'Hail': 6},
    'NoSignalIntersection': {'Approaching': 1, 'Passing': 2},
    'StopIntersection': {'Approaching': 1, 'Passing': 2},
    'Merge_GoreOnLeft': {'Approaching': 1, 'Passing': 2},
    'Merge_GoreOnRight': {'Approaching': 1, 'Passing': 2},
    'Branch_GoreOnLeft': {'Approaching': 1, 'Passing': 2},
    'Branch_GoreOnRight': {'Approaching': 1, 'Passing': 2},
    'ZebraCrossing': {'Approaching': 1, 'Passing': 2}
}

# Reverse mappings: value -> label
REVERSE_LABELS = {}
for category, labels in LABEL_INDICES.items():
    REVERSE_LABELS[category] = {v: k for k, v in labels.items()}


def parse_csv_annotations(csv_file: Path, start_frame: int, end_frame: int) -> Optional[Dict[str, Any]]:
    """
    Parse CSV annotations for a specific frame range and aggregate to interval-level data.

    Args:
        csv_file: Path to HSD CSV annotation file
        start_frame: Start frame of the interval
        end_frame: End frame of the interval

    Returns:
        Dictionary with aggregated annotations, or None if CSV not found
    """
    if not csv_file.exists():
        return None

    # Read CSV and extract relevant frame range
    frame_data = []

    # Debug: Print CSV processing info
    import os
    csv_size_mb = os.path.getsize(csv_file) / (1024 * 1024)
    print(f"    [CSV] Processing {os.path.basename(csv_file)} ({csv_size_mb:.1f} MB) - frames {start_frame} to {end_frame}")

    try:
        with open(csv_file, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames

            rows_processed = 0
            progress_interval = 50000  # Show progress every 50k rows

            # Optimize: skip rows before start_frame and stop after end_frame
            for row_idx, row in enumerate(reader):
                # Show progress for large files
                if rows_processed > 0 and rows_processed % progress_interval == 0:
                    print(f"      [CSV] Processed {rows_processed:,} rows, current row: {row_idx:,}")

                rows_processed += 1

                # Skip rows before our range
                if row_idx < start_frame:
                    continue

                # Stop after our range (optimization)
                if row_idx > end_frame:
                    print(f"      [CSV] Reached target frame {end_frame}, stopping at row {rows_processed:,}")
                    break

                # CSV rows are indexed by frame number (starting from 0)
                frame_data.append(row)

            print(f"      [CSV] Done. Collected {len(frame_data)} frames from {rows_processed:,} total rows")

        if not frame_data:
            return None

        # Aggregate annotations across the frame range
        aggregated = aggregate_frame_annotations(frame_data, columns)
        return aggregated

    except Exception as e:
        print(f"Warning: Error parsing CSV {csv_file}: {e}")
        return None


def aggregate_frame_annotations(frame_data: List[Dict], columns: List[str]) -> Dict[str, Any]:
    """
    Aggregate frame-level annotations to interval-level.

    Strategy:
    - Environmental conditions (Weather, Surface, Types, Ambient): Use majority vote
    - Place classes: Check if present (non-zero), and get most common phase
    - Complexity: Count number of active place classes
    """
    aggregated = {}

    # Environmental conditions - use majority vote
    for env_field in ['Weather', 'Surface', 'Types', 'Ambient']:
        if env_field in columns:
            values = [int(row.get(env_field, 0)) for row in frame_data if row.get(env_field)]
            if values:
                # Get most common value
                counter = Counter(values)
                most_common_value = counter.most_common(1)[0][0]
                aggregated[env_field] = most_common_value
                aggregated[f'{env_field}_label'] = REVERSE_LABELS.get(env_field, {}).get(most_common_value, 'Unknown')
            else:
                aggregated[env_field] = 0
                aggregated[f'{env_field}_label'] = None

    # Place classes - check presence and get phase
    place_classes = [
        'Intersection (3 way)', 'Intersection (4 way)', 'Intersection (5 way & more)',
        'Construction_zone', 'Overhead_bridge/under_overpass', 'Rail_crossing',
        'Tunnel', 'ZebraCrossing', 'NoSignalIntersection', 'StopIntersection',
        'Merge_GoreOnLeft', 'Merge_GoreOnRight', 'Branch_GoreOnLeft', 'Branch_GoreOnRight',
        'Cross_walk', 'Driveway'
    ]

    active_place_classes = []

    for place_class in place_classes:
        if place_class in columns:
            values = [int(row.get(place_class, 0)) for row in frame_data if row.get(place_class)]
            non_zero_values = [v for v in values if v > 0]

            if non_zero_values:
                # This place class is present
                active_place_classes.append(place_class)
                # Get most common phase
                counter = Counter(non_zero_values)
                most_common_phase = counter.most_common(1)[0][0]
                aggregated[place_class] = most_common_phase
                aggregated[f'{place_class}_label'] = REVERSE_LABELS.get(place_class, {}).get(most_common_phase, 'Unknown')
            else:
                aggregated[place_class] = 0
                aggregated[f'{place_class}_label'] = None

    # Scene complexity: count active place classes
    aggregated['scene_complexity'] = len(active_place_classes)

    # Determine primary scenario
    aggregated['primary_scenario'] = determine_primary_scenario(active_place_classes, aggregated)

    return aggregated


def determine_primary_scenario(active_classes: List[str], aggregated: Dict[str, Any]) -> Optional[str]:
    """
    Determine the primary road scenario from active place classes.

    Priority order (based on typical importance):
    1. Intersections
    2. Railway crossing
    3. Construction zone
    4. Tunnel
    5. Overhead bridge
    6. Zebra crossing
    7. Merge/Branch
    8. Regular road
    """
    # Check for intersections
    intersection_types = [
        'Intersection (3 way)', 'Intersection (4 way)', 'Intersection (5 way & more)'
    ]
    for int_type in intersection_types:
        if int_type in active_classes:
            return int_type

    # Railway crossing
    if 'Rail_crossing' in active_classes:
        return 'Rail_crossing'

    # Construction zone
    if 'Construction_zone' in active_classes:
        return 'Construction_zone'

    # Tunnel
    if 'Tunnel' in active_classes:
        return 'Tunnel'

    # Overhead bridge
    if 'Overhead_bridge/under_overpass' in active_classes:
        return 'Overhead_bridge/under_overpass'

    # Zebra crossing
    if 'ZebraCrossing' in active_classes:
        return 'ZebraCrossing'

    # Merge or branch
    merge_branch = ['Merge_GoreOnLeft', 'Merge_GoreOnRight', 'Branch_GoreOnLeft', 'Branch_GoreOnRight']
    for mb in merge_branch:
        if mb in active_classes:
            return mb

    # Regular road
    return 'Regular_road'


def format_structured_scenario_text(aggregated: Dict[str, Any]) -> str:
    """
    Generate human-readable scenario text from aggregated annotations.

    This maintains backward compatibility with the old text-based scenario descriptions.
    """
    parts = []

    # Environmental conditions
    if aggregated.get('Types_label'):
        parts.append(aggregated['Types_label'])

    if aggregated.get('Weather_label'):
        parts.append(aggregated['Weather_label'])

    if aggregated.get('Surface_label') and aggregated['Surface_label'] != 'Dry':
        parts.append(f"{aggregated['Surface_label']} surface")

    # Primary scenario with phase
    primary = aggregated.get('primary_scenario')
    if primary and primary != 'Regular_road':
        scenario_name = primary.replace('_', ' ')
        phase_label = aggregated.get(f'{primary}_label', '')
        if phase_label:
            parts.append(f"{phase_label} {scenario_name}")
        else:
            parts.append(scenario_name)

    if not parts:
        return "Regular road"

    return " - ".join(parts)
