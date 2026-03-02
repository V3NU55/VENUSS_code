#!/usr/bin/env python3
"""
VENUSS Collage Creation Script
Uses the improved CollageManager that follows original CoVLA approach

Creates visual collages from video frames based on frame metadata.
Follows original CoVLA approach:
- No ground truth descriptions
- Multiple grid configurations (2x2 through 5x2)
- Time intervals with frame skipping (100ms-1000ms)
- Clean OpenCV-based concatenation

Usage:
    # Memory-only (no disk storage)
    python scripts/create_collages.py --dataset covla --storage-mode memory --max-scenarios 1

    # Temporary storage with auto-cleanup (default)
    python scripts/create_collages.py --dataset covla --storage-mode temp --max-scenarios 5

    # Persistent storage for long-term use
    python scripts/create_collages.py --dataset hsd --storage-mode persistent

    # Create collages for specific scenarios
    python scripts/create_collages.py --dataset covla --scenarios 0,1,2

    # Test with specific configurations
    python scripts/create_collages.py --dataset covla --grids 3x3,2x2 --intervals 300ms,500ms
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict

# Add the project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.datasets import get_dataset_config, DATASETS
from utils.collage_manager import CollageManager, create_scenario_collages
from utils.frame_extractor import load_frame_metadata, get_valid_metadata_only


def create_collages_for_dataset_v2(dataset_name: str,
                                  storage_mode: str = "temp",
                                  scenario_ids: Optional[List[str]] = None,
                                  max_scenarios: Optional[int] = None,
                                  temp_lifetime_hours: int = 2,
                                  max_cache_size_gb: float = 5.0,
                                  grid_configs: Optional[List[Tuple[int, int]]] = None,
                                  time_intervals: Optional[Dict[str, int]] = None) -> None:
    """
    Create collages for a dataset using CollageManager.
    """
    print(f"=== VENUSS Collage Creation V2 for {dataset_name.upper()} ===")
    print(f"Storage mode: {storage_mode}")
    print(f"Following original CoVLA approach: No descriptions, multiple grids/intervals")

    try:
        config = get_dataset_config(dataset_name)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Check prerequisites
    metadata_file = config['frame_metadata_file']
    if not metadata_file.exists():
        print(f"Error: Frame metadata file not found: {metadata_file}")
        print(f"Please run: python dataset_creation_scripts/generate_frame_metadata.py --dataset {dataset_name}")
        sys.exit(1)

    # Load and validate metadata
    print(f"Loading frame metadata from {metadata_file}...")
    try:
        metadata = load_frame_metadata(metadata_file)
        valid_metadata = get_valid_metadata_only(metadata)

        print(f"Loaded {len(metadata)} total metadata entries")
        print(f"Found {len(valid_metadata)} valid entries")

        if not valid_metadata:
            print("Error: No valid metadata entries found")
            sys.exit(1)

    except Exception as e:
        print(f"Error loading metadata: {e}")
        sys.exit(1)

    # Get available scenarios
    available_scenarios = sorted(list(set(row['scenario_id'] for row in valid_metadata)))
    print(f"Available scenarios: {len(available_scenarios)}")

    # Filter scenarios if specified
    if scenario_ids:
        requested_scenarios = [sid.strip() for sid in scenario_ids]
        scenarios_to_process = [sid for sid in requested_scenarios if sid in available_scenarios]
        missing_scenarios = [sid for sid in requested_scenarios if sid not in available_scenarios]

        if missing_scenarios:
            print(f"Warning: Scenarios not found: {missing_scenarios}")

        if not scenarios_to_process:
            print("Error: No valid scenarios specified")
            sys.exit(1)
    else:
        scenarios_to_process = available_scenarios

    # Apply max scenarios limit
    if max_scenarios and max_scenarios < len(scenarios_to_process):
        scenarios_to_process = scenarios_to_process[:max_scenarios]
        print(f"Limited to first {max_scenarios} scenarios")

    print(f"Processing {len(scenarios_to_process)} scenarios...")

    # Show configuration details
    manager = CollageManager(storage_mode=storage_mode)

    active_grids = grid_configs if grid_configs else manager.GRID_CONFIGS
    active_intervals = time_intervals if time_intervals else manager.TIME_INTERVALS

    print(f"Grid configurations: {len(active_grids)} variants")
    print(f"Time intervals: {len(active_intervals)} variants")
    print(f"Total collages per scenario: {len(active_grids) * len(active_intervals)}")

    # Create collages using the convenience function
    try:
        results = create_scenario_collages(
            dataset_name=dataset_name,
            scenario_ids=scenarios_to_process,
            storage_mode=storage_mode,
            max_scenarios=max_scenarios,
            grid_configs=grid_configs,
            time_intervals=time_intervals
        )

        # Final summary
        print(f"\n=== Collage Creation Summary ===")
        print(f"Dataset: {config['name']}")
        print(f"Storage mode: {storage_mode}")
        print(f"Scenarios processed: {len(results)}")

        total_collages = sum(len(collages) for collages in results.values())
        print(f"Total collages created: {total_collages}")

        if results:
            success_rate = len(results) / len(scenarios_to_process) * 100
            print(f"Success rate: {success_rate:.1f}%")

            # Show sample results
            sample_scenario = list(results.keys())[0]
            sample_collages = results[sample_scenario]
            print(f"\nSample scenario {sample_scenario}: {len(sample_collages)} collages")

            for config_key in list(sample_collages.keys())[:5]:  # Show first 5
                collage_path = sample_collages[config_key]
                if storage_mode == "memory":
                    print(f"  {config_key}: In-memory array {collage_path.shape}")
                else:
                    print(f"  {config_key}: {collage_path}")

        print("\nDone!")

    except Exception as e:
        print(f"Error during collage creation: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Create visual collages using CollageManager (original CoVLA approach)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Storage Modes:
  memory      Generate collages in memory only (no disk storage)
  temp        Save temporarily with automatic cleanup (default)
  persistent  Save permanently for long-term storage

Grid Configurations (following original):
  2x2, 2x3, 2x4, 2x5, 3x1, 3x2, 3x3, 3x4, 4x1, 4x2, 4x3, 5x1, 5x2

Time Intervals (following original):
  100ms, 200ms, 300ms, 400ms, 500ms, 600ms, 700ms, 800ms, 900ms, 1000ms

Examples:
  # Test with memory mode and limited scenarios
  python scripts/create_collages.py --dataset covla --storage-mode memory --max-scenarios 1

  # Create specific scenarios with temp storage
  python scripts/create_collages.py --dataset covla --scenarios 0,1,2 --storage-mode temp

  # Test specific configurations
  python scripts/create_collages.py --dataset hsd --grids 3x3,2x2 --intervals 300ms,500ms --max-scenarios 2
        """
    )

    parser.add_argument('--dataset', required=True, choices=list(DATASETS.keys()),
                       help='Dataset to process (covla or hsd)')

    parser.add_argument('--storage-mode', choices=['memory', 'temp', 'persistent'],
                       default='temp', help='Storage strategy for collages (default: temp)')

    parser.add_argument('--scenarios', type=str,
                       help='Comma-separated list of scenario IDs to process (e.g., "0,1,2")')

    parser.add_argument('--max-scenarios', type=int,
                       help='Maximum number of scenarios to process (for testing)')

    parser.add_argument('--temp-lifetime-hours', type=int, default=2,
                       help='Hours before temp files are cleaned up (default: 2)')

    parser.add_argument('--max-cache-size-gb', type=float, default=5.0,
                       help='Maximum cache size in GB (default: 5.0)')

    parser.add_argument('--grids', type=str,
                       help='Comma-separated list of grid configs (e.g., "3x3,2x2"). Default: all grids')

    parser.add_argument('--intervals', type=str,
                       help='Comma-separated list of time intervals (e.g., "300ms,500ms"). Default: all intervals')

    args = parser.parse_args()

    # Parse scenario IDs
    scenario_ids = None
    if args.scenarios:
        scenario_ids = [s.strip() for s in args.scenarios.split(',')]

    # Parse grid configurations
    grid_configs = None
    if args.grids:
        grid_configs = []
        for grid_str in args.grids.split(','):
            try:
                grid_str = grid_str.strip()
                parts = grid_str.split('x')
                if len(parts) != 2:
                    raise ValueError(f"Invalid grid format: {grid_str}")
                rows, cols = int(parts[0]), int(parts[1])
                grid_configs.append((rows, cols))
            except Exception as e:
                print(f"Error parsing grid configuration '{grid_str}': {e}")
                sys.exit(1)

        print(f"Using custom grid configs: {grid_configs}")

    # Parse time intervals
    time_intervals = None
    if args.intervals:
        time_intervals = {}
        for interval_str in args.intervals.split(','):
            interval_str = interval_str.strip()
            if interval_str in CollageManager.TIME_INTERVALS:
                time_intervals[interval_str] = CollageManager.TIME_INTERVALS[interval_str]
            else:
                print(f"Error: Invalid time interval '{interval_str}'")
                print(f"Available intervals: {list(CollageManager.TIME_INTERVALS.keys())}")
                sys.exit(1)

        print(f"Using custom time intervals: {list(time_intervals.keys())}")

    # Create collages
    create_collages_for_dataset_v2(
        dataset_name=args.dataset,
        storage_mode=args.storage_mode,
        scenario_ids=scenario_ids,
        max_scenarios=args.max_scenarios,
        temp_lifetime_hours=args.temp_lifetime_hours,
        max_cache_size_gb=args.max_cache_size_gb,
        grid_configs=grid_configs,
        time_intervals=time_intervals
    )


if __name__ == "__main__":
    main()