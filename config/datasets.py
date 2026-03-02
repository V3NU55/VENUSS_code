"""
Dataset configuration for VENUSS pipeline.
Defines paths and settings for different datasets (CoVLA, Honda Scenes, etc.)
"""

import os
from pathlib import Path

# ============================================================================
# CONFIGURATION - Update these paths for your local setup
# ============================================================================

# Base directory for VENUSS project
VENUSS_BASE = Path("/path/to/VENUSS")

# Original dataset locations - UPDATE THESE PATHS FOR YOUR SETUP
COVLA_DATASET_PATH = Path("/path/to/CoVLA-Dataset")
HSD_DATASET_PATH = Path("/path/to/HSD/FINALDATA")

# ============================================================================

# Dataset configurations
DATASETS = {
    'covla': {
        'name': 'CoVLA',
        'description': 'CoVLA driving dataset with natural language captions',

        # Input paths (original dataset)
        'input_base': COVLA_DATASET_PATH,
        'input_captions': COVLA_DATASET_PATH / 'captions',
        'input_states': COVLA_DATASET_PATH / 'states',
        'input_videos': COVLA_DATASET_PATH / 'videos',

        # Output paths (VENUSS processed data)
        'output_base': VENUSS_BASE / 'datasets' / 'covla',
        'datasets_dir': VENUSS_BASE / 'datasets' / 'covla',
        'collages_dir': VENUSS_BASE / 'datasets' / 'covla' / 'collages',

        # Key files
        'unique_scenarios_file': VENUSS_BASE / 'datasets' / 'covla' / 'unique_scenarios.json',
        'scenario_annotations_file': VENUSS_BASE / 'datasets' / 'covla' / 'scenario_annotations.json',
        'phrase_analysis_file': VENUSS_BASE / 'datasets' / 'covla' / 'phrase_analysis.csv',
        'top_intervals_file': VENUSS_BASE / 'datasets' / 'covla' / 'top_longest_intervals.csv',
        'frame_metadata_file': VENUSS_BASE / 'datasets' / 'covla' / 'frame_extraction_metadata.csv',

        # Dataset-specific settings
        'file_format': 'jsonl',
        'video_format': 'mp4',
        'caption_field': 'plain_caption',
        'processing_type': 'caption_based'
    },

    'hsd': {
        'name': 'Honda Scenes Dataset',
        'description': 'Honda Scenes dataset with categorical scene annotations',

        # Input paths (original dataset)
        'input_base': HSD_DATASET_PATH,
        'input_annotations_json': HSD_DATASET_PATH / 'JSON',  # JSON files location
        'input_annotations_csv': HSD_DATASET_PATH / 'CSV',    # CSV files location
        'input_videos': HSD_DATASET_PATH / 'VIDS',            # Videos location

        # Output paths (VENUSS processed data)
        'output_base': VENUSS_BASE / 'datasets' / 'hsd',
        'datasets_dir': VENUSS_BASE / 'datasets' / 'hsd',
        'collages_dir': VENUSS_BASE / 'datasets' / 'hsd' / 'collages',

        # Key files
        'unique_scenarios_file': VENUSS_BASE / 'datasets' / 'hsd' / 'unique_scenarios.json',
        'scenario_annotations_file': VENUSS_BASE / 'datasets' / 'hsd' / 'scenario_annotations.json',
        'scenario_analysis_file': VENUSS_BASE / 'datasets' / 'hsd' / 'scenario_analysis.csv',
        'top_intervals_file': VENUSS_BASE / 'datasets' / 'hsd' / 'top_longest_intervals.csv',
        'frame_metadata_file': VENUSS_BASE / 'datasets' / 'hsd' / 'frame_extraction_metadata.csv',

        # Dataset-specific settings
        'file_format': 'json_csv',
        'video_format': 'mp4',
        'processing_type': 'categorical_based',

        # Honda Scenes specific categories
        'categories': {
            'road_places': [
                'Intersection (3 way)', 'Intersection (4 way)', 'Intersection (5 way & more)',
                'Overhead_bridge/under_overpass', 'Rail_crossing', 'Construction_zone',
                'Merge_GoreOnLeft', 'Merge_GoreOnRight', 'Branch_GoreOnLeft', 'Branch_GoreOnRight',
                'ZebraCrossing'
            ],
            'temporal_states': ['Approaching', 'Entering', 'Passing'],
            'road_types': ['Local', 'Highway', 'Ramp', 'Urban', 'Rural'],
            'weather': ['Sunny', 'Cloudy', 'Rain', 'Snow', 'Fog', 'Hail'],
            'surface': ['Dry', 'Wet', 'Icy', 'Snow'],
            'ambient': ['Day', 'Dawn/Dusk', 'Night']
        }
    }
}

def get_dataset_config(dataset_name):
    """Get configuration for a specific dataset."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASETS.keys())}")
    return DATASETS[dataset_name]

def create_output_directories(dataset_name):
    """Create all necessary output directories for a dataset."""
    config = get_dataset_config(dataset_name)

    directories = [
        config['output_base'],
        config['collages_dir']
    ]

    for directory in directories:
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {directory}")

def validate_input_paths(dataset_name):
    """Validate that input paths exist for a dataset."""
    config = get_dataset_config(dataset_name)

    if dataset_name == 'covla':
        paths_to_check = [
            config['input_captions'],
            config['input_states'],
            config['input_videos']
        ]
    elif dataset_name == 'hsd':
        paths_to_check = [
            config['input_base']
        ]

    missing_paths = []
    for path in paths_to_check:
        if not path.exists():
            missing_paths.append(path)

    if missing_paths:
        print(f"Warning: Missing input paths for {dataset_name}:")
        for path in missing_paths:
            print(f"  - {path}")
        return False
    return True

if __name__ == "__main__":
    # Test the configuration
    for dataset in DATASETS.keys():
        print(f"\n=== {dataset.upper()} Configuration ===")
        config = get_dataset_config(dataset)
        print(f"Name: {config['name']}")
        print(f"Input base: {config['input_base']}")
        print(f"Output base: {config['output_base']}")
        print(f"Valid input paths: {validate_input_paths(dataset)}")