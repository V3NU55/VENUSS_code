# VENUSS Configuration

## Quick Setup

Before running VENUSS, update the dataset paths in `datasets.py`:

### 1. Edit Dataset Paths

Open `config/datasets.py` and update these variables at the top:

```python
# Base directory for VENUSS project
VENUSS_BASE = Path("/path/to/your/VENUSS")

# Original dataset locations - UPDATE THESE PATHS FOR YOUR SETUP
COVLA_DATASET_PATH = Path("/path/to/your/CoVLA-Dataset")
HSD_DATASET_PATH = Path("/path/to/your/HSD/FINALDATA")
WAYMO_DATASET_PATH = Path("/path/to/your/Waymo-Open-Dataset")
NUSCENES_DATASET_PATH = Path("/path/to/your/NuScenes")
```

### 2. Verify Configuration

Test your configuration:

```bash
cd /path/to/your/VENUSS
python config/datasets.py
```

You should see:
```
=== COVLA Configuration ===
Name: CoVLA
Input base: /path/to/your/CoVLA-Dataset
Output base: /path/to/your/VENUSS/datasets/covla
Valid input paths: True

=== HSD Configuration ===
Name: Honda Scenes Dataset
Input base: /path/to/your/HSD/FINALDATA
Output base: /path/to/your/VENUSS/datasets/hsd
Valid input paths: True

=== WAYMO Configuration ===
Name: Waymo Open Dataset
Input base: /path/to/your/Waymo-Open-Dataset
Output base: /path/to/your/VENUSS/datasets/waymo
Valid input paths: True

=== NUSCENES Configuration ===
Name: NuScenes
Input base: /path/to/your/NuScenes
Output base: /path/to/your/VENUSS/datasets/nuscenes
Valid input paths: True
```

### 3. Dataset Requirements

#### CoVLA Dataset Structure:
```
CoVLA-Dataset/
├── captions/     # JSONL files with driving descriptions
├── states/       # JSONL files with vehicle state data
└── videos/       # MP4 video files
```

#### Honda Scenes Dataset Structure:
```
HSD/FINALDATA/
├── [video_name].json    # JSON temporal annotations
├── [video_name].csv     # CSV frame-by-frame annotations
└── [video_name].mp4     # Video files (if available)
```

#### Waymo Open Dataset Structure:
```
Waymo-Open-Dataset/
├── images/              # Camera image files
├── labels/              # 2D/3D label files
└── segments/            # Driving segment data
```

#### NuScenes Dataset Structure:
```
NuScenes/
├── samples/             # Keyframe sensor data
├── sweeps/              # Non-keyframe sensor data
└── v1.0-trainval/       # Annotation JSON files
```

## Usage

All VENUSS scripts support the `--dataset` parameter:

```bash
# Process CoVLA dataset
python scripts/extract_phrases.py --dataset covla

# Process Honda Scenes dataset
python scripts/extract_scenarios.py --dataset hsd

# Process Waymo Open Dataset
python scripts/extract_scenarios.py --dataset waymo

# Process NuScenes dataset
python scripts/extract_scenarios.py --dataset nuscenes
```

Outputs will be automatically organized in:
- `datasets/covla/` for CoVLA
- `datasets/hsd/` for Honda Scenes
- `datasets/waymo/` for Waymo Open Dataset
- `datasets/nuscenes/` for NuScenes

## Configuration Examples

### Basic Usage
```python
from config.datasets import get_dataset_config

# Get CoVLA configuration
covla_config = get_dataset_config('covla')
print(f"Videos directory: {covla_config['videos_dir']}")
print(f"Annotations file: {covla_config['annotations_file']}")

# Get Honda Scenes configuration
hsd_config = get_dataset_config('hsd')
print(f"Videos directory: {hsd_config['videos_dir']}")
print(f"Annotations file: {hsd_config['annotations_file']}")
```

### Pipeline Integration
The configuration system is used throughout the VENUSS pipeline:

```python
# Phase 1-4: Data preparation scripts
python dataset_creation_scripts/scenario_analysis.py --dataset covla
python dataset_creation_scripts/generate_frame_metadata.py --dataset hsd

# Phase 6: VLM evaluation
python evaluation/main.py --dataset covla --model gpt-4o --phase baseline-cross-dataset
```
