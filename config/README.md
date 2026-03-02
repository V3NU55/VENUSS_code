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

## Usage

All VENUSS scripts support the `--dataset` parameter:

```bash
# Process CoVLA dataset
python scripts/extract_phrases.py --dataset covla

# Process Honda Scenes dataset
python scripts/extract_scenarios.py --dataset hsd
```

Outputs will be automatically organized in:
- `datasets/covla/` for CoVLA
- `datasets/hsd/` for Honda Scenes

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
