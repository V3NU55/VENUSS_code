# VENUSS Multi-Dataset Evaluation System

**Vision-Language Model Evaluation across CoVLA, Honda Scenes, Waymo, and NuScenes Datasets**

This evaluation system provides comprehensive VLM testing capabilities across multiple datasets, demonstrating the generalizability of the VENUSS framework.

## Purpose

- **Generalizability Demonstration**: VENUSS works across different driving datasets
- **Cross-Dataset Evaluation**: Compare VLM performance on behavioral (CoVLA) vs environmental (HSD) tasks
- **Systematic Testing**: Run controlled experiments across multiple configurations

## Architecture

```
evaluation/
├── config/                   # Configuration system
│   ├── config.py            # Multi-dataset configs & model definitions
│   └── experimental_phases.py # Systematic test phases
├── llm_interfaces/           # VLM API interfaces
│   ├── openai_interface.py   # GPT models
│   ├── anthropic_interface.py # Claude models
│   ├── google_interface.py   # Gemini models
│   ├── qwen_interface.py     # Qwen models
│   └── huggingface_interface.py # Open source models
├── evaluator.py             # Core evaluation engine
├── main.py                  # Command-line interface
├── analysis.py              # Results analysis tools
└── results/                 # Generated evaluation data
    ├── covla/               # CoVLA results
    ├── hsd/                 # Honda Scenes results
    ├── waymo/               # Waymo Open Dataset results
    └── nuscenes/            # NuScenes results
```

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Set up API keys (create .env file in config/)
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
GOOGLE_API_KEY=your_google_key
DASHSCOPE_API_KEY=your_qwen_key
```

### 2. Check System Status

```bash
# Show available models
python main.py --available-models

# Show available phases
python main.py --phases

# Show dataset info
python main.py --dataset covla --info
python main.py --dataset hsd --info
python main.py --dataset waymo --info
python main.py --dataset nuscenes --info
```

### 3. Run Evaluations

```bash
# Run baseline cross-dataset validation
python main.py --model gpt-4o --dataset covla --phase baseline-cross-dataset
python main.py --model gpt-4o --dataset hsd --phase baseline-cross-dataset
python main.py --model gpt-4o --dataset waymo --phase baseline-cross-dataset
python main.py --model gpt-4o --dataset nuscenes --phase baseline-cross-dataset

# Run systematic phases
python main.py --model claude-3-opus --dataset covla --phase resolution-optimization
python main.py --model claude-3-opus --dataset hsd --phase grid-configurations

# Run custom evaluation
python main.py --model gpt-4o --dataset covla --config 03x03_500ms --resolution 4 --sample-size 10
```

### 4. Analyze Results

```bash
# Generate analysis report
python analysis.py --results-dir results --output-dir analysis_output

# Check model status
python main.py --model gpt-4o --dataset covla --status
```

## Evaluation Phases

### Phase 1: Baseline Cross-Dataset Validation
- **Purpose**: Establish baseline performance across both datasets
- **Configuration**: 03x03_500ms at high resolution
- **Sample Size**: 20 evaluations per dataset

### Phase 2: Resolution Optimization
- **Purpose**: Find optimal resolution for each dataset type
- **Configurations**: All 6 resolution levels (160x90 to 1920x1080)

### Phase 3: Grid Configuration Evaluation
- **Purpose**: Assess grid layout impact on performance
- **Configurations**: 8 representative grid layouts

### Phase 4: Temporal Interval Analysis
- **Purpose**: Optimize frame spacing for different evaluation types
- **Configurations**: 5 temporal intervals (200ms to 1000ms)

### Phase 5: Dataset-Specific Optimization
- **Purpose**: Fine-tune parameters for each dataset's focus
- **Configurations**: Optimized configs per dataset

### Phase 6: Comprehensive Evaluation
- **Purpose**: Full evaluation using optimal parameters
- **Configurations**: Best performing configs from previous phases

## Key Features

### Multi-Dataset Support
- **Unified Interface**: Single system handles CoVLA, Honda Scenes, Waymo, and NuScenes
- **Dataset-Specific Questions**: Behavioral vs environmental evaluation sets
- **Portable Configuration**: Works across different machines/users

### On-Demand Collage Generation
- **Space Efficient**: No pre-generated image storage
- **Dynamic Resolution**: Adjustable image quality per evaluation
- **Memory Management**: Automatic cleanup of temporary images

### Comprehensive Model Support
- **Commercial APIs**: OpenAI, Anthropic, Google, Qwen
- **Open Source**: HuggingFace transformers integration
- **Rate Limiting**: Built-in request throttling

### Advanced Analytics
- **Cross-Dataset Comparison**: Performance analysis across datasets
- **Configuration Impact**: Grid layout and resolution optimization
- **Temporal Analysis**: Frame spacing effectiveness
- **Statistical Reports**: Comprehensive evaluation summaries

## Usage Examples

### Full Evaluation Workflow

```bash
# 1. Baseline validation across datasets
python main.py --model gpt-4o --dataset covla --phase baseline-cross-dataset --auto-confirm
python main.py --model gpt-4o --dataset hsd --phase baseline-cross-dataset --auto-confirm
python main.py --model gpt-4o --dataset waymo --phase baseline-cross-dataset --auto-confirm
python main.py --model gpt-4o --dataset nuscenes --phase baseline-cross-dataset --auto-confirm

# 2. Dataset-specific optimization
python main.py --model gpt-4o --dataset covla --phase dataset-specific --auto-confirm
python main.py --model gpt-4o --dataset hsd --phase dataset-specific --auto-confirm
python main.py --model gpt-4o --dataset waymo --phase dataset-specific --auto-confirm
python main.py --model gpt-4o --dataset nuscenes --phase dataset-specific --auto-confirm

# 3. Generate comparative analysis
python analysis.py --results-dir results --output-dir analysis_output

# 4. Check cross-dataset performance
python main.py --model gpt-4o --dataset covla --status
python main.py --model gpt-4o --dataset hsd --status
python main.py --model gpt-4o --dataset waymo --status
python main.py --model gpt-4o --dataset nuscenes --status
```

### Custom Configuration Testing

```bash
# Test specific configurations
python main.py --model claude-3-opus --dataset covla \
  --config 01x06_300ms --resolution 4 --sample-size 15

python main.py --model claude-3-opus --dataset hsd \
  --config 03x03_600ms --resolution 5 --sample-size 15
```

## Output Structure

```
results/
├── covla/
│   ├── venuss_evaluation_gpt-4o_covla_20250918_143022.csv
│   └── evaluation_progress_gpt-4o_covla.json
└── hsd/
    ├── venuss_evaluation_gpt-4o_hsd_20250918_143156.csv
    └── evaluation_progress_gpt-4o_hsd.json

analysis_output/
├── analysis_report.json
├── dataset_comparison.png
├── covla_config_performance.png
└── hsd_config_performance.png
```

## Integration with VENUSS Pipeline

This evaluation system integrates with the complete VENUSS pipeline:

1. **Phase 1-4**: Data preparation (scenario analysis, frame metadata generation)
2. **Phase 5**: Human evaluation
3. **Phase 6**: VLM evaluation (this system)

The system uses:
- **Dataset configurations** from `config/datasets.py`
- **Frame metadata** from Phase 4 processing
- **Collage generation** via `utils/collage_manager.py`
- **On-demand extraction** via `utils/frame_extractor.py`
