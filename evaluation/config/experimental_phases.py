"""
Experimental Phase Configurations for Multi-Dataset LLM Evaluation

This module defines systematic test configurations for finding optimal
image presentation parameters across multiple datasets and dimensions:
- Resolution levels
- Frame counts
- Temporal intervals
- Grid layouts
- Presentation modes
- Dataset-specific evaluation patterns
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum

class PresentationMode(Enum):
    """Image presentation modes"""
    COLLAGE = "collage"        # Single collage image (current)
    SEPARATE = "separate"      # Individual images sent separately
    BATCH = "batch"            # Multiple images in single API call

@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""
    config_name: str           # e.g., "03x02_200ms"
    presentation_mode: PresentationMode
    resolution_level: int      # 1-6
    sample_size: int           # Number of evaluations
    description: str           # Human-readable description

@dataclass
class PhaseDefinition:
    """Definition of an experimental phase"""
    name: str
    description: str
    configs: List[ExperimentConfig]
    fixed_params: Dict[str, any]  # Parameters held constant for this phase

# VENUSS Multi-Dataset Evaluation Phases

# Phase 1: Baseline Cross-Dataset Validation
PHASE_1_BASELINE = PhaseDefinition(
    name="baseline-cross-dataset",
    description="Validate framework across CoVLA and Honda Scenes datasets",
    configs=[
        ExperimentConfig(
            config_name="02x02_500ms",
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=3,  # Medium resolution for faster testing
            sample_size=4,       # Smaller sample for quick validation
            description="Cross-dataset baseline validation"
        )
    ],
    fixed_params={
        "config": "02x02_500ms",
        "presentation_mode": PresentationMode.COLLAGE,
        "resolution_level": 3
    }
)

# Phase 2: Resolution Optimization Per Dataset
PHASE_2_RESOLUTION = PhaseDefinition(
    name="resolution-optimization",
    description="Find optimal resolution levels for each dataset type",
    configs=[
        ExperimentConfig(
            config_name="03x03_500ms",
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=level,
            sample_size=15,
            description=f"Resolution optimization at level {level}"
        ) for level in range(1, 7)  # All 6 resolution levels
    ],
    fixed_params={
        "config": "03x3_500ms",
        "presentation_mode": PresentationMode.COLLAGE
    }
)

# Phase 3: Grid Configuration Evaluation
PHASE_3_GRID_CONFIGS = PhaseDefinition(
    name="grid-configurations",
    description="Evaluate performance across different grid layouts",
    configs=[
        ExperimentConfig(
            config_name=config,
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=4,
            sample_size=12,
            description=f"Grid layout evaluation: {config}"
        ) for config in [
            # Horizontal timelines (behavioral sequences)
            "01x03_500ms",  # Short timeline
            "01x05_500ms",  # Medium timeline
            "01x08_500ms",  # Long timeline

            # Standard grids (balanced view)
            "02x02_500ms",  # Compact grid
            "03x03_500ms",  # Standard grid
            "04x02_500ms",  # Wide grid

            # Vertical stacks (progression view)
            "05x01_500ms",  # Medium stack
            "08x01_500ms",  # Long stack
        ]
    ],
    fixed_params={
        "resolution_level": 4,
        "presentation_mode": PresentationMode.COLLAGE,
        "interval": "500ms"
    }
)

# Phase 4: Temporal Interval Analysis
PHASE_4_TEMPORAL = PhaseDefinition(
    name="temporal-intervals",
    description="Optimize temporal spacing for dynamic vs environmental evaluation",
    configs=[
        ExperimentConfig(
            config_name=f"03x03_{interval}",
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=4,
            sample_size=12,
            description=f"Temporal analysis: {interval} interval"
        ) for interval in [
            "200ms",  # Fast dynamics
            "300ms",  # Standard dynamics
            "500ms",  # Balanced temporal
            "700ms",  # Slow progression
            "1000ms"  # Environmental changes
        ]
    ],
    fixed_params={
        "grid": "03x03",
        "resolution_level": 4,
        "presentation_mode": PresentationMode.COLLAGE
    }
)

# Phase 5: Dataset-Specific Optimization
PHASE_5_DATASET_SPECIFIC = PhaseDefinition(
    name="dataset-specific",
    description="Fine-tune parameters for each dataset's evaluation focus",
    configs=[
        # CoVLA optimized configs (behavioral focus)
        ExperimentConfig(
            config_name="01x06_300ms",  # Timeline for behavior
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=4,
            sample_size=15,
            description="CoVLA behavioral timeline"
        ),
        ExperimentConfig(
            config_name="02x03_400ms",  # Grid for dynamics
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=4,
            sample_size=15,
            description="CoVLA dynamics grid"
        ),

        # HSD optimized configs (environmental focus)
        ExperimentConfig(
            config_name="03x03_600ms",  # Grid for environment
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=5,  # Higher res for environmental details
            sample_size=15,
            description="HSD environmental grid"
        ),
        ExperimentConfig(
            config_name="04x02_800ms",  # Wide view for context
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=5,
            sample_size=15,
            description="HSD contextual view"
        )
    ],
    fixed_params={
        "presentation_mode": PresentationMode.COLLAGE
    }
)

# Phase 6: Comprehensive Evaluation
PHASE_6_COMPREHENSIVE = PhaseDefinition(
    name="comprehensive-evaluation",
    description="Full evaluation using optimal parameters from previous phases",
    configs=[
        ExperimentConfig(
            config_name=config,
            presentation_mode=PresentationMode.COLLAGE,
            resolution_level=4,
            sample_size=25,  # Larger sample for final evaluation
            description=f"Comprehensive evaluation: {config}"
        ) for config in [
            # Best performing configurations from previous phases
            "01x05_300ms",   # Timeline
            "03x03_500ms",   # Standard grid
            "04x02_600ms",   # Wide grid
            "05x01_400ms"    # Vertical stack
        ]
    ],
    fixed_params={
        "presentation_mode": PresentationMode.COLLAGE
    }
)

# Registry of all phases
PHASES = {
    "baseline-cross-dataset": PHASE_1_BASELINE,
    "resolution-optimization": PHASE_2_RESOLUTION,
    "grid-configurations": PHASE_3_GRID_CONFIGS,
    "temporal-intervals": PHASE_4_TEMPORAL,
    "dataset-specific": PHASE_5_DATASET_SPECIFIC,
    "comprehensive-evaluation": PHASE_6_COMPREHENSIVE
}

def get_all_phase_names() -> List[str]:
    """Get list of all available phase names"""
    return list(PHASES.keys())

def get_phase_configs(phase_name: str) -> PhaseDefinition:
    """Get configuration for a specific phase"""
    if phase_name not in PHASES:
        raise ValueError(f"Unknown phase: {phase_name}. Available: {list(PHASES.keys())}")
    return PHASES[phase_name]

def calculate_total_evaluations(phase_name: str) -> int:
    """Calculate total number of evaluations for a phase"""
    phase = get_phase_configs(phase_name)
    return sum(config.sample_size for config in phase.configs)

def get_experiment_summary() -> Dict[str, Dict]:
    """Get summary of all experimental phases"""
    summary = {}
    for phase_name, phase in PHASES.items():
        summary[phase_name] = {
            'description': phase.description,
            'num_configs': len(phase.configs),
            'total_evaluations': calculate_total_evaluations(phase_name),
            'fixed_params': phase.fixed_params
        }
    return summary

def get_dataset_recommended_phases(dataset: str) -> List[str]:
    """Get recommended evaluation phases for a specific dataset"""
    if dataset == 'covla':
        return [
            "baseline-cross-dataset",
            "resolution-optimization",
            "grid-configurations",
            "temporal-intervals",
            "dataset-specific"
        ]
    elif dataset == 'hsd':
        return [
            "baseline-cross-dataset",
            "resolution-optimization",
            "grid-configurations",
            "dataset-specific"
        ]
    else:
        return list(PHASES.keys())

def validate_phase_config(phase_name: str, dataset: str) -> bool:
    """Validate that a phase configuration is suitable for a dataset"""
    try:
        phase = get_phase_configs(phase_name)
        # All phases are designed to work with both datasets
        return True
    except ValueError:
        return False