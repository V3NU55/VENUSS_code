#!/usr/bin/env python3
"""
VENUSS Multi-Dataset Evaluation Main Interface

Command-line interface for running Vision-Language Model evaluations
across CoVLA and Honda Scenes datasets with systematic experimental phases.
"""

import argparse
import sys
from typing import Optional
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.config import EvaluationConfig
from config.datasets import DATASETS  # Import for dynamic dataset choices
from config.experimental_phases import (
    get_all_phase_names, get_phase_configs, PresentationMode,
    calculate_total_evaluations, get_experiment_summary,
    get_dataset_recommended_phases
)
from evaluator import VENUSSEvaluator


def print_dataset_info(dataset: str):
    """Print information about a specific dataset"""
    try:
        config = EvaluationConfig(dataset=dataset)
        info = config.get_dataset_info()

        print(f"\nDataset Information: {dataset.upper()}")
        print("=" * 60)
        print(f"Dataset name: {info['name']}")
        print(f"Questions: {info['questions']}")
        print(f"Annotations file: {info['annotations_file']}")
        print(f"Frame metadata: {info['frame_metadata_file']}")
        print(f"Results directory: {info['results_dir']}")

        # Show question types
        if dataset == 'covla':
            print(f"Focus: Behavioral dynamics evaluation")
            print(f"Question categories: Movement, direction, speed, following, acceleration, traffic lights, curves")
        else:  # hsd
            print(f"Focus: Environmental/contextual evaluation")
            print(f"Question categories: Weather, road type, time of day, traffic density, infrastructure, pedestrians, road condition")

    except Exception as e:
        print(f"Error loading dataset {dataset}: {e}")


def print_phase_summary(dataset: str = None):
    """Print summary of all experimental phases"""
    print("\n🧪 Available Experimental Phases:")
    print("=" * 60)

    summary = get_experiment_summary()
    total_evals = 0

    for phase_name, info in summary.items():
        print(f"\n📋 Phase: {phase_name}")
        print(f"   Description: {info['description']}")
        print(f"   Configurations: {info['num_configs']}")
        print(f"   Total evaluations: {info['total_evaluations']}")
        if info['fixed_params']:
            print(f"   Fixed parameters: {info['fixed_params']}")
        total_evals += info['total_evaluations']

    print(f"\nTotal evaluations per model: {total_evals}")
    print(f"For both datasets: {total_evals * 2} total evaluations")

    if dataset:
        recommended = get_dataset_recommended_phases(dataset)
        print(f"\nRecommended phases for {dataset}: {', '.join(recommended)}")


def print_model_status(model_name: str, dataset: str):
    """Print detailed status for a specific model on a dataset"""
    try:
        evaluator = VENUSSEvaluator(model_name, dataset, resume=True)
        status = evaluator.get_status()

        print(f"\nStatus for {model_name} on {dataset.upper()}:")
        print("=" * 50)
        print(f"Total evaluations: {status['total_evaluations']}")
        print(f"Successful evaluations: {status['successful_evaluations']}")
        print(f"Failed evaluations: {status['failed_evaluations']}")
        print(f"Success rate: {status['success_rate']:.1%}")
        print(f"Current phase: {status['current_phase'] or 'None'}")
        print(f"Current config: {status['current_config'] or 'None'}")
        print(f"Completed configs: {len(status['completed_configs'])}")
        print(f"Results file: {status['results_file']}")

        evaluator.cleanup()

    except Exception as e:
        print(f"Error getting status for {model_name} on {dataset}: {e}")


def run_phase_experiment(model_name: str, dataset: str, phase_name: str,
                        sample_size: Optional[int] = None, auto_confirm: bool = False):
    """Run a complete experimental phase"""
    try:
        print(f"\nStarting {phase_name} phase for {model_name} on {dataset.upper()}")

        # Get phase configuration
        phase_config = get_phase_configs(phase_name)
        expected_evals = calculate_total_evaluations(phase_name)

        if sample_size:
            print(f"📝 Overriding sample size to {sample_size} per configuration")
            expected_evals = sample_size * len(phase_config.configs)

        print(f"Expected evaluations: {expected_evals}")
        print(f"⏱️  Estimated time: {expected_evals * 30 / 3600:.1f} hours")

        # Confirm before starting (unless auto-confirm)
        if not auto_confirm:
            response = input("\nProceed with evaluation? (y/N): ")
            if response.lower() != 'y':
                print("Evaluation cancelled.")
                return

        # Initialize evaluator
        evaluator = VENUSSEvaluator(model_name, dataset, resume=True)
        evaluator.progress["current_phase"] = phase_name
        evaluator._save_progress()

        # Run each configuration in the phase
        phase_results = []
        for config in phase_config.configs:
            config_sample_size = sample_size or config.sample_size

            result = evaluator.evaluate_configuration(
                config_name=config.config_name,
                resolution_level=config.resolution_level,
                sample_size=config_sample_size,
                save_images=False  # Don't save images during evaluation
            )

            phase_results.append(result)

        # Mark phase as completed
        evaluator.progress["current_phase"] = None
        evaluator._save_progress()

        # Print summary
        total_success = sum(r['successful_evaluations'] for r in phase_results)
        total_evals = sum(r['total_evaluations'] for r in phase_results)
        overall_success_rate = total_success / total_evals if total_evals > 0 else 0

        print(f"\nPhase {phase_name} completed!")
        print(f"   Overall success rate: {overall_success_rate:.1%}")
        print(f"   Total evaluations: {total_evals}")
        print(f"   Model: {model_name}")
        print(f"   Dataset: {dataset}")

        evaluator.cleanup()

    except Exception as e:
        print(f"Error running phase experiment: {e}")
        raise


def run_custom_evaluation(model_name: str, dataset: str, config_name: str,
                         resolution_level: int, sample_size: int,
                         save_images: bool = False):
    """Run a custom evaluation configuration"""
    try:
        print(f"\nRunning custom evaluation:")
        print(f"   Model: {model_name}")
        print(f"   Dataset: {dataset}")
        print(f"   Configuration: {config_name}")
        print(f"   Resolution: {resolution_level}")
        print(f"   Sample size: {sample_size}")

        evaluator = VENUSSEvaluator(model_name, dataset, resume=True)

        result = evaluator.evaluate_configuration(
            config_name=config_name,
            resolution_level=resolution_level,
            sample_size=sample_size,
            save_images=save_images
        )

        print(f"\nCustom evaluation completed!")
        print(f"   Success rate: {result['success_rate']:.1%}")
        print(f"   Successful: {result['successful_evaluations']}")
        print(f"   Failed: {result['failed_evaluations']}")

        evaluator.cleanup()

    except Exception as e:
        print(f"Error running custom evaluation: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="VENUSS Multi-Dataset LLM Evaluation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show dataset information
  python main.py --dataset covla --info

  # Show phase summary
  python main.py --phases

  # Check model status
  python main.py --model gpt-4o --dataset covla --status

  # Run a phase experiment
  python main.py --model gpt-4o --dataset hsd --phase baseline-cross-dataset

  # Run custom evaluation
  python main.py --model claude-3-opus --dataset covla --config 03x03_500ms --resolution 4 --sample-size 10

  # Run with auto-confirmation
  python main.py --model gpt-4o --dataset covla --phase resolution-optimization --auto-confirm
        """)

    parser.add_argument("--model", type=str, help="Model name to evaluate")
    parser.add_argument("--dataset", type=str, choices=list(DATASETS.keys()),
                       help="Dataset to evaluate on")
    parser.add_argument("--phase", type=str, choices=get_all_phase_names(),
                       help="Experimental phase to run")
    parser.add_argument("--config", type=str, help="Custom configuration (e.g., 03x03_500ms)")
    parser.add_argument("--resolution", type=int, choices=range(1, 7),
                       help="Resolution level (1-6)")
    parser.add_argument("--sample-size", type=int, help="Override sample size")
    parser.add_argument("--save-images", action="store_true",
                       help="Save generated collages to disk")
    parser.add_argument("--auto-confirm", action="store_true",
                       help="Skip confirmation prompts")

    # Information commands
    parser.add_argument("--info", action="store_true",
                       help="Show dataset information")
    parser.add_argument("--phases", action="store_true",
                       help="Show available phases")
    parser.add_argument("--status", action="store_true",
                       help="Show model status")
    parser.add_argument("--available-models", action="store_true",
                       help="Show available models")

    args = parser.parse_args()

    # Handle information commands
    if args.available_models:
        config = EvaluationConfig()
        models = config.get_available_models()
        print("\nAvailable Models:")
        print("=" * 40)
        for model in models:
            model_config = config.get_model_config(model)
            print(f"  {model} ({model_config.provider})")
        return

    if args.phases:
        print_phase_summary(args.dataset)
        return

    if args.info:
        if not args.dataset:
            print("Error: --dataset required with --info")
            return
        print_dataset_info(args.dataset)
        return

    if args.status:
        if not args.model or not args.dataset:
            print("Error: --model and --dataset required with --status")
            return
        print_model_status(args.model, args.dataset)
        return

    # Handle evaluation commands
    if not args.model or not args.dataset:
        print("Error: --model and --dataset are required for evaluation")
        parser.print_help()
        return

    # Validate model
    config = EvaluationConfig(dataset=args.dataset)
    if args.model not in config.get_available_models():
        print(f"Error: Unknown model '{args.model}'")
        print(f"Available models: {', '.join(config.get_available_models())}")
        return

    # Run phase experiment
    if args.phase:
        run_phase_experiment(
            model_name=args.model,
            dataset=args.dataset,
            phase_name=args.phase,
            sample_size=args.sample_size,
            auto_confirm=args.auto_confirm
        )
        return

    # Run custom evaluation
    if args.config and args.resolution:
        if not args.sample_size:
            print("Error: --sample-size required for custom evaluation")
            return

        run_custom_evaluation(
            model_name=args.model,
            dataset=args.dataset,
            config_name=args.config,
            resolution_level=args.resolution,
            sample_size=args.sample_size,
            save_images=args.save_images
        )
        return

    # If no specific action, show help
    parser.print_help()


if __name__ == "__main__":
    main()