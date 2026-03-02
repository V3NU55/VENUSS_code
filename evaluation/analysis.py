#!/usr/bin/env python3
"""
VENUSS Evaluation Analysis Tools

Analysis utilities for processing and comparing VLM evaluation results
across CoVLA and Honda Scenes datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
from config.datasets import DATASETS



class VENUSSAnalyzer:
    """Analysis tools for VENUSS evaluation results"""

    def __init__(self, results_dir: Path):
        """
        Initialize analyzer

        Args:
            results_dir: Directory containing evaluation results
        """
        self.results_dir = Path(results_dir)
        self.covla_results = self._load_dataset_results('covla')
        self.hsd_results = self._load_dataset_results('hsd')

    def _load_dataset_results(self, dataset: str) -> Dict[str, pd.DataFrame]:
        """Load all results for a specific dataset"""
        dataset_dir = self.results_dir / dataset
        results = {}

        if not dataset_dir.exists():
            print(f"Warning: No results directory found for {dataset}")
            return results

        # Load CSV files for each model
        for csv_file in dataset_dir.glob("venuss_evaluation_*.csv"):
            # Extract model name from filename
            filename = csv_file.stem
            parts = filename.split('_')
            if len(parts) >= 4:
                model_name = parts[2]  # venuss_evaluation_MODEL_DATASET_TIMESTAMP.csv

                try:
                    df = pd.read_csv(csv_file)
                    if model_name not in results:
                        results[model_name] = []
                    results[model_name].append(df)
                except Exception as e:
                    print(f"Error loading {csv_file}: {e}")

        # Concatenate multiple files per model
        for model_name in results:
            if results[model_name]:
                results[model_name] = pd.concat(results[model_name], ignore_index=True)
            else:
                del results[model_name]

        return results

    def get_dataset_summary(self, dataset: str) -> Dict:
        """Get summary statistics for a dataset"""
        if dataset == 'covla':
            results = self.covla_results
        else:
            results = self.hsd_results

        summary = {
            'dataset': dataset,
            'models': list(results.keys()),
            'total_models': len(results),
            'model_summaries': {}
        }

        for model_name, df in results.items():
            model_summary = {
                'total_evaluations': len(df),
                'successful_evaluations': df['success'].sum() if 'success' in df.columns else 0,
                'success_rate': df['success'].mean() if 'success' in df.columns else 0,
                'unique_configs': df['config_name'].nunique() if 'config_name' in df.columns else 0,
                'resolution_levels': sorted(df['resolution_level'].unique().tolist()) if 'resolution_level' in df.columns else [],
                'date_range': {
                    'earliest': df['timestamp'].min() if 'timestamp' in df.columns else None,
                    'latest': df['timestamp'].max() if 'timestamp' in df.columns else None
                }
            }
            summary['model_summaries'][model_name] = model_summary

        return summary

    def compare_datasets(self) -> Dict:
        """Compare performance across datasets"""
        covla_summary = self.get_dataset_summary('covla')
        hsd_summary = self.get_dataset_summary('hsd')

        # Find common models
        common_models = set(covla_summary['models']) & set(hsd_summary['models'])

        comparison = {
            'common_models': list(common_models),
            'covla_only': set(covla_summary['models']) - common_models,
            'hsd_only': set(hsd_summary['models']) - common_models,
            'model_comparisons': {}
        }

        for model in common_models:
            covla_stats = covla_summary['model_summaries'][model]
            hsd_stats = hsd_summary['model_summaries'][model]

            comparison['model_comparisons'][model] = {
                'covla': {
                    'evaluations': covla_stats['total_evaluations'],
                    'success_rate': covla_stats['success_rate']
                },
                'hsd': {
                    'evaluations': hsd_stats['total_evaluations'],
                    'success_rate': hsd_stats['success_rate']
                },
                'performance_difference': hsd_stats['success_rate'] - covla_stats['success_rate']
            }

        return comparison

    def analyze_configuration_performance(self, dataset: str, model: str = None) -> pd.DataFrame:
        """Analyze performance by configuration"""
        if dataset == 'covla':
            results = self.covla_results
        else:
            results = self.hsd_results

        if model:
            if model not in results:
                raise ValueError(f"Model {model} not found in {dataset} results")
            model_results = {model: results[model]}
        else:
            model_results = results

        config_analysis = []

        for model_name, df in model_results.items():
            if 'config_name' not in df.columns or 'success' not in df.columns:
                continue

            config_stats = df.groupby('config_name').agg({
                'success': ['count', 'sum', 'mean'],
                'resolution_level': 'mean'
            }).round(3)

            config_stats.columns = ['total_evals', 'successful_evals', 'success_rate', 'avg_resolution']
            config_stats = config_stats.reset_index()
            config_stats['model'] = model_name
            config_stats['dataset'] = dataset

            config_analysis.append(config_stats)

        if config_analysis:
            return pd.concat(config_analysis, ignore_index=True)
        else:
            return pd.DataFrame()

    def analyze_resolution_impact(self, dataset: str) -> pd.DataFrame:
        """Analyze impact of resolution on performance"""
        if dataset == 'covla':
            results = self.covla_results
        else:
            results = self.hsd_results

        resolution_analysis = []

        for model_name, df in results.items():
            if 'resolution_level' not in df.columns or 'success' not in df.columns:
                continue

            res_stats = df.groupby('resolution_level').agg({
                'success': ['count', 'sum', 'mean']
            }).round(3)

            res_stats.columns = ['total_evals', 'successful_evals', 'success_rate']
            res_stats = res_stats.reset_index()
            res_stats['model'] = model_name
            res_stats['dataset'] = dataset

            resolution_analysis.append(res_stats)

        if resolution_analysis:
            return pd.concat(resolution_analysis, ignore_index=True)
        else:
            return pd.DataFrame()

    def create_performance_plots(self, output_dir: Path):
        """Create performance visualization plots"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # 1. Dataset comparison plot
        comparison = self.compare_datasets()
        if comparison['common_models']:
            self._plot_dataset_comparison(comparison, output_dir / 'dataset_comparison.png')

        # 2. Configuration performance plots
        for dataset in ['covla', 'hsd']:
            config_df = self.analyze_configuration_performance(dataset)
            if not config_df.empty:
                self._plot_configuration_performance(config_df, dataset,
                                                   output_dir / f'{dataset}_config_performance.png')

        # 3. Resolution impact plots
        for dataset in ['covla', 'hsd']:
            res_df = self.analyze_resolution_impact(dataset)
            if not res_df.empty:
                self._plot_resolution_impact(res_df, dataset,
                                           output_dir / f'{dataset}_resolution_impact.png')

    def _plot_dataset_comparison(self, comparison: Dict, output_path: Path):
        """Plot cross-dataset performance comparison"""
        models = list(comparison['model_comparisons'].keys())
        covla_rates = [comparison['model_comparisons'][m]['covla']['success_rate'] for m in models]
        hsd_rates = [comparison['model_comparisons'][m]['hsd']['success_rate'] for m in models]

        plt.figure(figsize=(12, 8))
        x = np.arange(len(models))
        width = 0.35

        plt.bar(x - width/2, covla_rates, width, label='CoVLA', alpha=0.8)
        plt.bar(x + width/2, hsd_rates, width, label='Honda Scenes', alpha=0.8)

        plt.xlabel('Model')
        plt.ylabel('Success Rate')
        plt.title('VLM Performance Comparison: CoVLA vs Honda Scenes')
        plt.xticks(x, models, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_configuration_performance(self, df: pd.DataFrame, dataset: str, output_path: Path):
        """Plot configuration performance"""
        if df.empty:
            return

        plt.figure(figsize=(15, 8))

        # Group by config and calculate mean success rate across models
        config_means = df.groupby('config_name')['success_rate'].mean().sort_values(ascending=False)

        plt.bar(range(len(config_means)), config_means.values)
        plt.xlabel('Configuration')
        plt.ylabel('Mean Success Rate')
        plt.title(f'Configuration Performance on {dataset.upper()}')
        plt.xticks(range(len(config_means)), config_means.index, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_resolution_impact(self, df: pd.DataFrame, dataset: str, output_path: Path):
        """Plot resolution impact on performance"""
        if df.empty:
            return

        plt.figure(figsize=(10, 6))

        # Plot each model's resolution performance
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            plt.plot(model_data['resolution_level'], model_data['success_rate'],
                    marker='o', label=model, linewidth=2)

        plt.xlabel('Resolution Level')
        plt.ylabel('Success Rate')
        plt.title(f'Resolution Impact on {dataset.upper()} Performance')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def generate_report(self, output_path: Path):
        """Generate comprehensive analysis report"""
        report = {
            'generated_at': datetime.now().isoformat(),
            'covla_summary': self.get_dataset_summary('covla'),
            'hsd_summary': self.get_dataset_summary('hsd'),
            'cross_dataset_comparison': self.compare_datasets()
        }

        # Add configuration analysis
        report['configuration_analysis'] = {}
        for dataset in ['covla', 'hsd']:
            config_df = self.analyze_configuration_performance(dataset)
            if not config_df.empty:
                report['configuration_analysis'][dataset] = config_df.to_dict('records')

        # Add resolution analysis
        report['resolution_analysis'] = {}
        for dataset in ['covla', 'hsd']:
            res_df = self.analyze_resolution_impact(dataset)
            if not res_df.empty:
                report['resolution_analysis'][dataset] = res_df.to_dict('records')

        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"Analysis report saved to {output_path}")


def main():
    """Main analysis function"""
    import argparse

    parser = argparse.ArgumentParser(description="VENUSS Evaluation Analysis")
    parser.add_argument("--results-dir", type=Path, required=True,
                       help="Directory containing evaluation results")
    parser.add_argument("--output-dir", type=Path, default="analysis_output",
                       help="Output directory for analysis results")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()),
                       help="Analyze specific dataset only")
    parser.add_argument("--model", type=str, help="Analyze specific model only")

    args = parser.parse_args()

    # Create analyzer
    analyzer = VENUSSAnalyzer(args.results_dir)

    # Create output directory
    args.output_dir.mkdir(exist_ok=True)

    # Generate plots
    analyzer.create_performance_plots(args.output_dir)

    # Generate report
    analyzer.generate_report(args.output_dir / 'analysis_report.json')

    # Print summaries
    if args.dataset:
        summary = analyzer.get_dataset_summary(args.dataset)
        print(f"\n{args.dataset.upper()} Summary:")
        print(f"Models: {summary['total_models']}")
        for model, stats in summary['model_summaries'].items():
            print(f"  {model}: {stats['success_rate']:.1%} success rate ({stats['total_evaluations']} evals)")
    else:
        # Print both datasets
        for dataset in ['covla', 'hsd']:
            summary = analyzer.get_dataset_summary(dataset)
            print(f"\n{dataset.upper()} Summary:")
            print(f"Models: {summary['total_models']}")
            for model, stats in summary['model_summaries'].items():
                print(f"  {model}: {stats['success_rate']:.1%} success rate ({stats['total_evaluations']} evals)")


if __name__ == "__main__":
    main()