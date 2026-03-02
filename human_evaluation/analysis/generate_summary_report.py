#!/usr/bin/env python3
"""
Generate a comprehensive summary report of all evaluators' time statistics.

This script combines the individual analysis results and creates:
- Overall summary statistics across all evaluators
- Comparative analysis between evaluators
- Combined visualizations
- Summary report in text and HTML format
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
import glob
import argparse
from config.datasets import DATASETS


def load_all_evaluator_data(analysis_dir):
    """Load detailed data for all evaluators."""
    detailed_files = glob.glob(os.path.join(analysis_dir, "*_detailed_data.csv"))
    
    all_data = []
    for file in detailed_files:
        df = pd.read_csv(file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        all_data.append(df)
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def load_all_session_stats(analysis_dir):
    """Load session statistics for all evaluators."""
    session_files = glob.glob(os.path.join(analysis_dir, "*_session_stats.csv"))
    
    all_sessions = []
    for file in session_files:
        df = pd.read_csv(file)
        df['start_time'] = pd.to_datetime(df['start_time'])
        df['end_time'] = pd.to_datetime(df['end_time'])
        all_sessions.append(df)
    
    if all_sessions:
        combined_df = pd.concat(all_sessions, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def load_all_daily_stats(analysis_dir):
    """Load daily statistics for all evaluators."""
    daily_files = glob.glob(os.path.join(analysis_dir, "*_daily_stats.csv"))
    
    all_daily = []
    for file in daily_files:
        df = pd.read_csv(file)
        df['date'] = pd.to_datetime(df['date'])
        all_daily.append(df)
    
    if all_daily:
        combined_df = pd.concat(all_daily, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def load_all_resolution_stats(analysis_dir):
    """Load resolution statistics for all evaluators."""
    resolution_files = glob.glob(os.path.join(analysis_dir, "*_resolution_stats.csv"))
    
    all_resolution = []
    for file in resolution_files:
        df = pd.read_csv(file)
        all_resolution.append(df)
    
    if all_resolution:
        combined_df = pd.concat(all_resolution, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def generate_comparative_plots(all_data, session_data, daily_data, resolution_data, output_dir):
    """Generate comparative plots across all evaluators."""
    
    # Set up the style
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 12})
    
    # 1. Comparison of average evaluation times by evaluator
    plt.figure(figsize=(12, 8))
    
    # Calculate average evaluation time per evaluator (excluding breaks)
    evaluator_stats = []
    for evaluator in all_data['evaluator'].unique():
        eval_data = all_data[all_data['evaluator'] == evaluator]
        valid_times = eval_data['eval_time'].dropna()
        
        if len(valid_times) > 0:
            evaluator_stats.append({
                'evaluator': evaluator,
                'avg_time': valid_times.mean(),
                'median_time': valid_times.median(),
                'std_time': valid_times.std(),
                'total_evaluations': len(eval_data),
                'valid_evaluations': len(valid_times),
                'total_breaks': eval_data['is_break'].sum()
            })
    
    eval_stats_df = pd.DataFrame(evaluator_stats)
    
    # Create subplot for evaluator comparison
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Average time per evaluator
    sns.barplot(data=eval_stats_df, x='evaluator', y='avg_time', ax=ax1)
    ax1.set_title('Average Evaluation Time by Evaluator')
    ax1.set_ylabel('Average Time (minutes)')
    ax1.tick_params(axis='x', rotation=45)
    
    # Total evaluations per evaluator
    sns.barplot(data=eval_stats_df, x='evaluator', y='total_evaluations', ax=ax2)
    ax2.set_title('Total Evaluations by Evaluator')
    ax2.set_ylabel('Number of Evaluations')
    ax2.tick_params(axis='x', rotation=45)
    
    # Daily work time comparison
    if not daily_data.empty:
        sns.boxplot(data=daily_data, x='evaluator', y='total_work_minutes', ax=ax3)
        ax3.set_title('Daily Work Time Distribution by Evaluator')
        ax3.set_ylabel('Daily Work Time (minutes)')
        ax3.tick_params(axis='x', rotation=45)
    
    # Resolution comparison across evaluators
    if not resolution_data.empty:
        resolution_pivot = resolution_data.pivot(index='resolution', columns='evaluator', values='avg_time_per_eval')
        sns.heatmap(resolution_pivot, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax4)
        ax4.set_title('Average Time by Resolution and Evaluator')
        ax4.set_xlabel('Evaluator')
        ax4.set_ylabel('Resolution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparative_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Time distribution comparison
    plt.figure(figsize=(14, 8))
    
    for evaluator in all_data['evaluator'].unique():
        eval_data = all_data[all_data['evaluator'] == evaluator]
        valid_times = eval_data['eval_time'].dropna()
        
        if len(valid_times) > 0:
            plt.hist(valid_times, bins=30, alpha=0.7, label=f'{evaluator} (n={len(valid_times)})')
    
    plt.xlabel('Evaluation Time (minutes)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Evaluation Times by Evaluator')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'time_distribution_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Work patterns over time
    if not daily_data.empty:
        plt.figure(figsize=(16, 8))
        
        for evaluator in daily_data['evaluator'].unique():
            eval_daily = daily_data[daily_data['evaluator'] == evaluator].sort_values('date')
            plt.plot(eval_daily['date'], eval_daily['total_work_minutes'], 
                    marker='o', label=evaluator, linewidth=2, markersize=6)
        
        plt.xlabel('Date')
        plt.ylabel('Daily Work Time (minutes)')
        plt.title('Daily Work Time Patterns by Evaluator')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'daily_work_patterns.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    return eval_stats_df

def generate_summary_report(all_data, session_data, daily_data, resolution_data, eval_stats_df, output_dir):
    """Generate a comprehensive summary report."""
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("COMPREHENSIVE EVALUATION TIME ANALYSIS REPORT")
    report_lines.append("="*80)
    report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # Overall statistics
    report_lines.append("OVERALL STATISTICS ACROSS ALL EVALUATORS:")
    report_lines.append("-" * 50)
    
    total_evaluations = len(all_data)
    total_evaluators = len(all_data['evaluator'].unique())
    total_valid_times = len(all_data['eval_time'].dropna())
    total_breaks = all_data['is_break'].sum()
    
    report_lines.append(f"Total evaluators: {total_evaluators}")
    report_lines.append(f"Total evaluations: {total_evaluations}")
    if total_evaluations > 0:
        report_lines.append(f"Valid evaluation times: {total_valid_times} ({total_valid_times/total_evaluations*100:.1f}%)")
    report_lines.append(f"Total breaks detected: {total_breaks}")
    
    if not daily_data.empty:
        total_work_time = daily_data['total_work_minutes'].sum()
        total_days = len(daily_data)
        report_lines.append(f"Total work time: {total_work_time:.2f} minutes ({total_work_time/60:.2f} hours)")
        report_lines.append(f"Total work days: {total_days}")
        if total_days > 0:
            report_lines.append(f"Average work time per day: {total_work_time/total_days:.2f} minutes")
    
    report_lines.append("")
    
    # Individual evaluator statistics
    report_lines.append("INDIVIDUAL EVALUATOR STATISTICS:")
    report_lines.append("-" * 50)
    
    for _, row in eval_stats_df.iterrows():
        evaluator = row['evaluator']
        report_lines.append(f"\n{evaluator}:")
        report_lines.append(f"  Total evaluations: {row['total_evaluations']}")
        if row['total_evaluations'] > 0:
            report_lines.append(f"  Valid evaluation times: {row['valid_evaluations']} ({row['valid_evaluations']/row['total_evaluations']*100:.1f}%)")
        report_lines.append(f"  Breaks detected: {row['total_breaks']}")
        report_lines.append(f"  Average time per evaluation: {row['avg_time']:.2f} minutes")
        report_lines.append(f"  Median time per evaluation: {row['median_time']:.2f} minutes")
        report_lines.append(f"  Standard deviation: {row['std_time']:.2f} minutes")
        
        # Add daily statistics for this evaluator
        eval_daily = daily_data[daily_data['evaluator'] == evaluator]
        if not eval_daily.empty:
            report_lines.append(f"  Total work days: {len(eval_daily)}")
            report_lines.append(f"  Total work time: {eval_daily['total_work_minutes'].sum():.2f} minutes ({eval_daily['total_work_minutes'].sum()/60:.2f} hours)")
            report_lines.append(f"  Average daily work time: {eval_daily['total_work_minutes'].mean():.2f} minutes")
            report_lines.append(f"  Maximum daily work time: {eval_daily['total_work_minutes'].max():.2f} minutes")
        
        # Add session statistics for this evaluator
        eval_sessions = session_data[session_data['evaluator'] == evaluator]
        if not eval_sessions.empty:
            report_lines.append(f"  Total sessions: {len(eval_sessions)}")
            report_lines.append(f"  Average session duration: {eval_sessions['duration_minutes'].mean():.2f} minutes")
            report_lines.append(f"  Average evaluations per session: {eval_sessions['evaluation_count'].mean():.2f}")
    
    report_lines.append("")
    
    # Resolution analysis
    if not resolution_data.empty:
        report_lines.append("RESOLUTION LEVEL ANALYSIS:")
        report_lines.append("-" * 50)
        
        for resolution in sorted(resolution_data['resolution'].unique()):
            res_data = resolution_data[resolution_data['resolution'] == resolution]
            report_lines.append(f"\nResolution {resolution}:")
            
            total_evals = res_data['evaluation_count'].sum()
            total_valid = res_data['valid_time_count'].sum()
            avg_time = res_data['avg_time_per_eval'].mean()
            
            report_lines.append(f"  Total evaluations: {total_evals}")
            report_lines.append(f"  Valid times: {total_valid}")
            report_lines.append(f"  Average time across evaluators: {avg_time:.2f} minutes")
            
            for _, row in res_data.iterrows():
                if not pd.isna(row['avg_time_per_eval']):
                    report_lines.append(f"    {row['evaluator']}: {row['avg_time_per_eval']:.2f} min")
    
    report_lines.append("")
    
    # Key insights
    if not eval_stats_df.empty:
        report_lines.append("KEY INSIGHTS:")
        report_lines.append("-" * 50)
        
        # Find fastest and slowest evaluators
        fastest_evaluator = eval_stats_df.loc[eval_stats_df['avg_time'].idxmin()]
        slowest_evaluator = eval_stats_df.loc[eval_stats_df['avg_time'].idxmax()]
        
        report_lines.append(f"• Fastest evaluator: {fastest_evaluator['evaluator']} ({fastest_evaluator['avg_time']:.2f} min/eval)")
        report_lines.append(f"• Slowest evaluator: {slowest_evaluator['evaluator']} ({slowest_evaluator['avg_time']:.2f} min/eval)")
        
        # Most productive evaluator
        most_productive = eval_stats_df.loc[eval_stats_df['total_evaluations'].idxmax()]
        report_lines.append(f"• Most evaluations completed: {most_productive['evaluator']} ({most_productive['total_evaluations']} evaluations)")
        
        # Break analysis
        most_breaks = eval_stats_df.loc[eval_stats_df['total_breaks'].idxmax()]
        report_lines.append(f"• Most breaks taken: {most_breaks['evaluator']} ({most_breaks['total_breaks']} breaks)")
    
    # Overall efficiency
    if total_valid_times > 0:
        overall_avg_time = all_data['eval_time'].dropna().mean()
        overall_median_time = all_data['eval_time'].dropna().median()
        report_lines.append(f"• Overall average evaluation time: {overall_avg_time:.2f} minutes")
        report_lines.append(f"• Overall median evaluation time: {overall_median_time:.2f} minutes")
    
    report_lines.append("")
    report_lines.append("="*80)
    
    # Save report to file
    report_text = "\n".join(report_lines)
    
    with open(os.path.join(output_dir, 'summary_report.txt'), 'w') as f:
        f.write(report_text)
    
    return report_text

def main():
    """Main function to generate summary report."""
    parser = argparse.ArgumentParser(description="Generate a summary report for human evaluation time statistics.")
    parser.add_argument('--dataset', type=str, required=True, choices=list(DATASETS.keys()),
                        help='The dataset to analyze (covla or hsd).')
    args = parser.parse_args()

    analysis_dir = os.path.join('results', args.dataset, 'analysis')

    if not os.path.exists(analysis_dir):
        print(f"Analysis directory {analysis_dir} not found. Please run analyze_evaluation_times.py first.")
        return
    
    print("Loading data from all evaluators...")
    
    # Load all data
    all_data = load_all_evaluator_data(analysis_dir)
    session_data = load_all_session_stats(analysis_dir)
    daily_data = load_all_daily_stats(analysis_dir)
    resolution_data = load_all_resolution_stats(analysis_dir)
    
    if all_data.empty:
        print(f"No evaluation data found in {analysis_dir}. Please run analyze_evaluation_times.py first.")
        return
    
    print(f"Loaded data for {len(all_data['evaluator'].unique())} evaluators")
    print(f"Total evaluations: {len(all_data)}")
    
    # Generate comparative plots
    print("Generating comparative visualizations...")
    eval_stats_df = generate_comparative_plots(all_data, session_data, daily_data, resolution_data, analysis_dir)
    
    # Generate summary report
    print("Generating summary report...")
    report_text = generate_summary_report(all_data, session_data, daily_data, resolution_data, eval_stats_df, analysis_dir)
    
    print("\n" + report_text)
    
    print(f"\nSummary report and visualizations saved to {analysis_dir}/")
    print("Files generated:")
    print("- summary_report.txt")
    print("- comparative_analysis.png")
    print("- time_distribution_comparison.png")
    print("- daily_work_patterns.png")

if __name__ == "__main__":
    main()