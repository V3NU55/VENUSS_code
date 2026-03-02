#!/usr/bin/env python3
"""
Quick statistics display for evaluation time analysis.
Shows the most important metrics in a clean, readable format.
"""

import pandas as pd
import glob
import os
import argparse
from config.datasets import DATASETS


def display_quick_stats():
    """Display key statistics in a clean format."""
    parser = argparse.ArgumentParser(description="Display quick stats for human evaluation time analysis.")
    parser.add_argument('--dataset', type=str, required=True, choices=list(DATASETS.keys()),
                        help='The dataset to analyze (covla or hsd).')
    args = parser.parse_args()

    analysis_dir = os.path.join('..', 'results', args.dataset, 'analysis')

    # Check if analysis has been run
    if not os.path.exists(analysis_dir):
        print(f"❌ No analysis found in {analysis_dir}. Please run: python analysis/analyze_evaluation_times.py --dataset {args.dataset}")
        return
    
    # Load summary report if it exists
    summary_file = os.path.join(analysis_dir, "summary_report.txt")
    if os.path.exists(summary_file):
        print(f"📊 {args.dataset.upper()} EVALUATION TIME ANALYSIS - QUICK SUMMARY")
        print("=" * 60)
        
        # Load detailed data to calculate some additional metrics
        detailed_files = glob.glob(os.path.join(analysis_dir, "*_detailed_data.csv"))
        
        if detailed_files:
            all_data = []
            for file in detailed_files:
                df = pd.read_csv(file)
                all_data.append(df)
            
            if not all_data:
                print("No data in detailed CSV files.")
                return

            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Calculate key metrics
            total_evaluators = len(combined_df['evaluator'].unique())
            total_evaluations = len(combined_df)
            valid_times = combined_df['eval_time'].dropna()
            total_breaks = combined_df['is_break'].sum()
            
            print(f"👥 Total Evaluators: {total_evaluators}")
            print(f"📝 Total Evaluations: {total_evaluations:,}")
            if total_evaluations > 0:
                print(f"✅ Valid Evaluation Times: {len(valid_times):,} ({len(valid_times)/total_evaluations*100:.1f}%)")
            print(f"☕ Total Breaks Detected: {total_breaks}")
            print()
            
            # Time statistics
            if len(valid_times) > 0:
                avg_time = valid_times.mean()
                median_time = valid_times.median()
                min_time = valid_times.min()
                max_time = valid_times.max()
                
                print("⏱️  TIME STATISTICS (excluding breaks):")
                print(f"   Average time per evaluation: {avg_time:.2f} minutes ({avg_time*60:.0f} seconds)")
                print(f"   Median time per evaluation:  {median_time:.2f} minutes ({median_time*60:.0f} seconds)")
                print(f"   Fastest evaluation:          {min_time:.2f} minutes ({min_time*60:.0f} seconds)")
                print(f"   Slowest evaluation:          {max_time:.2f} minutes ({max_time*60:.0f} seconds)")
                print()
            
            # Individual evaluator performance
            print("👤 EVALUATOR PERFORMANCE:")
            evaluator_stats = []
            for evaluator in combined_df['evaluator'].unique():
                eval_data = combined_df[combined_df['evaluator'] == evaluator]
                valid_eval_times = eval_data['eval_time'].dropna()
                
                if len(valid_eval_times) > 0:
                    evaluator_stats.append({
                        'name': evaluator,
                        'total_evals': len(eval_data),
                        'avg_time': valid_eval_times.mean(),
                        'breaks': eval_data['is_break'].sum()
                    })
            
            # Sort by average time
            evaluator_stats.sort(key=lambda x: x['avg_time'])
            
            for i, stats in enumerate(evaluator_stats):
                speed_emoji = "🚀" if i == 0 else "🐢" if i == len(evaluator_stats)-1 else "⚡"
                print(f"   {speed_emoji} {stats['name']:<12}: {stats['total_evals']:>3} evals, "
                      f"{stats['avg_time']:.2f} min/eval, {stats['breaks']:>2} breaks")
            
            print()
            
            # Resolution analysis
            resolution_files = glob.glob(os.path.join(analysis_dir, "*_resolution_stats.csv"))
            if resolution_files:
                print("🔍 RESOLUTION LEVEL PERFORMANCE:")
                
                all_res_data = []
                for file in resolution_files:
                    df = pd.read_csv(file)
                    all_res_data.append(df)
                
                res_combined = pd.concat(all_res_data, ignore_index=True)
                
                # Group by resolution and calculate average
                for resolution in sorted(res_combined['resolution'].unique()):
                    res_data = res_combined[res_combined['resolution'] == resolution]
                    avg_time = res_data['avg_time_per_eval'].mean()
                    total_evals = res_data['evaluation_count'].sum()
                    
                    # Determine difficulty emoji based on average time
                    if avg_time < 0.5:
                        difficulty = "🟢 Easy  "
                    elif avg_time < 1.0:
                        difficulty = "🟡 Medium"
                    else:
                        difficulty = "🔴 Hard  "
                    
                    print(f"   {difficulty} {resolution:<8}: {total_evals:>3} evals, {avg_time:.2f} min/eval average")
            
            print()
            
            # Work time analysis
            daily_files = glob.glob(os.path.join(analysis_dir, "*_daily_stats.csv"))
            if daily_files:
                all_daily_data = []
                for file in daily_files:
                    df = pd.read_csv(file)
                    all_daily_data.append(df)
                
                daily_combined = pd.concat(all_daily_data, ignore_index=True)
                
                total_work_time = daily_combined['total_work_minutes'].sum()
                total_work_days = len(daily_combined)
                avg_daily_work = daily_combined['total_work_minutes'].mean()
                max_daily_work = daily_combined['total_work_minutes'].max()
                
                print("📅 WORK TIME ANALYSIS:")
                print(f"   Total work time:     {total_work_time:.0f} minutes ({total_work_time/60:.1f} hours)")
                print(f"   Total work days:     {total_work_days}")
                if total_work_days > 0:
                    print(f"   Average daily work:  {avg_daily_work:.0f} minutes ({avg_daily_work/60:.1f} hours)")
                print(f"   Longest work day:    {max_daily_work:.0f} minutes ({max_daily_work/60:.1f} hours)")
                
                # Estimate completion rate
                if total_work_time > 0:
                    evals_per_hour = (len(valid_times) / (total_work_time / 60))
                    print(f"   Evaluation rate:     {evals_per_hour:.1f} evaluations per hour")
            
            print()
            print(f"📁 Detailed analysis files saved in: {analysis_dir}/")
            print("📊 View visualizations: *.png files in the analysis folder")
            print(f"📋 Full report: {summary_file}")
            
        else:
            print(f"❌ No detailed data found in {analysis_dir}. Please run: python analysis/analyze_evaluation_times.py --dataset {args.dataset}")
    
    else:
        print(f"❌ No summary report found. Please run: python analysis/generate_summary_report.py --dataset {args.dataset}")

if __name__ == "__main__":
    display_quick_stats()