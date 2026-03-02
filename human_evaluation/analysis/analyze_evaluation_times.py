#!/usr/bin/env python3
"""
Analyze evaluation time statistics from human evaluation CSV files.

This script processes the CSV files containing human evaluation results
and generates statistics about the time spent on evaluations, including:
- Average time per scene
- Daily work time (excluding breaks)
- Time distribution across resolution levels
- Session analysis (identifying breaks)
- Overall statistics per evaluator

Usage:
    python analysis/analyze_evaluation_times.py --dataset covla
    python analysis/analyze_evaluation_times.py --dataset hsd

Output:
    - Console output with summary statistics
    - CSV files with detailed time analysis per evaluator
    - Plots showing time distributions and daily work patterns
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import seaborn as sns
import argparse
import glob
import re
from config.datasets import DATASETS


# Constants
MAX_BREAK_MINUTES = 15  # Consider gaps longer than this as breaks
MIN_SESSION_MINUTES = 5  # Minimum session duration to be counted
MAX_EVAL_TIME_MINUTES = 10  # Maximum reasonable time for a single evaluation

def load_evaluation_data(csv_file):
    """Load evaluation data from CSV file into a pandas DataFrame."""
    print(f"Loading data from {csv_file}...")
    
    # Read CSV file
    df = pd.read_csv(csv_file)
    
    # Use evaluator_id from the data
    evaluator_name = df['evaluator_id'].iloc[0]
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Add evaluator column
    df['evaluator'] = evaluator_name
    
    # Calculate time differences between consecutive evaluations
    df['time_diff'] = df['timestamp'].diff().dt.total_seconds() / 60  # in minutes
    
    # Mark breaks (time differences > MAX_BREAK_MINUTES)
    df['is_break'] = df['time_diff'] > MAX_BREAK_MINUTES
    
    # Create a column for actual evaluation time (excluding breaks and outliers)
    df['eval_time'] = df['time_diff'].copy()
    df.loc[df['is_break'], 'eval_time'] = np.nan  # Remove breaks
    df.loc[df['eval_time'] > MAX_EVAL_TIME_MINUTES, 'eval_time'] = np.nan  # Remove outliers
    
    # Add date column for daily analysis
    df['date'] = df['timestamp'].dt.date
    
    # Add time of day column
    df['time_of_day'] = df['timestamp'].dt.time
    
    # Add day of week column
    df['day_of_week'] = df['timestamp'].dt.day_name()
    
    # Add session ID column (will be filled later)
    df['session_id'] = None
    
    return df

def identify_sessions(df, max_break_minutes=MAX_BREAK_MINUTES):
    """Identify evaluation sessions based on time gaps."""
    if df.empty:
        return df
        
    # Initialize session ID
    session_id = 0
    
    # First row is always the start of a session
    df.loc[0, 'session_id'] = session_id
    
    # Iterate through rows to identify session breaks
    for i in range(1, len(df)):
        # If time difference is greater than max_break_minutes, it's a new session
        if df.iloc[i]['time_diff'] > max_break_minutes:
            session_id += 1
        
        df.loc[df.index[i], 'session_id'] = session_id
    
    return df

def calculate_session_statistics(df):
    """Calculate statistics for each evaluation session."""
    if df.empty or 'session_id' not in df.columns:
        return pd.DataFrame()
        
    session_stats = []
    
    for session_id, session_df in df.groupby('session_id'):
        # Skip sessions with only one evaluation
        if len(session_df) < 2:
            continue
        
        # Calculate session duration
        session_start = session_df['timestamp'].min()
        session_end = session_df['timestamp'].max()
        session_duration = (session_end - session_start).total_seconds() / 60  # in minutes
        
        # Skip very short sessions (likely errors or tests)
        if session_duration < MIN_SESSION_MINUTES:
            continue
        
        # Calculate average time per evaluation in this session (excluding breaks)
        valid_eval_times = session_df['eval_time'].dropna()
        avg_time_per_eval = valid_eval_times.mean() if len(valid_eval_times) > 0 else np.nan
        
        # Count evaluations in this session
        eval_count = len(session_df)
        
        # Get resolution levels in this session
        resolutions = session_df['resolution'].unique()
        
        session_stats.append({
            'session_id': session_id,
            'evaluator': session_df['evaluator'].iloc[0],
            'date': session_df['date'].iloc[0],
            'day_of_week': session_df['day_of_week'].iloc[0],
            'start_time': session_start,
            'end_time': session_end,
            'duration_minutes': session_duration,
            'evaluation_count': eval_count,
            'avg_time_per_eval': avg_time_per_eval,
            'resolutions': ','.join(map(str, resolutions))
        })
    
    return pd.DataFrame(session_stats)

def calculate_daily_statistics(df):
    """Calculate daily work statistics."""
    if df.empty or 'date' not in df.columns:
        return pd.DataFrame()
        
    daily_stats = []
    
    for date, day_df in df.groupby('date'):
        # Get all sessions for this day
        sessions = day_df.groupby('session_id')
        
        # Calculate total work time (sum of session durations)
        total_work_time = 0
        session_count = 0
        eval_count = 0
        
        for session_id, session_df in sessions:
            # Skip sessions with only one evaluation
            if len(session_df) < 2:
                continue
                
            session_start = session_df['timestamp'].min()
            session_end = session_df['timestamp'].max()
            session_duration = (session_end - session_start).total_seconds() / 60  # in minutes
            
            # Skip very short sessions
            if session_duration < MIN_SESSION_MINUTES:
                continue
                
            total_work_time += session_duration
            session_count += 1
            eval_count += len(session_df)
        
        # Skip days with no valid sessions
        if session_count == 0:
            continue
        
        # Calculate average time per evaluation for this day (excluding breaks)
        valid_eval_times = day_df['eval_time'].dropna()
        avg_time_per_eval = valid_eval_times.mean() if len(valid_eval_times) > 0 else np.nan
        
        # Get day of week
        day_of_week = day_df['day_of_week'].iloc[0]
        
        # Get evaluator
        evaluator = day_df['evaluator'].iloc[0]
        
        daily_stats.append({
            'date': date,
            'day_of_week': day_of_week,
            'evaluator': evaluator,
            'total_work_minutes': total_work_time,
            'session_count': session_count,
            'evaluation_count': eval_count,
            'avg_time_per_eval': avg_time_per_eval
        })
    
    return pd.DataFrame(daily_stats)

def calculate_resolution_statistics(df):
    """Calculate statistics for each resolution level."""
    if df.empty or 'resolution' not in df.columns:
        return pd.DataFrame()
        
    resolution_stats = []
    
    for resolution, res_df in df.groupby('resolution'):
        # Calculate statistics using only valid evaluation times (excluding breaks)
        valid_eval_times = res_df['eval_time'].dropna()
        
        if len(valid_eval_times) > 0:
            avg_time = valid_eval_times.mean()
            median_time = valid_eval_times.median()
            std_time = valid_eval_times.std()
        else:
            avg_time = median_time = std_time = np.nan
        
        # Count evaluations
        eval_count = len(res_df)
        
        # Get evaluator
        evaluator = res_df['evaluator'].iloc[0]
        
        resolution_stats.append({
            'resolution': resolution,
            'evaluator': evaluator,
            'evaluation_count': eval_count,
            'avg_time_per_eval': avg_time,
            'median_time_per_eval': median_time,
            'std_time_per_eval': std_time,
            'valid_time_count': len(valid_eval_times)
        })
    
    return pd.DataFrame(resolution_stats)

def generate_plots(df, session_df, daily_df, resolution_df, evaluator_name, output_dir):
    """Generate plots for the evaluation time analysis."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up the style
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 12})
    
    # 1. Time per evaluation distribution (excluding breaks)
    plt.figure(figsize=(12, 6))
    valid_times = df['eval_time'].dropna()
    if len(valid_times) > 0:
        sns.histplot(valid_times, bins=30, kde=True)
        plt.title(f'Distribution of Time per Evaluation (Excluding Breaks) - {evaluator_name}')
        plt.xlabel('Time (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(valid_times.mean(), color='r', linestyle='--',
                    label=f'Mean: {valid_times.mean():.2f} min')
        plt.axvline(valid_times.median(), color='g', linestyle='--',
                    label=f'Median: {valid_times.median():.2f} min')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'No valid evaluation times found',
                ha='center', va='center', transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{evaluator_name}_time_distribution.png'))
    plt.close()
    
    # 2. Raw time differences (including breaks) for comparison
    plt.figure(figsize=(12, 6))
    raw_times = df['time_diff'].dropna()
    if len(raw_times) > 0:
        # Use log scale for better visualization of extreme values
        sns.histplot(raw_times, bins=50, kde=True)
        plt.title(f'Raw Time Differences (Including Breaks) - {evaluator_name}')
        plt.xlabel('Time (minutes)')
        plt.ylabel('Frequency')
        plt.yscale('log')
        plt.axvline(MAX_BREAK_MINUTES, color='r', linestyle='--',
                    label=f'Break threshold: {MAX_BREAK_MINUTES} min')
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{evaluator_name}_raw_time_distribution.png'))
    plt.close()
    
    # 3. Daily work time
    if not daily_df.empty:
        plt.figure(figsize=(14, 7))
        daily_df_sorted = daily_df.sort_values('date')
        plt.bar(daily_df_sorted['date'], daily_df_sorted['total_work_minutes'])
        plt.title(f'Daily Work Time - {evaluator_name}')
        plt.xlabel('Date')
        plt.ylabel('Work Time (minutes)')
        plt.xticks(rotation=45)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{evaluator_name}_daily_work_time.png'))
        plt.close()
    
    # 4. Time of day heatmap
    if not df.empty:
        plt.figure(figsize=(14, 7))
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['time_bin'] = df['hour'] + df['minute'] / 60
        
        # Create a pivot table for the heatmap
        pivot_data = pd.crosstab(df['date'], df['hour'], values=df['time_diff'], aggfunc='count')
        
        # Plot heatmap
        sns.heatmap(pivot_data, cmap='YlOrRd', cbar_kws={'label': 'Evaluation Count'})
        plt.title(f'Evaluation Time Heatmap - {evaluator_name}')
        plt.xlabel('Hour of Day')
        plt.ylabel('Date')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{evaluator_name}_time_heatmap.png'))
        plt.close()
    
    # 5. Resolution level comparison
    if not resolution_df.empty:
        plt.figure(figsize=(12, 6))
        resolution_df_sorted = resolution_df.sort_values('resolution')
        valid_res_df = resolution_df_sorted.dropna(subset=['avg_time_per_eval'])
        if len(valid_res_df) > 0:
            sns.barplot(x='resolution', y='avg_time_per_eval', data=valid_res_df)
            plt.title(f'Average Time per Evaluation by Resolution (Excluding Breaks) - {evaluator_name}')
            plt.xlabel('Resolution')
            plt.ylabel('Average Time (minutes)')
            plt.xticks(rotation=45)
        else:
            plt.text(0.5, 0.5, 'No valid resolution data found',
                    ha='center', va='center', transform=plt.gca().transAxes)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{evaluator_name}_resolution_comparison.png'))
        plt.close()
    
    # 6. Session duration distribution
    if not session_df.empty:
        plt.figure(figsize=(12, 6))
        sns.histplot(session_df['duration_minutes'], bins=20, kde=True)
        plt.title(f'Distribution of Session Durations - {evaluator_name}')
        plt.xlabel('Session Duration (minutes)')
        plt.ylabel('Frequency')
        plt.axvline(session_df['duration_minutes'].mean(), color='r', linestyle='--',
                    label=f'Mean: {session_df["duration_minutes"].mean():.2f} min')
        plt.axvline(session_df['duration_minutes'].median(), color='g', linestyle='--',
                    label=f'Median: {session_df["duration_minutes"].median():.2f} min')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{evaluator_name}_session_duration.png'))
        plt.close()

def print_summary_statistics(df, session_df, daily_df, resolution_df, evaluator_name):
    """Print summary statistics to the console."""
    print("\n" + "="*80)
    print(f"EVALUATION TIME STATISTICS FOR {evaluator_name}")
    print("="*80)
    
    # Calculate valid evaluation times (excluding breaks)
    valid_eval_times = df['eval_time'].dropna()
    total_breaks = df['is_break'].sum()
    
    # Overall statistics
    print("\nOVERALL STATISTICS:")
    print(f"Total evaluations: {len(df)}")
    if not daily_df.empty:
        print(f"Total days worked: {len(daily_df)}")
        print(f"Total work time: {daily_df['total_work_minutes'].sum():.2f} minutes ({daily_df['total_work_minutes'].sum()/60:.2f} hours)")
    if not session_df.empty:
        print(f"Total sessions: {len(session_df)}")
    print(f"Total breaks detected: {total_breaks}")
    if len(df) > 0:
        print(f"Valid evaluation times: {len(valid_eval_times)} out of {len(df)} ({len(valid_eval_times)/len(df)*100:.1f}%)")
    
    if len(valid_eval_times) > 0:
        print(f"Average time per evaluation (excluding breaks): {valid_eval_times.mean():.2f} minutes")
        print(f"Median time per evaluation (excluding breaks): {valid_eval_times.median():.2f} minutes")
        print(f"Standard deviation: {valid_eval_times.std():.2f} minutes")
        print(f"Min time: {valid_eval_times.min():.2f} minutes")
        print(f"Max time: {valid_eval_times.max():.2f} minutes")
    else:
        print("No valid evaluation times found (all times were breaks or outliers)")
    
    # Daily statistics
    if not daily_df.empty:
        print("\nDAILY STATISTICS:")
        print(f"Average daily work time: {daily_df['total_work_minutes'].mean():.2f} minutes")
        print(f"Maximum daily work time: {daily_df['total_work_minutes'].max():.2f} minutes")
        print(f"Average evaluations per day: {daily_df['evaluation_count'].mean():.2f}")
        print(f"Average sessions per day: {daily_df['session_count'].mean():.2f}")
    
    # Session statistics
    if not session_df.empty:
        print("\nSESSION STATISTICS:")
        print(f"Average session duration: {session_df['duration_minutes'].mean():.2f} minutes")
        print(f"Median session duration: {session_df['duration_minutes'].median():.2f} minutes")
        print(f"Average evaluations per session: {session_df['evaluation_count'].mean():.2f}")
    
    # Resolution statistics
    if not resolution_df.empty:
        print("\nRESOLUTION STATISTICS (excluding breaks):")
        for _, row in resolution_df.iterrows():
            print(f"Resolution {row['resolution']}:")
            print(f"  Total evaluations: {row['evaluation_count']}")
            print(f"  Valid times: {row['valid_time_count']}")
            if not pd.isna(row['avg_time_per_eval']):
                print(f"  Average time: {row['avg_time_per_eval']:.2f} minutes")
                print(f"  Median time: {row['median_time_per_eval']:.2f} minutes")
            else:
                print(f"  No valid evaluation times found")
    
    # Day of week statistics
    if not daily_df.empty:
        print("\nDAY OF WEEK STATISTICS:")
        day_stats = daily_df.groupby('day_of_week').agg({
            'total_work_minutes': ['mean', 'sum', 'count'],
            'evaluation_count': 'mean'
        }).round(2)
        print(day_stats)
    
    print("\n" + "="*80)

def main():
    """Main function to analyze evaluation time statistics."""
    parser = argparse.ArgumentParser(description="Analyze human evaluation time statistics.")
    parser.add_argument('--dataset', type=str, required=True, choices=list(DATASETS.keys()),
                        help='The dataset to analyze (covla or hsd).')
    args = parser.parse_args()

    input_dir = os.path.join('results', args.dataset)
    output_dir = os.path.join(input_dir, 'analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all evaluation CSV files for the specified dataset
    csv_files = glob.glob(os.path.join(input_dir, 'human_evaluation_results_*.csv'))
    
    if not csv_files:
        print(f"No evaluation CSV files found in {input_dir}!")
        return
    
    print(f"Analysis parameters:")
    print(f"- Dataset: {args.dataset}")
    print(f"- Break threshold: {MAX_BREAK_MINUTES} minutes")
    print(f"- Maximum evaluation time: {MAX_EVAL_TIME_MINUTES} minutes")
    print(f"- Minimum session duration: {MIN_SESSION_MINUTES} minutes")
    print()
    
    all_dfs = []
    for csv_file in csv_files:
        df = load_evaluation_data(csv_file)
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        print("No data to analyze.")
        return

    # Process each evaluator's data
    for df in all_dfs:
        evaluator_name = df['evaluator'].iloc[0]
        
        # Identify sessions
        df = identify_sessions(df)
        
        # Calculate statistics
        session_df = calculate_session_statistics(df)
        daily_df = calculate_daily_statistics(df)
        resolution_df = calculate_resolution_statistics(df)
        
        # Print summary statistics
        print_summary_statistics(df, session_df, daily_df, resolution_df, evaluator_name)
        
        # Generate plots
        generate_plots(df, session_df, daily_df, resolution_df, evaluator_name, output_dir)
        
        # Save detailed statistics to CSV
        evaluator_safe_name = re.sub(r'[^a-zA-Z0-9_-]', '', evaluator_name)
        session_df.to_csv(os.path.join(output_dir, f'{evaluator_safe_name}_session_stats.csv'), index=False)
        daily_df.to_csv(os.path.join(output_dir, f'{evaluator_safe_name}_daily_stats.csv'), index=False)
        resolution_df.to_csv(os.path.join(output_dir, f'{evaluator_safe_name}_resolution_stats.csv'), index=False)
        
        # Save detailed evaluation data with break analysis
        df.to_csv(os.path.join(output_dir, f'{evaluator_safe_name}_detailed_data.csv'), index=False)
        
        print(f"Analysis complete for {evaluator_name}. Results saved to {output_dir}/")

if __name__ == "__main__":
    main()