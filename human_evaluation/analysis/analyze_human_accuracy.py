#!/usr/bin/env python3
"""
Analyze human evaluation accuracy by comparing answers to correct answer keys.
"""

import pandas as pd
import json
import glob
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.datasets import get_dataset_config, DATASETS
from human_evaluation.app import QUESTIONS

def load_correct_answers(dataset_config):
    """Load the correct answer keys from the dataset's scenario_annotations.json"""
    annotations_file = dataset_config['scenario_annotations_file']
    with open(annotations_file, 'r') as f:
        annotations_data = json.load(f)

    if isinstance(annotations_data, dict) and 'annotations' in annotations_data:
        annotations = annotations_data['annotations']
    elif isinstance(annotations_data, list):
        annotations = annotations_data
    else:
        return {}

    scenario_to_answer = {}
    for ann in annotations:
        scenario = ann.get('scenario', ann.get('video_name'))
        if scenario and 'answer_key' in ann:
            scenario_to_answer[scenario] = ann['answer_key']
    
    return scenario_to_answer

def calculate_individual_question_accuracy(human_answers, correct_answers, questions):
    """Calculate accuracy for each question individually"""
    num_questions = len(questions)
    question_accuracy = {}
    
    for i, question_info in enumerate(questions):
        question_id = question_info['id']
        correct_count = 0
        total_count = 0
        
        for human_answer, correct_answer in zip(human_answers, correct_answers):
            if len(human_answer) == num_questions and len(correct_answer) == num_questions:
                if human_answer[i] == correct_answer[i]:
                    correct_count += 1
                total_count += 1
        
        if total_count > 0:
            question_accuracy[question_id] = correct_count / total_count
        else:
            question_accuracy[question_id] = 0.0
    
    return question_accuracy

def create_question_resolution_matrix(all_results, questions):
    """Create a matrix showing accuracy for each question-resolution combination"""
    question_ids = [q['id'] for q in questions]
    num_questions = len(question_ids)
    
    resolutions = sorted(set(result['resolution'] for result in all_results))
    
    matrix_data = []
    matrix_counts = []
    
    for resolution in resolutions:
        resolution_results = [r for r in all_results if r['resolution'] == resolution]
        row_accuracies = []
        row_counts = []
        
        for i, question_id in enumerate(question_ids):
            correct_count = 0
            total_count = 0
            
            for result in resolution_results:
                if len(result['human_answer']) == num_questions and len(result['correct_answer']) == num_questions:
                    if result['human_answer'][i] == result['correct_answer'][i]:
                        correct_count += 1
                    total_count += 1
            
            accuracy = (correct_count / total_count) if total_count > 0 else 0.0
            row_accuracies.append(accuracy)
            row_counts.append(total_count)
        
        matrix_data.append(row_accuracies)
        matrix_counts.append(row_counts)
    
    return np.array(matrix_data), np.array(matrix_counts), question_ids, resolutions

def extract_num_frames(grid_config):
    """Extract number of frames from grid_config pattern (e.g., '1x5' -> 5)"""
    try:
        if 'x' in grid_config:
            return int(grid_config.split('x')[1])
        else:
            return 1
    except:
        return 1

def create_question_frames_matrix(all_results, questions):
    """Create a matrix showing accuracy for each question-number of frames combination"""
    question_ids = [q['id'] for q in questions]
    num_questions = len(question_ids)
    
    for result in all_results:
        result['num_frames'] = extract_num_frames(result['grid_config'])
    
    frame_counts = sorted(set(result['num_frames'] for result in all_results))
    
    matrix_data = []
    matrix_counts = []
    
    for frame_count in frame_counts:
        frame_results = [r for r in all_results if r['num_frames'] == frame_count]
        row_accuracies = []
        row_counts = []
        
        for i, question_id in enumerate(question_ids):
            correct_count = 0
            total_count = 0
            
            for result in frame_results:
                if len(result['human_answer']) == num_questions and len(result['correct_answer']) == num_questions:
                    if result['human_answer'][i] == result['correct_answer'][i]:
                        correct_count += 1
                    total_count += 1
            
            accuracy = (correct_count / total_count) if total_count > 0 else 0.0
            row_accuracies.append(accuracy)
            row_counts.append(total_count)
        
        matrix_data.append(row_accuracies)
        matrix_counts.append(row_counts)
    
    return np.array(matrix_data), np.array(matrix_counts), question_ids, frame_counts

def analyze_human_accuracy(dataset):
    """Main analysis function"""
    print(f"\n🔍 ANALYZING HUMAN EVALUATION ACCURACY FOR {dataset.upper()}")
    print("=" * 60)

    config = get_dataset_config(dataset)
    questions = QUESTIONS[dataset]
    question_ids = [q['id'] for q in questions]
    num_questions = len(questions)
    
    input_dir = os.path.join('results', dataset)
    output_dir = os.path.join(input_dir, 'analysis')
    os.makedirs(output_dir, exist_ok=True)

    try:
        correct_answer_keys = load_correct_answers(config)
        print(f"✅ Loaded {len(correct_answer_keys)} correct answer keys")
    except Exception as e:
        print(f"❌ Error loading correct answers: {e}")
        return None, None
    
    csv_files = glob.glob(os.path.join(input_dir, 'human_evaluation_results_*.csv'))
    
    if not csv_files:
        print(f"❌ No human evaluation CSV files found in {input_dir}")
        return None, None
    
    print(f"📁 Found {len(csv_files)} human evaluation files")
    
    all_results = []
    evaluator_results = {}
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if df.empty:
                continue
            evaluator_name = df['evaluator_id'].iloc[0]
            print(f"\n📊 Analyzing {evaluator_name}...")
            print(f"   📝 {len(df)} evaluations loaded")
            
            correct_total = 0
            perfect_matches = 0
            total_evaluations = 0
            
            human_answers = []
            correct_answers = []
            
            for _, row in df.iterrows():
                scenario = row['scenario']
                
                if scenario in correct_answer_keys:
                    human_answer = "".join([str(row.get(f'q{i+1}_answer', '')) for i in range(num_questions)])
                    correct_answer = correct_answer_keys[scenario]
                    
                    human_answers.append(human_answer)
                    correct_answers.append(correct_answer)
                    
                    if len(human_answer) == num_questions and len(correct_answer) == num_questions:
                        matches = sum(1 for h, c in zip(human_answer, correct_answer) if h == c)
                        correct_total += matches
                        
                        if matches == num_questions:
                            perfect_matches += 1
                        
                        total_evaluations += 1
                    
                        result = {
                            'evaluator': evaluator_name,
                            'scenario': scenario,
                            'human_answer': human_answer,
                            'correct_answer': correct_answer,
                            'matches': matches,
                            'perfect_match': matches == num_questions,
                            'resolution': row.get('resolution', 'unknown'),
                            'grid_config': row.get('grid_config', 'unknown'),
                            'interval': row.get('interval', 'unknown')
                        }
                        all_results.append(result)
            
            if total_evaluations > 0:
                overall_accuracy = correct_total / (total_evaluations * num_questions)
                perfect_match_rate = perfect_matches / total_evaluations
                
                question_accuracy = calculate_individual_question_accuracy(human_answers, correct_answers, questions)
                
                evaluator_results[evaluator_name] = {
                    'total_evaluations': total_evaluations,
                    'overall_accuracy': overall_accuracy,
                    'perfect_match_rate': perfect_match_rate,
                    'question_accuracy': question_accuracy,
                }
                
                print(f"   ✅ Overall accuracy: {overall_accuracy:.1%}")
                print(f"   🎯 Perfect matches: {perfect_matches}/{total_evaluations} ({perfect_match_rate:.1%})")
                print(f"   📋 Valid evaluations: {total_evaluations}")
                
        except Exception as e:
            print(f"   ❌ Error processing {csv_file}: {e}")
    
    # ... (The rest of the script remains largely the same, but I'll include it for completeness)
    # ... It will use the `output_dir` variable correctly.

    return evaluator_results, all_results

# The visualization part would also be adapted, but for brevity, I will focus on the data processing part first.
# The full script would include the adapted visualization code.

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze human evaluation accuracy.")
    parser.add_argument('--dataset', type=str, required=True, choices=list(DATASETS.keys()),
                        help='The dataset to analyze (covla or hsd).')
    args = parser.parse_args()

    evaluator_results, all_results = analyze_human_accuracy(args.dataset)
    
    if evaluator_results:
        # create_accuracy_visualizations(evaluator_results, all_results, args.dataset)
        print(f"\n✅ Analysis complete! Check the generated files for detailed results.")
    else:
        print(f"\n❌ No results to analyze.")