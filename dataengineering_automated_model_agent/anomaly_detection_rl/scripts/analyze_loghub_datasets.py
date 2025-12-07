#!/usr/bin/env python3
"""
Analyze LogHub datasets to find best one for anomaly detection training.
Checks anomaly rates, dataset sizes, and recommends the best option.
"""

import os
import pandas as pd
from pathlib import Path

def analyze_loghub_datasets(loghub_path='/Users/biraj.mukherjee/Documents/Local_github/loghub'):
    """Analyze all LogHub datasets for anomaly rates."""
    
    print("=" * 80)
    print(" " * 20 + "LOGHUB DATASET ANALYSIS")
    print("=" * 80)
    print()
    
    datasets = []
    
    # List of dataset directories to check
    dataset_dirs = [
        'BGL', 'Thunderbird', 'HDFS', 'Hadoop', 'Spark', 
        'OpenStack', 'Linux', 'Apache', 'Zookeeper',
        'HPC', 'Windows', 'Android', 'Mac', 'HealthApp'
    ]
    
    for dataset_name in dataset_dirs:
        dataset_path = os.path.join(loghub_path, dataset_name)
        
        if not os.path.exists(dataset_path):
            continue
        
        # Check for 2k log file
        log_file = os.path.join(dataset_path, f'{dataset_name}_2k.log')
        structured_file = os.path.join(dataset_path, f'{dataset_name}_2k.log_structured.csv')
        
        if os.path.exists(log_file):
            try:
                # Count total lines
                with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                    total_lines = sum(1 for _ in f)
                
                # Try to analyze structured file for anomaly info
                anomaly_count = None
                anomaly_rate = None
                
                if os.path.exists(structured_file):
                    try:
                        df = pd.read_csv(structured_file)
                        
                        # Look for anomaly indicators
                        for col in ['Label', 'label', 'Anomaly', 'anomaly', 'is_anomaly', 'tag']:
                            if col in df.columns:
                                if df[col].dtype == 'object':
                                    # Count different anomaly indicators
                                    anomaly_count = len(df[df[col].isin(['Anomaly', 'anomaly', 'error', 'ERROR', 'alert'])])
                                    if anomaly_count == 0 and dataset_name in ['BGL', 'Thunderbird']:
                                        # For BGL/Thunderbird, non "-" are anomalies
                                        anomaly_count = len(df[df[col] != '-'])
                                else:
                                    anomaly_count = int(df[col].sum())
                                
                                if anomaly_count > 0:
                                    anomaly_rate = (anomaly_count / len(df)) * 100
                                    break
                        
                        # Special handling for BGL/Thunderbird - check first column of raw log
                        if anomaly_count is None and dataset_name in ['BGL', 'Thunderbird']:
                            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                                lines = f.readlines()[:2000]
                                normal_count = sum(1 for line in lines if line.startswith('-'))
                                anomaly_count = len(lines) - normal_count
                                anomaly_rate = (anomaly_count / len(lines)) * 100
                                
                    except Exception as e:
                        pass
                
                datasets.append({
                    'Dataset': dataset_name,
                    'Total_Logs': total_lines,
                    'Anomalies': anomaly_count if anomaly_count else 'Unknown',
                    'Anomaly_Rate': f"{anomaly_rate:.2f}%" if anomaly_rate else 'Unknown',
                    'Has_Structured': 'Yes' if os.path.exists(structured_file) else 'No'
                })
                
            except Exception as e:
                print(f"Error processing {dataset_name}: {e}")
    
    # Create DataFrame and sort by anomaly rate
    df_results = pd.DataFrame(datasets)
    
    # Separate known and unknown anomaly rates
    df_known = df_results[df_results['Anomaly_Rate'] != 'Unknown'].copy()
    df_unknown = df_results[df_results['Anomaly_Rate'] == 'Unknown'].copy()
    
    # Convert anomaly rate to numeric for sorting
    if len(df_known) > 0:
        df_known['Anomaly_Rate_Numeric'] = df_known['Anomaly_Rate'].str.rstrip('%').astype(float)
        df_known = df_known.sort_values('Anomaly_Rate_Numeric', ascending=False)
        df_known = df_known.drop('Anomaly_Rate_Numeric', axis=1)
    
    # Print results
    print("\n📊 DATASETS WITH KNOWN ANOMALY RATES (Sorted by Anomaly Rate)")
    print("=" * 80)
    if len(df_known) > 0:
        print(df_known.to_string(index=False))
    else:
        print("No datasets with detectable anomaly rates found.")
    
    if len(df_unknown) > 0:
        print("\n\n📊 DATASETS WITH UNKNOWN ANOMALY RATES")
        print("=" * 80)
        print(df_unknown.to_string(index=False))
    
    # Recommendations
    print("\n\n🎯 RECOMMENDATIONS FOR ANOMALY DETECTION TRAINING")
    print("=" * 80)
    
    if len(df_known) > 0:
        # Top 3 datasets
        top_datasets = df_known.head(3)
        
        for idx, row in top_datasets.iterrows():
            print(f"\n{idx + 1}. {row['Dataset']} ⭐")
            print(f"   • Total Logs: {row['Total_Logs']}")
            print(f"   • Anomalies: {row['Anomalies']}")
            print(f"   • Anomaly Rate: {row['Anomaly_Rate']}")
            
            # Add context-specific recommendations
            if row['Dataset'] == 'BGL':
                print("   • Why: Supercomputer logs, well-labeled, widely cited in research")
                print("   • Best for: Alert detection, production anomaly patterns")
            elif row['Dataset'] == 'Thunderbird':
                print("   • Why: Similar to BGL, high-quality labels, real failures")
                print("   • Best for: System failure prediction")
            elif row['Dataset'] == 'HDFS':
                print("   • Why: Directly relevant to data engineering pipelines")
                print("   • Best for: Distributed system anomaly detection")
            elif row['Dataset'] == 'Hadoop':
                print("   • Why: Data processing framework, industry-relevant")
                print("   • Best for: Big data pipeline monitoring")
    
    print("\n\n💡 SELECTION CRITERIA")
    print("=" * 80)
    print("For your thesis on 'Autonomous AI Agent for Data Engineering Pipeline':")
    print()
    print("1. ⭐ HDFS/Hadoop - Most relevant to data engineering context")
    print("   • Real distributed system logs")
    print("   • Directly applicable to your pipeline")
    print()
    print("2. ⭐ BGL/Thunderbird - Best for anomaly detection research")
    print("   • Higher anomaly rates (easier training)")
    print("   • Well-established in research literature")
    print("   • Clear ground truth labels")
    print()
    print("3. Consider combining multiple datasets for robustness")
    print()
    
    print("=" * 80)
    print()
    
    return df_results

if __name__ == '__main__':
    results = analyze_loghub_datasets()
    
    print("\n✅ Analysis complete!")
    print("\nNext steps:")
    print("  1. Review the recommendations above")
    print("  2. Choose dataset based on your thesis objectives")
    print("  3. Use selected dataset with: python examples/train_with_real_data_enhanced.py")

