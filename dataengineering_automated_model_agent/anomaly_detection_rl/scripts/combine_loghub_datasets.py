#!/usr/bin/env python3
"""
Combine ALL LogHub Datasets for FFAD Training
==============================================

This script combines ALL 16 available LogHub datasets to create a
comprehensive training dataset for your thesis.

Datasets included:
- Android, Apache, BGL, Hadoop, HDFS, HealthApp, HPC, Linux
- Mac, OpenSSH, OpenStack, Proxifier, Spark, Thunderbird, Windows, Zookeeper

This provides maximum data diversity (32,000 logs) for excellent model generalization.

Author: Biraj Mukherjee
Date: November 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
from datetime import datetime, timedelta

def load_loghub_dataset(dataset_path: str, dataset_name: str, max_rows: int = None):
    """
    Load a single LogHub dataset and standardize columns.
    
    Args:
        dataset_path: Path to the dataset CSV file
        dataset_name: Name identifier for the dataset (e.g., 'BGL', 'HDFS')
        max_rows: Optional limit on number of rows to load
    
    Returns:
        DataFrame with standardized columns
    """
    print(f"\n📂 Loading {dataset_name} dataset...")
    
    try:
        df = pd.read_csv(dataset_path, nrows=max_rows)
        print(f"   ✓ Loaded {len(df)} rows from {dataset_name}")
        
        # Standardize columns
        standard_df = pd.DataFrame()
        
        # LineId (use index if not present)
        if 'LineId' in df.columns:
            standard_df['LineId'] = df['LineId'].values
        else:
            standard_df['LineId'] = list(range(len(df)))
        
        # Add source identifier (AFTER we have the length)
        standard_df['source_dataset'] = [dataset_name] * len(df)
        
        # Timestamp handling
        if 'Timestamp' in df.columns:
            # Try parsing as Unix timestamp first
            try:
                standard_df['timestamp'] = pd.to_datetime(df['Timestamp'], unit='s', errors='coerce')
                if standard_df['timestamp'].isna().all():
                    # Try parsing as string
                    standard_df['timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
            except:
                standard_df['timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        elif 'Time' in df.columns:
            standard_df['timestamp'] = pd.to_datetime(df['Time'], errors='coerce')
        elif 'Date' in df.columns and 'Time' in df.columns:
            # For BGL: combine Date and Time
            try:
                # Use unix_timestamp if available
                if 'unix_timestamp' in df.columns:
                    standard_df['timestamp'] = pd.to_datetime(df['unix_timestamp'].astype(int), unit='s')
                else:
                    standard_df['timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], errors='coerce')
            except:
                standard_df['timestamp'] = pd.to_datetime(df['Date'], errors='coerce')
        else:
            # Generate synthetic timestamps
            print(f"   ⚠️  No timestamp column found, generating synthetic timestamps")
            start_date = pd.Timestamp('2024-01-01')
            standard_df['timestamp'] = pd.date_range(start=start_date, periods=len(df), freq='5s')
        
        # Content (original log message)
        if 'Content' in df.columns:
            standard_df['Content'] = df['Content']
        else:
            standard_df['Content'] = ''
        
        # EventTemplate (parsed log template)
        if 'EventTemplate' in df.columns:
            standard_df['EventTemplate'] = df['EventTemplate']
        elif 'EventId' in df.columns:
            # Use EventId as template if template not available
            standard_df['EventTemplate'] = 'EventID_' + df['EventId'].astype(str)
        else:
            standard_df['EventTemplate'] = 'UNKNOWN'
        
        # EventId
        if 'EventId' in df.columns:
            standard_df['EventId'] = df['EventId']
        else:
            # Generate EventId from template
            standard_df['EventId'] = standard_df['EventTemplate'].astype('category').cat.codes
        
        # Label (anomaly label)
        if 'Label' in df.columns:
            # Standardize labels: Anomaly/- -> 1, Normal -> 0
            standard_df['Label'] = df['Label'].apply(
                lambda x: 1 if str(x).strip() in ['Anomaly', '-', '1'] else 0
            )
        else:
            # Use rare events as anomalies (heuristic)
            event_counts = standard_df['EventId'].value_counts()
            rare_threshold = event_counts.quantile(0.3)
            rare_events = event_counts[event_counts < rare_threshold].index
            standard_df['Label'] = standard_df['EventId'].isin(rare_events).astype(int)
            print(f"   ⚠️  No Label column, using rare events as anomalies (heuristic)")
        
        # Additional metadata columns (keep if present)
        metadata_cols = ['Level', 'Component', 'Node', 'Type']
        for col in metadata_cols:
            if col in df.columns:
                standard_df[col] = df[col]
        
        # Drop rows with invalid timestamps
        before_drop = len(standard_df)
        standard_df = standard_df[standard_df['timestamp'].notna()].copy()
        after_drop = len(standard_df)
        if before_drop != after_drop:
            print(f"   ⚠️  Dropped {before_drop - after_drop} rows with invalid timestamps")
        
        # Sort by timestamp
        standard_df = standard_df.sort_values('timestamp').reset_index(drop=True)
        
        # Print statistics
        anomaly_count = standard_df['Label'].sum()
        anomaly_pct = (anomaly_count / len(standard_df)) * 100
        print(f"   📊 {dataset_name} Stats:")
        print(f"      • Total logs: {len(standard_df)}")
        print(f"      • Anomalies: {anomaly_count} ({anomaly_pct:.2f}%)")
        print(f"      • Unique templates: {standard_df['EventTemplate'].nunique()}")
        print(f"      • Time range: {standard_df['timestamp'].min()} to {standard_df['timestamp'].max()}")
        
        return standard_df
        
    except Exception as e:
        print(f"   ❌ Error loading {dataset_name}: {e}")
        return None

def combine_datasets(datasets: list, align_timestamps: bool = True):
    """
    Combine multiple datasets into one.
    
    Args:
        datasets: List of DataFrames to combine
        align_timestamps: If True, adjust timestamps to be sequential
    
    Returns:
        Combined DataFrame
    """
    print("\n🔗 Combining datasets...")
    
    # Filter out None datasets
    datasets = [ds for ds in datasets if ds is not None and len(ds) > 0]
    
    if not datasets:
        raise ValueError("No valid datasets to combine!")
    
    # Concatenate all datasets
    combined = pd.concat(datasets, ignore_index=True)
    
    # Reassign LineId to be sequential
    combined['LineId'] = range(len(combined))
    
    # Optionally align timestamps to be sequential
    if align_timestamps:
        print("   🕐 Aligning timestamps to be sequential...")
        # Start from the earliest timestamp across all datasets
        start_time = combined['timestamp'].min()
        # Create sequential timestamps with 5-second intervals
        combined['timestamp'] = pd.date_range(
            start=start_time, 
            periods=len(combined), 
            freq='5s'
        )
    
    # Sort by source_dataset first, then timestamp to maintain dataset grouping
    combined = combined.sort_values(['source_dataset', 'timestamp']).reset_index(drop=True)
    
    print(f"\n✅ Combined Dataset Statistics:")
    print(f"   • Total logs: {len(combined)}")
    print(f"   • Total anomalies: {combined['Label'].sum()} ({combined['Label'].mean()*100:.2f}%)")
    print(f"   • Unique templates: {combined['EventTemplate'].nunique()}")
    print(f"   • Source datasets: {len(combined['source_dataset'].unique())}")
    print(f"   • Time range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
    
    return combined

def main():
    """Main function to combine ALL LogHub datasets."""
    
    print("=" * 80)
    print("🎓 COMPLETE LogHub Dataset Combiner - ALL 16 Datasets!")
    print("=" * 80)
    
    # Define base paths  
    base_path = Path(__file__).parent.parent / "Dataset"
    output_dir = base_path / "combined"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ALL 16 available LogHub datasets
    datasets_config = [
        {'name': 'Android', 'path': base_path / 'Android' / 'Android_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Apache', 'path': base_path / 'Apache' / 'Apache_2k.log_structured.csv', 'max_rows': None},
        {'name': 'BGL', 'path': base_path / 'BGL' / 'BGL_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Hadoop', 'path': base_path / 'Hadoop' / 'Hadoop_2k.log_structured.csv', 'max_rows': None},
        {'name': 'HDFS', 'path': base_path / 'HDFS' / 'HDFS_2k.log_structured.csv', 'max_rows': None},
        {'name': 'HealthApp', 'path': base_path / 'HealthApp' / 'HealthApp_2k.log_structured.csv', 'max_rows': None},
        {'name': 'HPC', 'path': base_path / 'HPC' / 'HPC_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Linux', 'path': base_path / 'Linux' / 'Linux_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Mac', 'path': base_path / 'Mac' / 'Mac_2k.log_structured.csv', 'max_rows': None},
        {'name': 'OpenSSH', 'path': base_path / 'OpenSSH' / 'OpenSSH_2k.log_structured.csv', 'max_rows': None},
        {'name': 'OpenStack', 'path': base_path / 'OpenStack' / 'OpenStack_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Proxifier', 'path': base_path / 'Proxifier' / 'Proxifier_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Spark', 'path': base_path / 'Spark' / 'Spark_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Thunderbird', 'path': base_path / 'Thunderbird' / 'Thunderbird_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Windows', 'path': base_path / 'Windows' / 'Windows_2k.log_structured.csv', 'max_rows': None},
        {'name': 'Zookeeper', 'path': base_path / 'Zookeeper' / 'Zookeeper_2k.log_structured.csv', 'max_rows': None},
    ]
    
    print(f"\n📋 Loading {len(datasets_config)} datasets...")
    
    # Load all datasets
    loaded_datasets = []
    failed_datasets = []
    
    for config in datasets_config:
        if config['path'].exists():
            df = load_loghub_dataset(
                str(config['path']),
                config['name'],
                config['max_rows']
            )
            if df is not None and len(df) > 0:
                loaded_datasets.append(df)
            else:
                failed_datasets.append(config['name'])
        else:
            print(f"\n⚠️  Dataset file not found: {config['path']}")
            failed_datasets.append(config['name'])
    
    # Print summary of loaded datasets
    print(f"\n📊 Loading Summary:")
    print(f"   ✓ Successfully loaded: {len(loaded_datasets)} datasets")
    if failed_datasets:
        print(f"   ✗ Failed to load: {len(failed_datasets)} datasets ({', '.join(failed_datasets)})")
    
    if not loaded_datasets:
        print("\n❌ No datasets loaded successfully!")
        sys.exit(1)
    
    # Combine datasets
    combined = combine_datasets(loaded_datasets, align_timestamps=True)
    
    # Save combined dataset
    output_path = output_dir / 'combined_loghub_all.csv'
    print(f"\n💾 Saving combined dataset to: {output_path}")
    combined.to_csv(output_path, index=False)
    print(f"   ✓ Saved {len(combined)} logs")
    
    # Also save a detailed summary
    summary_path = output_dir / 'dataset_summary_all.txt'
    with open(summary_path, 'w') as f:
        f.write("LogHub Combined Dataset Summary - ALL 16 Datasets\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Total Datasets: {len(loaded_datasets)}\n")
        f.write(f"Total Logs: {len(combined)}\n")
        f.write(f"Total Anomalies: {combined['Label'].sum()} ({combined['Label'].mean()*100:.2f}%)\n")
        f.write(f"Unique Templates: {combined['EventTemplate'].nunique()}\n")
        f.write(f"Time Range: {combined['timestamp'].min()} to {combined['timestamp'].max()}\n\n")
        
        f.write("Source Dataset Distribution:\n")
        f.write("-" * 60 + "\n")
        for dataset, count in combined['source_dataset'].value_counts().sort_index().items():
            pct = (count / len(combined)) * 100
            f.write(f"  • {dataset:<15}: {count:>6} logs ({pct:>5.2f}%)\n")
        
        f.write("\nAnomaly Distribution by Source:\n")
        f.write("-" * 60 + "\n")
        for dataset in sorted(combined['source_dataset'].unique()):
            subset = combined[combined['source_dataset'] == dataset]
            anom_count = subset['Label'].sum()
            anom_pct = (anom_count / len(subset)) * 100 if len(subset) > 0 else 0
            f.write(f"  • {dataset:<15}: {anom_count:>6}/{len(subset):>6} ({anom_pct:>5.2f}%)\n")
        
        f.write("\nTemplate Distribution:\n")
        f.write("-" * 60 + "\n")
        for dataset in sorted(combined['source_dataset'].unique()):
            subset = combined[combined['source_dataset'] == dataset]
            n_templates = subset['EventTemplate'].nunique()
            f.write(f"  • {dataset:<15}: {n_templates:>6} unique templates\n")
    
    print(f"   ✓ Saved summary to: {summary_path}")
    
    # Save backward-compatible version (for existing scripts)
    compat_path = output_dir / 'combined_loghub.csv'
    combined.to_csv(compat_path, index=False)
    print(f"   ✓ Saved backward-compatible version to: {compat_path}")
    
    print("\n" + "=" * 80)
    print("✅ Dataset combination complete!")
    print("=" * 80)
    print(f"\n📁 Output files:")
    print(f"   • All datasets combined: {output_path}")
    print(f"   • Backward compatible: {compat_path}")
    print(f"   • Detailed summary: {summary_path}")
    print(f"\n📊 Final Statistics:")
    print(f"   • Total datasets: {len(loaded_datasets)}")
    print(f"   • Total logs: {len(combined):,}")
    print(f"   • Total anomalies: {combined['Label'].sum():,}")
    print(f"   • Anomaly rate: {combined['Label'].mean()*100:.2f}%")
    print(f"   • Unique templates: {combined['EventTemplate'].nunique():,}")
    print("\n🚀 Next step: Train with combined dataset")
    print(f"   python examples/train_with_combined.py")
    
    return combined

if __name__ == '__main__':
    combined = main()
