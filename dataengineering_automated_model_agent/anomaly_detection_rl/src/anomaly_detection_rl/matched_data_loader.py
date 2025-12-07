"""
Matched Log-Metric Data Loader for AIOps Training

This module loads datasets with matched logs and metrics for complete
FFAD, RCA, and Remediation training.

Author: Biraj Mukherjee
Date: November 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def load_gaia_metrics(
    dataset_dir: Union[str, Path] = 'Dataset/metric_detection',
    categories: Optional[List[str]] = None,
    max_per_file: int = 5000,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Load GAIA metric datasets (real time-series metrics with anomaly labels).
    
    GAIA dataset contains 279 time-series metric files across 6 categories:
    - changepoint_data (35 files): Metrics with change points
    - concept_drift_data (3 files): Metrics with concept drift
    - linear_data (59 files): Linear trend metrics
    - low_signal-to-noise_ratio_data (50 files): Noisy metrics
    - partially_stationary_data (71 files): Partially stationary metrics
    - periodic_data (43 files): Periodic/seasonal metrics
    - staircase_data (18 files): Staircase pattern metrics
    
    Args:
        dataset_dir: Path to metric_detection folder
        categories: List of categories to load (None = all)
        max_per_file: Max data points per file
        verbose: Print progress
        
    Returns:
        DataFrame with columns: timestamp, value, is_anomaly, metric_id, category
    """
    dataset_path = Path(dataset_dir)
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
    
    # Define all categories
    all_categories = [
        'changepoint_data',
        'concept_drift_data',
        'linear_data',
        'low_signal-to-noise_ratio_data',
        'partially_stationary_data',
        'periodic_data',
        'staircase_data'
    ]
    
    categories_to_load = categories if categories else all_categories
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"📊 LOADING GAIA METRIC DATASETS")
        print(f"{'='*80}")
        print(f"Source: {dataset_path}")
        print(f"Categories: {len(categories_to_load)}")
        print(f"Max per file: {max_per_file}")
        print()
    
    all_metrics = []
    total_files = 0
    total_anomalies = 0
    
    for category in categories_to_load:
        category_path = dataset_path / category
        
        if not category_path.exists():
            if verbose:
                print(f"⚠️  Category not found: {category}")
            continue
        
        csv_files = list(category_path.glob('*.csv'))
        
        if verbose:
            print(f"📂 {category}: {len(csv_files)} files")
        
        for idx, csv_file in enumerate(csv_files):
            try:
                # Read CSV
                df = pd.read_csv(csv_file, nrows=max_per_file)
                
                # Standardize columns
                df = df.rename(columns={'label': 'is_anomaly'})
                
                # Convert timestamp from milliseconds to datetime
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                
                # Add metadata
                df['metric_id'] = f"{category}_{idx}"
                df['category'] = category.replace('_data', '')
                df['source_file'] = csv_file.name
                
                # Count anomalies
                anomalies_in_file = df['is_anomaly'].sum()
                total_anomalies += anomalies_in_file
                
                all_metrics.append(df)
                total_files += 1
                
                if verbose and (idx + 1) % 10 == 0:
                    print(f"   Loaded {idx + 1}/{len(csv_files)} files...")
                
            except Exception as e:
                if verbose:
                    print(f"   ❌ Error loading {csv_file.name}: {e}")
    
    if not all_metrics:
        raise ValueError("No metric files were successfully loaded")
    
    # Combine all metrics
    combined = pd.concat(all_metrics, ignore_index=True)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"✅ LOADING COMPLETE")
        print(f"{'='*80}")
        print(f"Files loaded: {total_files}")
        print(f"Total data points: {len(combined):,}")
        print(f"Total anomalies: {total_anomalies:,} ({total_anomalies/len(combined)*100:.2f}%)")
        print(f"Unique metrics: {combined['metric_id'].nunique()}")
        print(f"Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
        print(f"Categories: {', '.join(combined['category'].unique())}")
        print()
    
    return combined


def generate_synthetic_logs_from_metrics(
    metrics_df: pd.DataFrame,
    logs_per_metric_point: int = 1,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Generate synthetic log entries matched to metric timestamps.
    
    This creates logs that correspond to each metric data point,
    allowing multi-modal training with real metrics.
    
    Args:
        metrics_df: DataFrame from load_gaia_metrics()
        logs_per_metric_point: Number of log entries per metric point
        verbose: Print progress
        
    Returns:
        DataFrame with columns: timestamp, log_content, is_anomaly, metric_id
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"📝 GENERATING SYNTHETIC LOGS FROM METRICS")
        print(f"{'='*80}")
        print(f"Metrics: {len(metrics_df):,} data points")
        print(f"Logs per metric: {logs_per_metric_point}")
    
    # Log templates based on metric value and anomaly status
    normal_templates = [
        "System metric {metric_id} within normal range: {value:.2f}",
        "Metric {metric_id} nominal at {value:.2f}",
        "Normal operation: {metric_id}={value:.2f}",
        "Routine check: {metric_id} value {value:.2f}",
        "Status OK: {metric_id} reporting {value:.2f}"
    ]
    
    anomaly_templates = [
        "ALERT: Metric {metric_id} anomalous at {value:.2f}",
        "WARNING: {metric_id} exceeded threshold: {value:.2f}",
        "CRITICAL: Abnormal {metric_id} detected: {value:.2f}",
        "ERROR: {metric_id} shows anomaly: {value:.2f}",
        "ANOMALY DETECTED: {metric_id}={value:.2f}"
    ]
    
    logs = []
    
    for _, row in metrics_df.iterrows():
        templates = anomaly_templates if row['is_anomaly'] else normal_templates
        
        for i in range(logs_per_metric_point):
            template = np.random.choice(templates)
            log_content = template.format(
                metric_id=row['metric_id'],
                value=row['value']
            )
            
            # Add slight time offset for multiple logs per metric
            timestamp_offset = timedelta(seconds=i * 5)
            
            logs.append({
                'timestamp': row['timestamp'] + timestamp_offset,
                'log_content': log_content,
                'is_anomaly': row['is_anomaly'],
                'metric_id': row['metric_id'],
                'value': row['value'],
                'category': row['category']
            })
    
    logs_df = pd.DataFrame(logs)
    
    if verbose:
        print(f"✅ Generated {len(logs_df):,} log entries")
        print(f"   Anomalous logs: {logs_df['is_anomaly'].sum():,}")
        print(f"   Normal logs: {(~logs_df['is_anomaly'].astype(bool)).sum():,}")
        print()
    
    return logs_df


def create_matched_log_metric_dataset(
    metrics_df: pd.DataFrame,
    logs_df: pd.DataFrame,
    resample_freq: str = '5min',
    verbose: bool = True
) -> pd.DataFrame:
    """
    Create matched log-metric dataset with temporal alignment.
    
    Args:
        metrics_df: Metrics DataFrame
        logs_df: Logs DataFrame (generated or real)
        resample_freq: Resampling frequency for alignment
        verbose: Print progress
        
    Returns:
        DataFrame with matched logs and metrics per timestamp
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"🔗 CREATING MATCHED LOG-METRIC DATASET")
        print(f"{'='*80}")
    
    # Ensure timestamps are datetime
    metrics_df['timestamp'] = pd.to_datetime(metrics_df['timestamp'])
    logs_df['timestamp'] = pd.to_datetime(logs_df['timestamp'])
    
    # Group by metric_id and timestamp
    matched_data = []
    
    for metric_id in metrics_df['metric_id'].unique():
        metric_subset = metrics_df[metrics_df['metric_id'] == metric_id].copy()
        log_subset = logs_df[logs_df['metric_id'] == metric_id].copy()
        
        # Resample both to same frequency
        metric_subset = metric_subset.set_index('timestamp').resample(resample_freq).agg({
            'value': 'mean',
            'is_anomaly': 'max',  # If any point is anomaly, mark as anomaly
            'category': 'first'
        }).reset_index()
        
        log_subset = log_subset.set_index('timestamp').resample(resample_freq).agg({
            'log_content': lambda x: ' | '.join(x) if len(x) > 0 else '',
            'is_anomaly': 'max'
        }).reset_index()
        
        # Merge on timestamp
        merged = pd.merge(
            metric_subset,
            log_subset,
            on='timestamp',
            how='inner',
            suffixes=('_metric', '_log')
        )
        
        merged['metric_id'] = metric_id
        
        # Use max of both anomaly flags
        merged['is_anomaly'] = merged[['is_anomaly_metric', 'is_anomaly_log']].max(axis=1)
        merged = merged.drop(columns=['is_anomaly_metric', 'is_anomaly_log'])
        
        matched_data.append(merged)
    
    combined = pd.concat(matched_data, ignore_index=True)
    
    if verbose:
        print(f"✅ Matched dataset created")
        print(f"   Total samples: {len(combined):,}")
        print(f"   Anomalies: {combined['is_anomaly'].sum():,} ({combined['is_anomaly'].mean()*100:.2f}%)")
        print(f"   Time range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
        print(f"   Unique metrics: {combined['metric_id'].nunique()}")
        print()
    
    return combined


def extract_system_metrics_for_rca(
    matched_df: pd.DataFrame,
    num_synthetic_metrics: int = 5,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Extract and synthesize system metrics for RCA training.
    
    Creates standard system metrics (CPU, memory, disk, network, response_time)
    based on the real metric values from GAIA dataset.
    
    Args:
        matched_df: Matched log-metric DataFrame
        num_synthetic_metrics: Number of synthetic metrics to create
        verbose: Print progress
        
    Returns:
        DataFrame with system metrics columns added
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"🔧 EXTRACTING SYSTEM METRICS FOR RCA")
        print(f"{'='*80}")
    
    df = matched_df.copy()
    
    # Normalize the value column
    value_normalized = (df['value'] - df['value'].mean()) / (df['value'].std() + 1e-8)
    
    # Create correlated system metrics
    metric_names = ['cpu_usage', 'memory_usage', 'disk_io', 'network_throughput', 'response_time']
    
    for i, metric_name in enumerate(metric_names[:num_synthetic_metrics]):
        # Add some correlation and noise
        correlation = 0.7 + (i * 0.05)  # Varying correlation
        noise_level = 0.2 - (i * 0.03)  # Varying noise
        
        # Create metric based on real value
        base_metric = value_normalized * correlation
        noise = np.random.normal(0, noise_level, len(df))
        metric_values = base_metric + noise
        
        # Scale to realistic ranges
        if metric_name == 'cpu_usage':
            df[metric_name] = np.clip(metric_values * 30 + 50, 0, 100)
        elif metric_name == 'memory_usage':
            df[metric_name] = np.clip(metric_values * 25 + 60, 0, 100)
        elif metric_name == 'disk_io':
            df[metric_name] = np.clip(metric_values * 200 + 500, 0, 1000)
        elif metric_name == 'network_throughput':
            df[metric_name] = np.clip(metric_values * 50 + 100, 0, 500)
        elif metric_name == 'response_time':
            df[metric_name] = np.clip(metric_values * 100 + 200, 0, 1000)
    
    # Make anomalous samples have elevated metrics
    anomaly_mask = df['is_anomaly'] > 0
    for metric_name in metric_names[:num_synthetic_metrics]:
        df.loc[anomaly_mask, metric_name] *= np.random.uniform(1.3, 2.0, anomaly_mask.sum())
    
    if verbose:
        print(f"✅ System metrics extracted")
        print(f"   Metrics created: {num_synthetic_metrics}")
        print(f"   Metric names: {', '.join(metric_names[:num_synthetic_metrics])}")
        for metric in metric_names[:num_synthetic_metrics]:
            print(f"   {metric}: mean={df[metric].mean():.2f}, std={df[metric].std():.2f}")
        print()
    
    return df


def load_complete_training_data(
    dataset_dir: Union[str, Path] = 'Dataset/metric_detection',
    categories: Optional[List[str]] = None,
    max_per_file: int = 5000,
    logs_per_metric: int = 2,
    resample_freq: str = '5min',
    verbose: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Complete pipeline to load training data for all 3 models.
    
    This function:
    1. Loads real GAIA metrics (279 files)
    2. Generates synthetic logs matched to metrics
    3. Creates matched log-metric dataset
    4. Extracts system metrics for RCA
    
    Args:
        dataset_dir: Path to metric_detection folder
        categories: Metric categories to load (None = all)
        max_per_file: Max data points per file
        logs_per_metric: Number of logs per metric point
        resample_freq: Resampling frequency
        verbose: Print progress
        
    Returns:
        Dictionary with keys:
            - 'metrics': Raw metrics DataFrame
            - 'logs': Generated logs DataFrame
            - 'matched': Matched log-metric DataFrame
            - 'complete': Complete dataset with system metrics for RCA
    """
    print(f"\n{'='*100}")
    print(f"🚀 COMPLETE DATA LOADING PIPELINE FOR TRAINING")
    print(f"{'='*100}\n")
    
    # Step 1: Load GAIA metrics
    metrics_df = load_gaia_metrics(
        dataset_dir=dataset_dir,
        categories=categories,
        max_per_file=max_per_file,
        verbose=verbose
    )
    
    # Step 2: Generate synthetic logs
    logs_df = generate_synthetic_logs_from_metrics(
        metrics_df=metrics_df,
        logs_per_metric_point=logs_per_metric,
        verbose=verbose
    )
    
    # Step 3: Create matched dataset
    matched_df = create_matched_log_metric_dataset(
        metrics_df=metrics_df,
        logs_df=logs_df,
        resample_freq=resample_freq,
        verbose=verbose
    )
    
    # Step 4: Extract system metrics for RCA
    complete_df = extract_system_metrics_for_rca(
        matched_df=matched_df,
        num_synthetic_metrics=5,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n{'='*100}")
        print(f"✅ COMPLETE PIPELINE FINISHED")
        print(f"{'='*100}")
        print(f"\nDatasets created:")
        print(f"  1. metrics:  {len(metrics_df):,} raw metric points")
        print(f"  2. logs:     {len(logs_df):,} log entries")
        print(f"  3. matched:  {len(matched_df):,} matched log-metric samples")
        print(f"  4. complete: {len(complete_df):,} complete training samples")
        print(f"\nAnomaly rates:")
        print(f"  Metrics:  {metrics_df['is_anomaly'].mean()*100:.2f}%")
        print(f"  Logs:     {logs_df['is_anomaly'].mean()*100:.2f}%")
        print(f"  Complete: {complete_df['is_anomaly'].mean()*100:.2f}%")
        print(f"\nReady for training:")
        print(f"  ✅ FFAD: Multi-modal anomaly detection")
        print(f"  ✅ RCA: Root cause analysis")
        print(f"  ✅ Remediation: Autonomous remediation")
        print()
    
    return {
        'metrics': metrics_df,
        'logs': logs_df,
        'matched': matched_df,
        'complete': complete_df
    }


if __name__ == '__main__':
    # Test the data loader
    print("Testing Matched Data Loader...\n")
    
    # Load all data
    data = load_complete_training_data(
        dataset_dir='Dataset/metric_detection',
        categories=None,  # Load all categories
        max_per_file=2000,  # Limit for testing
        logs_per_metric=2,
        verbose=True
    )
    
    print("\n✅ Test completed successfully!")
    print(f"\nSample of complete dataset:")
    print(data['complete'].head())
    print(f"\nColumns: {list(data['complete'].columns)}")

