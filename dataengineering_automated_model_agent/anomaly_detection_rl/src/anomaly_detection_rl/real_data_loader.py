import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import zipfile
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Union
import re

def load_from_zip(zip_path: str, file_pattern: str = None, extract_to_temp: bool = False) -> Union[pd.DataFrame, List[pd.DataFrame]]:
    """
    Load CSV files from a zip archive.
    
    Args:
        zip_path: Path to the zip file
        file_pattern: Optional pattern to match files (e.g., '*.csv', 'kafka.csv')
                     If None, loads first CSV file found
        extract_to_temp: If True, extract to temp directory first (for large files)
    
    Returns:
        DataFrame if single file, List of DataFrames if multiple files
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Zip file not found: {zip_path}")
    
    print(f"Loading data from zip: {zip_path}")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Get list of CSV files
        csv_files = [f for f in zip_ref.namelist() if f.endswith('.csv')]
        
        if not csv_files:
            raise ValueError(f"No CSV files found in zip: {zip_path}")
        
        # Filter by pattern if provided
        if file_pattern:
            import fnmatch
            csv_files = [f for f in csv_files if fnmatch.fnmatch(os.path.basename(f), file_pattern)]
        
        if not csv_files:
            raise ValueError(f"No CSV files matching pattern '{file_pattern}' in zip: {zip_path}")
        
        # Load files
        dataframes = []
        for csv_file in csv_files:
            try:
                print(f"  Loading: {csv_file}")
                # Read directly from zip
                with zip_ref.open(csv_file) as f:
                    df = pd.read_csv(f)
                    dataframes.append(df)
                    print(f"    Loaded {len(df)} rows")
            except Exception as e:
                print(f"    Warning: Could not load {csv_file}: {e}")
                continue
        
        if len(dataframes) == 0:
            raise ValueError(f"Failed to load any files from zip: {zip_path}")
        
        # Return single DataFrame if only one file, else list
        if len(dataframes) == 1:
            return dataframes[0]
        else:
            return dataframes


def load_logs_from_zip(zip_path: str = 'Dataset/log.zip', file_name: str = None) -> pd.DataFrame:
    """
    Load log data from a zip file.
    
    Args:
        zip_path: Path to zip file containing logs
        file_name: Specific CSV file to load (e.g., 'kafka.csv')
                  If None, loads first CSV file found
    
    Returns:
        DataFrame with processed log data
    """
    # Resolve absolute path
    if not os.path.isabs(zip_path):
        # Try relative to current file location
        current_dir = Path(__file__).parent.parent.parent
        zip_path = os.path.join(current_dir, zip_path)
    
    # Load from zip
    if file_name:
        df = load_from_zip(zip_path, file_pattern=file_name)
    else:
        df = load_from_zip(zip_path)
        # If multiple files, use first one
        if isinstance(df, list):
            df = df[0]
    
    # Process using existing load_real_log_data logic
    return _process_log_dataframe(df)


def load_metrics_from_zip(zip_path: str = 'Dataset/metric_split.zip', 
                          file_pattern: str = None,
                          max_files: int = None) -> Union[pd.DataFrame, List[pd.DataFrame]]:
    """
    Load metric data from a zip file.
    
    Args:
        zip_path: Path to zip file containing metrics
        file_pattern: Optional pattern to match files (e.g., '*cpu*.csv')
        max_files: Maximum number of files to load (None = all)
    
    Returns:
        DataFrame if single file, List of DataFrames if multiple files
    """
    # Resolve absolute path
    if not os.path.isabs(zip_path):
        current_dir = Path(__file__).parent.parent.parent
        zip_path = os.path.join(current_dir, zip_path)
    
    # Load from zip
    dataframes = load_from_zip(zip_path, file_pattern=file_pattern)
    
    # Handle single vs multiple files
    if isinstance(dataframes, pd.DataFrame):
        dataframes = [dataframes]
    
    # Limit number of files if specified
    if max_files and len(dataframes) > max_files:
        dataframes = dataframes[:max_files]
        print(f"  Limited to {max_files} files")
    
    # Process each dataframe
    processed_dfs = []
    for df in dataframes:
        processed_df = _process_metric_dataframe(df)
        processed_dfs.append(processed_df)
    
    # Return single DataFrame if only one, else list
    if len(processed_dfs) == 1:
        return processed_dfs[0]
    else:
        return processed_dfs


def _process_log_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process a log DataFrame (internal helper function).
    
    Args:
        df: Raw log DataFrame
    
    Returns:
        Processed DataFrame with timestamp and is_anomaly columns
    """
    # Handle different log formats
    # LogHub format (BGL, HDFS, Spark, etc.)
    if 'Content' in df.columns and 'EventTemplate' in df.columns:
        # This is LogHub structured format
        if 'Timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['Timestamp'], unit='s', errors='coerce')
                if df['timestamp'].isna().all():
                    df['timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
            except:
                df['timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        elif 'Time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['Time'], errors='coerce')
        else:
            n_logs = len(df)
            start_date = pd.Timestamp('2024-01-01')
            df['timestamp'] = pd.date_range(start=start_date, periods=n_logs, freq='5s')
        
        # Handle anomaly labels
        if 'Label' in df.columns:
            df['is_anomaly'] = df['Label'].apply(
                lambda x: 1 if str(x).strip() == 'Anomaly' or str(x).strip() == '-' else 0
            )
        elif 'EventId' in df.columns:
            event_counts = df['EventId'].value_counts()
            rare_events = event_counts[event_counts < event_counts.quantile(0.3)].index
            df['is_anomaly'] = df['EventId'].isin(rare_events).astype(int)
        else:
            df['is_anomaly'] = 0
    
    # Custom format (like kafka.csv)
    else:
        if 'log_message' in df.columns:
            df.rename(columns={'log_message': 'message'}, inplace=True)
        
        if 'timestamp' not in df.columns:
            n_logs = len(df)
            start_date = pd.Timestamp('2024-01-01')
            df['timestamp'] = pd.date_range(start=start_date, periods=n_logs, freq='5s')
        
        if 'pattern_id' in df.columns:
            pattern_counts = df['pattern_id'].value_counts()
            rare_patterns = pattern_counts[pattern_counts < pattern_counts.quantile(0.3)].index
            df['is_anomaly'] = df['pattern_id'].isin(rare_patterns).astype(int)
        else:
            df['is_anomaly'] = 0
    
    print(f"   Processed {len(df)} logs, anomalies: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.2f}%)")
    
    return df


def _process_metric_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process a metric DataFrame (internal helper function).
    
    Args:
        df: Raw metric DataFrame
    
    Returns:
        Processed DataFrame with timestamp, cpu_usage, memory_usage, is_anomaly
    """
    # Convert timestamp to datetime
    if 'timestamp' in df.columns:
        # Try milliseconds first, then seconds
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
            if df['timestamp'].isna().any():
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
        except:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Handle different metric formats
    if 'value' in df.columns and 'label' in df.columns:
        # GAIA format: single value column
        np.random.seed(42)
        df['cpu_usage'] = df['value'] + np.random.normal(0, 2, len(df))
        df['memory_usage'] = df['value'] * 0.8 + np.random.normal(0, 2, len(df))
        df['is_anomaly'] = df['label'].astype(int)
    elif 'value' in df.columns:
        # Single value column without label
        np.random.seed(42)
        df['cpu_usage'] = df['value'] + np.random.normal(0, 2, len(df))
        df['memory_usage'] = df['value'] * 0.8 + np.random.normal(0, 2, len(df))
        # Use statistical anomaly detection
        mean_val = df['value'].mean()
        std_val = df['value'].std()
        df['is_anomaly'] = ((df['value'] > mean_val + 3*std_val) | 
                           (df['value'] < mean_val - 3*std_val)).astype(int)
    else:
        # Try to find metric columns
        metric_cols = [col for col in df.columns if any(x in col.lower() 
                       for x in ['cpu', 'memory', 'mem', 'value', 'metric'])]
        if metric_cols:
            # Use first metric column
            np.random.seed(42)
            df['cpu_usage'] = df[metric_cols[0]] + np.random.normal(0, 2, len(df))
            df['memory_usage'] = df[metric_cols[0]] * 0.8 + np.random.normal(0, 2, len(df))
        else:
            # Generate synthetic metrics
            np.random.seed(42)
            df['cpu_usage'] = np.random.uniform(20, 80, len(df))
            df['memory_usage'] = np.random.uniform(20, 80, len(df))
        
        # Check for anomaly label
        label_cols = [col for col in df.columns if 'label' in col.lower() or 'anomaly' in col.lower()]
        if label_cols:
            df['is_anomaly'] = df[label_cols[0]].astype(int)
        else:
            # Statistical anomaly detection
            mean_cpu = df['cpu_usage'].mean()
            std_cpu = df['cpu_usage'].std()
            df['is_anomaly'] = ((df['cpu_usage'] > mean_cpu + 3*std_cpu) | 
                               (df['cpu_usage'] < mean_cpu - 3*std_cpu)).astype(int)
    
    # Ensure timestamp exists
    if 'timestamp' not in df.columns or df['timestamp'].isna().all():
        n_metrics = len(df)
        start_date = pd.Timestamp('2024-01-01')
        df['timestamp'] = pd.date_range(start=start_date, periods=n_metrics, freq='1min')
    
    print(f"   Processed {len(df)} metrics, anomalies: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.2f}%)")
    
    return df


def load_real_log_data(dataset_path='Dataset/log/log parsing/dataset/', log_file=None):
    """
    Load real log data from the dataset folder.
    
    Args:
        dataset_path: Path to the log dataset directory OR full path to log file
        log_file: Name of the log file to load (optional, default: None)
                  If None, dataset_path is treated as full file path
    
    Returns:
        DataFrame with processed log data
    """
    # Handle both cases: full file path or directory + filename
    if log_file is None:
        # dataset_path is actually the full file path
        if os.path.isfile(dataset_path):
            full_path = dataset_path
        else:
            # Fallback to default kafka.csv
            full_path = os.path.join(dataset_path, 'kafka.csv')
    else:
        # Traditional directory + filename
        full_path = os.path.join(dataset_path, log_file)
    
    # Check if path is a zip file
    if dataset_path.endswith('.zip') or (log_file and log_file.endswith('.zip')):
        if dataset_path.endswith('.zip'):
            zip_path = dataset_path
            file_name = log_file
        else:
            zip_path = log_file
            file_name = None
        return load_logs_from_zip(zip_path, file_name)
    
    print(f"Loading log data from: {full_path}")
    
    logs_df = pd.read_csv(full_path)
    
    # Process using helper function
    return _process_log_dataframe(logs_df)


def load_real_metric_data(dataset_path='Dataset/metric_detection/partially_stationary_data/', 
                          metric_file='partially_stationary_data_8_from2019-11-16to2019-12-16_6207.csv'):
    """
    Load real metric data from the dataset folder or zip file.
    
    Args:
        dataset_path: Path to the metric dataset directory OR zip file path
        metric_file: Name of the metric file to load (or file pattern if loading from zip)
    
    Returns:
        DataFrame with processed metric data
    """
    # Check if dataset_path is a zip file
    if dataset_path.endswith('.zip'):
        return load_metrics_from_zip(dataset_path, file_pattern=metric_file, max_files=1)
    
    full_path = os.path.join(dataset_path, metric_file)
    print(f"Loading metric data from: {full_path}")
    
    metrics_df = pd.read_csv(full_path)
    
    # Process using helper function
    return _process_metric_dataframe(metrics_df)

def load_multiple_metric_files(dataset_path='Dataset/metric_detection/partially_stationary_data/',
                               n_files=3):
    """
    Load and combine multiple metric files for richer training data.
    Supports both directory and zip file sources.
    
    Args:
        dataset_path: Path to the metric dataset directory OR zip file path
        n_files: Number of files to load and combine
    
    Returns:
        Combined DataFrame with metric data from multiple files
    """
    # Check if loading from zip
    if dataset_path.endswith('.zip'):
        dataframes = load_metrics_from_zip(dataset_path, max_files=n_files)
        if isinstance(dataframes, pd.DataFrame):
            dataframes = [dataframes]
    else:
        # Get list of available files
        files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
        files = files[:n_files]
        
        print(f"Loading {len(files)} metric files...")
        
        dataframes = []
        for file in files:
            try:
                df = load_real_metric_data(dataset_path, file)
                dataframes.append(df)
            except Exception as e:
                print(f"Warning: Could not load {file}: {e}")
    
    if len(dataframes) == 0:
        raise ValueError("No metric files could be loaded")
    
    # Adjust timestamps to be sequential
    all_metrics = []
    for i, df in enumerate(dataframes):
        if i > 0:
            time_offset = pd.Timedelta(days=i * 30)  # 30 days apart
            df = df.copy()
            df['timestamp'] = df['timestamp'] + time_offset
        all_metrics.append(df)
    
    # Combine all dataframes
    combined_df = pd.concat(all_metrics, ignore_index=True)
    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Combined {len(all_metrics)} files into {len(combined_df)} data points")
    print(f"Anomaly rate: {combined_df['is_anomaly'].mean():.2%}")
    
    return combined_df

def preprocess_real_data(metrics, logs):
    """
    Preprocess real log and metric data (similar to preprocess_data but for real data).
    
    Args:
        metrics: DataFrame with metric data
        logs: DataFrame with log data
    
    Returns:
        Merged and preprocessed DataFrame
    """
    # Log parsing
    le = LabelEncoder()
    if 'pattern_id' in logs.columns:
        logs['template_id'] = logs['pattern_id']
    elif 'message' in logs.columns:
        logs['template'] = logs['message'].apply(
            lambda x: ' '.join(w for w in str(x).split() if not w.isdigit())
        )
        logs['template_id'] = le.fit_transform(logs['template'])
    else:
        logs['template_id'] = 0
    
    # Metric normalization (z-score)
    scaler = StandardScaler()
    metrics[['cpu_norm', 'mem_norm']] = scaler.fit_transform(
        metrics[['cpu_usage', 'memory_usage']]
    )
    
    # Temporal alignment - align logs to nearest metric timestamp
    # Remove any rows with null timestamps before merge
    metrics_clean = metrics[metrics['timestamp'].notna()].copy()
    logs_clean = logs[logs['timestamp'].notna()].copy()
    
    metrics_clean = metrics_clean.sort_values('timestamp').reset_index(drop=True)
    logs_clean = logs_clean.sort_values('timestamp').reset_index(drop=True)
    
    # Merge on timestamp with tolerance
    merged = pd.merge_asof(
        metrics_clean, 
        logs_clean, 
        on='timestamp', 
        direction='nearest',
        tolerance=pd.Timedelta('30s'),
        suffixes=('_metric', '_log')
    )
    
    # Check if merge resulted in data
    if len(merged) == 0:
        print("WARNING: Merge resulted in empty dataframe. Check timestamp alignment.")
        print(f"  Metrics: {len(metrics_clean)} rows, Logs: {len(logs_clean)} rows")
        # Return empty result with expected columns
        return pd.DataFrame(columns=['timestamp', 'cpu_norm', 'mem_norm', 'template_id', 'log_anomaly', 'true_anomaly'])
    
    # Fill missing log data
    if 'template_id' in merged.columns:
        merged['template_id'].fillna(-1, inplace=True)
    else:
        merged['template_id'] = -1
    
    # Rename columns to match expected format
    if 'is_anomaly_log' in merged.columns:
        merged['log_anomaly'] = merged['is_anomaly_log'].fillna(0).astype(int)
    else:
        merged['log_anomaly'] = 0
    
    if 'is_anomaly_metric' in merged.columns:
        merged['true_anomaly'] = (merged['is_anomaly_metric'] | merged['log_anomaly']).astype(int)
    else:
        merged['true_anomaly'] = merged['log_anomaly']
    
    # Frequency decomposition (FFT for shielding) - only if we have enough data
    if len(merged) > 10:
        from scipy.fft import fft
        fft_cpu = np.abs(fft(merged['cpu_norm'].values))[:len(merged)//2]
        fft_mem = np.abs(fft(merged['mem_norm'].values))[:len(merged)//2]
        merged['fft_cpu'] = np.pad(fft_cpu, (0, len(merged) - len(fft_cpu)))
        merged['fft_mem'] = np.pad(fft_mem, (0, len(merged) - len(fft_mem)))
    else:
        merged['fft_cpu'] = 0.0
        merged['fft_mem'] = 0.0
    
    print(f"\nPreprocessed data shape: {merged.shape}")
    print(f"Total anomalies: {merged['true_anomaly'].sum()} ({merged['true_anomaly'].mean():.2%})")
    
    return merged


def load_all_data_sources(dataset_dir: Union[str, Path] = 'Dataset', 
                          max_logs_per_source: int = None,
                          max_metrics_per_source: int = None) -> tuple:
    """
    Load and combine ALL available data sources from Dataset directory.
    Combines data from:
    - All zip files (log.zip, metric_split.zip, metric_detection.zip, etc.)
    - All directories (log/, metric_detection/, combined/, LogHub datasets, etc.)
    
    Args:
        dataset_dir: Path to Dataset directory
        max_logs_per_source: Maximum logs to load per source (None = all)
        max_metrics_per_source: Maximum metrics to load per source (None = all)
    
    Returns:
        Tuple of (combined_logs_df, combined_metrics_df)
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    print("=" * 80)
    print("📦 LOADING ALL DATA SOURCES FROM DATASET DIRECTORY")
    print("=" * 80)
    
    all_logs = []
    all_metrics = []
    
    # ========================================================================
    # 1. Load from ZIP files
    # ========================================================================
    print("\n[1/4] Loading from ZIP files...")
    
    zip_files = {
        'log.zip': ('logs', None),
        'metric_split.zip': ('metrics', '*cpu*.csv'),
        'metric_detection.zip': ('metrics', None),
        'metric_forecast.zip': ('metrics', None),
        'business_split.zip': ('metrics', None),
        'trace_split.zip': ('logs', None),
        'run.zip': ('logs', None),
        'hades_data.zip': ('logs', None)
    }
    
    for zip_name, (data_type, pattern) in zip_files.items():
        zip_path = dataset_dir / zip_name
        if zip_path.exists():
            try:
                print(f"  📦 Loading {zip_name}...")
                if data_type == 'logs':
                    logs_df = load_logs_from_zip(str(zip_path))
                    if max_logs_per_source and len(logs_df) > max_logs_per_source:
                        logs_df = logs_df.head(max_logs_per_source)
                    all_logs.append(logs_df)
                    print(f"    ✓ Loaded {len(logs_df)} logs")
                else:  # metrics
                    metrics_list = load_metrics_from_zip(str(zip_path), file_pattern=pattern, max_files=10)
                    if isinstance(metrics_list, pd.DataFrame):
                        metrics_list = [metrics_list]
                    for m_df in metrics_list[:5]:  # Limit to 5 files per zip
                        if max_metrics_per_source and len(m_df) > max_metrics_per_source:
                            m_df = m_df.head(max_metrics_per_source)
                        all_metrics.append(m_df)
                    print(f"    ✓ Loaded {len(metrics_list)} metric files")
            except Exception as e:
                print(f"    ⚠️  Could not load {zip_name}: {e}")
    
    # ========================================================================
    # 2. Load from LogHub directories (Android, Apache, BGL, etc.)
    # ========================================================================
    print("\n[2/4] Loading from LogHub directories...")
    
    loghub_datasets = [
        'Android', 'Apache', 'BGL', 'Hadoop', 'HDFS', 'HealthApp', 'HPC',
        'Linux', 'Mac', 'OpenSSH', 'OpenStack', 'Proxifier', 'Spark',
        'Thunderbird', 'Windows', 'Zookeeper'
    ]
    
    for dataset_name in loghub_datasets:
        dataset_path = dataset_dir / dataset_name / f'{dataset_name}_2k.log_structured.csv'
        if dataset_path.exists():
            try:
                print(f"  📂 Loading {dataset_name}...")
                logs_df = load_real_log_data(str(dataset_path))
                if max_logs_per_source and len(logs_df) > max_logs_per_source:
                    logs_df = logs_df.head(max_logs_per_source)
                all_logs.append(logs_df)
                print(f"    ✓ Loaded {len(logs_df)} logs")
            except Exception as e:
                print(f"    ⚠️  Could not load {dataset_name}: {e}")
    
    # ========================================================================
    # 3. Load from log/ directory
    # ========================================================================
    print("\n[3/4] Loading from log/ directory...")
    
    log_dir = dataset_dir / 'log' / 'log parsing' / 'dataset'
    if log_dir.exists():
        csv_files = list(log_dir.glob('*.csv'))
        for csv_file in csv_files[:10]:  # Limit to 10 files
            try:
                print(f"  📄 Loading {csv_file.name}...")
                logs_df = load_real_log_data(str(csv_file))
                if max_logs_per_source and len(logs_df) > max_logs_per_source:
                    logs_df = logs_df.head(max_logs_per_source)
                all_logs.append(logs_df)
                print(f"    ✓ Loaded {len(logs_df)} logs")
            except Exception as e:
                print(f"    ⚠️  Could not load {csv_file.name}: {e}")
    
    # ========================================================================
    # 4. Load from metric_detection/ directory
    # ========================================================================
    print("\n[4/4] Loading from metric_detection/ directory...")
    
    metric_subdirs = [
        'partially_stationary_data',
        'periodic_data',
        'linear_data',
        'low_signal-to-noise_ratio_data',
        'staircase_data',
        'changepoint_data',
        'concept_drift_data'
    ]
    
    for subdir in metric_subdirs:
        metric_dir = dataset_dir / 'metric_detection' / subdir
        if metric_dir.exists():
            try:
                print(f"  📊 Loading from {subdir}...")
                metrics_df = load_multiple_metric_files(str(metric_dir), n_files=5)
                if max_metrics_per_source and len(metrics_df) > max_metrics_per_source:
                    metrics_df = metrics_df.head(max_metrics_per_source)
                all_metrics.append(metrics_df)
                print(f"    ✓ Loaded {len(metrics_df)} metrics")
            except Exception as e:
                print(f"    ⚠️  Could not load {subdir}: {e}")
    
    # ========================================================================
    # 5. Load from combined/ directory (if exists)
    # ========================================================================
    combined_path = dataset_dir / 'combined' / 'combined_loghub_all.csv'
    if combined_path.exists():
        try:
            print("\n[5/4] Loading from combined/ directory...")
            print(f"  📦 Loading combined_loghub_all.csv...")
            logs_df = load_real_log_data(str(combined_path))
            if max_logs_per_source and len(logs_df) > max_logs_per_source:
                logs_df = logs_df.head(max_logs_per_source)
            all_logs.append(logs_df)
            print(f"    ✓ Loaded {len(logs_df)} logs")
        except Exception as e:
            print(f"    ⚠️  Could not load combined dataset: {e}")
    
    # ========================================================================
    # Combine all data
    # ========================================================================
    print("\n" + "=" * 80)
    print("🔄 COMBINING ALL DATA SOURCES")
    print("=" * 80)
    
    # Combine logs
    if all_logs:
        print(f"\nCombining {len(all_logs)} log sources...")
        combined_logs = pd.concat(all_logs, ignore_index=True)
        
        # Remove duplicates if timestamp and content match
        if 'timestamp' in combined_logs.columns and 'Content' in combined_logs.columns:
            combined_logs = combined_logs.drop_duplicates(subset=['timestamp', 'Content'], keep='first')
        
        # Sort by timestamp
        if 'timestamp' in combined_logs.columns:
            combined_logs = combined_logs.sort_values('timestamp').reset_index(drop=True)
        
        print(f"✓ Combined logs: {len(combined_logs)} total entries")
        print(f"  Anomalies: {combined_logs['is_anomaly'].sum()} ({combined_logs['is_anomaly'].mean()*100:.2f}%)")
    else:
        print("⚠️  No log data loaded!")
        combined_logs = pd.DataFrame()
    
    # Combine metrics
    if all_metrics:
        print(f"\nCombining {len(all_metrics)} metric sources...")
        
        # Adjust timestamps to be sequential
        combined_metrics_list = []
        time_offset_days = 0
        for i, m_df in enumerate(all_metrics):
            m_df_copy = m_df.copy()
            if i > 0:
                time_offset = pd.Timedelta(days=time_offset_days)
                if 'timestamp' in m_df_copy.columns:
                    m_df_copy['timestamp'] = m_df_copy['timestamp'] + time_offset
                time_offset_days += 30  # 30 days apart for each source
            
            combined_metrics_list.append(m_df_copy)
        
        combined_metrics = pd.concat(combined_metrics_list, ignore_index=True)
        
        # Sort by timestamp
        if 'timestamp' in combined_metrics.columns:
            combined_metrics = combined_metrics.sort_values('timestamp').reset_index(drop=True)
        
        print(f"✓ Combined metrics: {len(combined_metrics)} total entries")
        print(f"  Anomalies: {combined_metrics['is_anomaly'].sum()} ({combined_metrics['is_anomaly'].mean()*100:.2f}%)")
    else:
        print("⚠️  No metric data loaded!")
        combined_metrics = pd.DataFrame()
    
    print("\n" + "=" * 80)
    print("✅ DATA LOADING COMPLETE")
    print("=" * 80)
    print(f"Total Log Sources: {len(all_logs)}")
    print(f"Total Metric Sources: {len(all_metrics)}")
    print(f"Combined Logs: {len(combined_logs)}")
    print(f"Combined Metrics: {len(combined_metrics)}")
    
    return combined_logs, combined_metrics


def load_14_loghub_datasets(dataset_dir: Union[str, Path] = 'Dataset',
                            max_per_dataset: int = 2000,
                            verbose: bool = True) -> pd.DataFrame:
    """
    Load the 14 LogHub datasets for thesis evaluation.
    
    These 14 datasets are:
    1. Android - Mobile OS logs
    2. Apache - Web server logs
    3. BGL - Supercomputer logs
    4. Hadoop - Big data framework logs
    5. HDFS - Distributed file system logs
    6. HPC - High-performance computing logs
    7. Linux - Operating system logs
    8. Mac - macOS logs
    9. OpenSSH - Secure shell logs
    10. OpenStack - Cloud infrastructure logs
    11. Spark - Data processing logs
    12. Thunderbird - Supercomputer logs
    13. Windows - Operating system logs
    14. Zookeeper - Distributed coordination logs
    
    Args:
        dataset_dir: Root directory containing the datasets
        max_per_dataset: Maximum samples to load per dataset
        verbose: Print loading progress
    
    Returns:
        DataFrame with combined log data from all 14 datasets
    """
    dataset_dir = Path(dataset_dir)
    
    # Check if combined file exists
    combined_file = dataset_dir / 'combined' / 'combined_loghub_all.csv'
    if combined_file.exists():
        if verbose:
            print(f"📂 Loading pre-combined 14 LogHub datasets from: {combined_file}")
        df = pd.read_csv(combined_file)
        
        # Sample if needed
        if max_per_dataset is not None and max_per_dataset > 0:
            datasets = df['source_dataset'].unique()
            sampled_dfs = []
            for dataset in datasets:
                dataset_df = df[df['source_dataset'] == dataset]
                if len(dataset_df) > max_per_dataset:
                    dataset_df = dataset_df.sample(n=max_per_dataset, random_state=42)
                sampled_dfs.append(dataset_df)
            df = pd.concat(sampled_dfs, ignore_index=True)
        
        if verbose:
            print(f"✓ Loaded {len(df)} logs from 14 datasets")
            print(f"  Anomalies: {df['Label'].sum()} ({df['Label'].mean()*100:.2f}%)")
            print(f"  Datasets: {', '.join(df['source_dataset'].unique())}")
        
        # Standardize column names
        df = df.rename(columns={'Label': 'is_anomaly'})
        if 'is_anomaly' not in df.columns and 'Label' in df.columns:
            df['is_anomaly'] = df['Label']
        
        # Ensure timestamp column
        if 'timestamp' not in df.columns:
            df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(df), freq='1s')
        
        return df
    
    # Otherwise, load from individual directories
    if verbose:
        print(f"📂 Loading 14 LogHub datasets from individual directories...")
    
    loghub_datasets = [
        'Android', 'Apache', 'BGL', 'Hadoop', 'HDFS', 'HPC', 'Linux',
        'Mac', 'OpenSSH', 'OpenStack', 'Spark', 'Thunderbird', 'Windows', 'Zookeeper'
    ]
    
    all_logs = []
    
    for dataset_name in loghub_datasets:
        dataset_path = dataset_dir / dataset_name
        if not dataset_path.exists():
            if verbose:
                print(f"  ⚠️  {dataset_name} directory not found, skipping...")
            continue
        
        # Find CSV file in directory
        csv_files = list(dataset_path.glob('*.csv')) + list(dataset_path.glob('*/*.csv'))
        if not csv_files:
            if verbose:
                print(f"  ⚠️  No CSV files found in {dataset_name}, skipping...")
            continue
        
        # Load first CSV file
        csv_file = csv_files[0]
        try:
            if verbose:
                print(f"  Loading {dataset_name} from {csv_file.name}...")
            
            df = pd.read_csv(csv_file)
            
            # Add source dataset column
            df['source_dataset'] = dataset_name
            
            # Standardize anomaly column
            if 'Label' in df.columns:
                df['is_anomaly'] = df['Label']
            elif 'label' in df.columns:
                df['is_anomaly'] = df['label']
            elif 'anomaly' in df.columns:
                df['is_anomaly'] = df['anomaly']
            else:
                # If no label column, mark all as normal
                df['is_anomaly'] = 0
            
            # Sample if needed
            if max_per_dataset is not None and len(df) > max_per_dataset:
                df = df.sample(n=max_per_dataset, random_state=42)
            
            all_logs.append(df)
            
            if verbose:
                anomaly_count = df['is_anomaly'].sum()
                print(f"    ✓ Loaded {len(df)} logs, {anomaly_count} anomalies ({anomaly_count/len(df)*100:.2f}%)")
        
        except Exception as e:
            if verbose:
                print(f"    ❌ Error loading {dataset_name}: {e}")
            continue
    
    if not all_logs:
        raise ValueError("No LogHub datasets could be loaded!")
    
    # Combine all datasets
    combined_df = pd.concat(all_logs, ignore_index=True)
    
    # Ensure timestamp column
    if 'timestamp' not in combined_df.columns:
        combined_df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(combined_df), freq='1s')
    
    if verbose:
        print(f"\n✓ Combined 14 LogHub datasets:")
        print(f"  Total logs: {len(combined_df)}")
        print(f"  Total anomalies: {combined_df['is_anomaly'].sum()} ({combined_df['is_anomaly'].mean()*100:.2f}%)")
        print(f"  Datasets loaded: {len(all_logs)}")
    
    return combined_df


def scan_and_load_all_datasets(
    dataset_dir: Union[str, Path] = 'Dataset',
    exclude_zip: bool = True,
    max_logs_per_file: int = 2000,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Scan Dataset directory and load all datasets from folders and raw log files.
    Excludes .zip files by default.
    
    This function:
    1. Scans all subdirectories in Dataset folder
    2. Loads .log files from folders (e.g., Android_v1/Android.log)
    3. Loads standalone .log files (e.g., Apache.log)
    4. Excludes .zip files and combines all data
    
    Args:
        dataset_dir: Path to Dataset directory
        exclude_zip: If True, ignore .zip files
        max_logs_per_file: Maximum logs to load per file
        verbose: Print progress
    
    Returns:
        Combined DataFrame with all datasets
    """
    dataset_dir = Path(dataset_dir)
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    if verbose:
        print("=" * 100)
        print("📁 SCANNING AND LOADING ALL DATASETS")
        print("=" * 100)
        print(f"Directory: {dataset_dir.absolute()}")
        print(f"Exclude zip files: {exclude_zip}")
        print()
    
    all_datasets = []
    loaded_sources = []
    
    # 1. Scan subdirectories for .log files
    if verbose:
        print("[1] Scanning subdirectories...")
    
    for subdir in sorted(dataset_dir.iterdir()):
        if not subdir.is_dir():
            continue
        
        # Skip hidden directories and specific folders
        if subdir.name.startswith('.') or subdir.name in ['combined', 'metric_detection', '__pycache__']:
            continue
        
        # Look for .log files in subdirectory
        log_files = list(subdir.glob('*.log'))
        
        if log_files:
            log_file = log_files[0]  # Take first .log file
            
            try:
                if verbose:
                    print(f"  Loading: {subdir.name}/{log_file.name}")
                
                df = load_log_file(log_file, max_logs=max_logs_per_file)
                
                if df is not None and len(df) > 0:
                    df['source_dataset'] = subdir.name
                    df['source_type'] = 'folder'
                    all_datasets.append(df)
                    loaded_sources.append(subdir.name)
                    
                    if verbose:
                        anomalies = df.get('is_anomaly', pd.Series([0])).sum()
                        print(f"    ✓ Loaded {len(df)} logs ({anomalies} anomalies)")
            
            except Exception as e:
                if verbose:
                    print(f"    ❌ Error: {e}")
                continue
    
    # 2. Load standalone .log files in root directory
    if verbose:
        print(f"\n[2] Scanning root directory for .log files...")
    
    root_log_files = list(dataset_dir.glob('*.log'))
    
    for log_file in sorted(root_log_files):
        dataset_name = log_file.stem  # e.g., Apache.log -> Apache
        
        try:
            if verbose:
                print(f"  Loading: {log_file.name}")
            
            df = load_log_file(log_file, max_logs=max_logs_per_file)
            
            if df is not None and len(df) > 0:
                df['source_dataset'] = dataset_name
                df['source_type'] = 'root_file'
                all_datasets.append(df)
                loaded_sources.append(dataset_name)
                
                if verbose:
                    anomalies = df.get('is_anomaly', pd.Series([0])).sum()
                    print(f"    ✓ Loaded {len(df)} logs ({anomalies} anomalies)")
        
        except Exception as e:
            if verbose:
                print(f"    ❌ Error: {e}")
            continue
    
    # 3. Combine all datasets
    if not all_datasets:
        raise ValueError("No datasets could be loaded!")
    
    if verbose:
        print(f"\n[3] Combining {len(all_datasets)} datasets...")
    
    combined_df = pd.concat(all_datasets, ignore_index=True)
    
    # Ensure required columns
    if 'timestamp' not in combined_df.columns:
        combined_df['timestamp'] = pd.date_range(
            start='2024-01-01', 
            periods=len(combined_df), 
            freq='1s'
        )
    
    if 'is_anomaly' not in combined_df.columns:
        combined_df['is_anomaly'] = 0
    
    # Summary
    if verbose:
        print("\n" + "=" * 100)
        print("✅ DATASET LOADING COMPLETE")
        print("=" * 100)
        print(f"\n📊 Summary:")
        print(f"  Sources loaded: {len(loaded_sources)}")
        print(f"  Total logs: {len(combined_df):,}")
        print(f"  Total anomalies: {combined_df['is_anomaly'].sum():,} ({combined_df['is_anomaly'].mean()*100:.2f}%)")
        print(f"\n📁 Loaded sources:")
        for source in loaded_sources:
            count = len(combined_df[combined_df['source_dataset'] == source])
            anomalies = combined_df[combined_df['source_dataset'] == source]['is_anomaly'].sum()
            print(f"    • {source}: {count:,} logs ({anomalies} anomalies)")
        print()
    
    return combined_df


def load_log_file(
    file_path: Union[str, Path],
    max_logs: Optional[int] = None
) -> Optional[pd.DataFrame]:
    """
    Load a single .log file and parse it.
    
    Args:
        file_path: Path to .log file
        max_logs: Maximum number of logs to load
    
    Returns:
        DataFrame with parsed logs or None if failed
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        return None
    
    try:
        # Read log file
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        if max_logs:
            lines = lines[:max_logs]
        
        # Parse logs into DataFrame
        log_data = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Try to detect if line contains "normal" or "abnormal" label
            is_anomaly = 0
            if 'abnormal' in line.lower() or 'anomaly' in line.lower() or 'error' in line.lower():
                is_anomaly = 1
            
            log_data.append({
                'log_id': i,
                'log_content': line,
                'is_anomaly': is_anomaly,
                'log_length': len(line)
            })
        
        if not log_data:
            return None
        
        df = pd.DataFrame(log_data)
        
        # Add timestamp
        df['timestamp'] = pd.date_range(
            start='2024-01-01',
            periods=len(df),
            freq='1s'
        )
        
        return df
    
    except Exception as e:
        print(f"    Error loading {file_path.name}: {e}")
        return None

