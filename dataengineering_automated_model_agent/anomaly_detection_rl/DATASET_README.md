# Dataset Information

## Overview
This project uses the HDFS (Hadoop Distributed File System) dataset for anomaly detection experiments.

## Dataset Structure (Excluded from Git)

The dataset files are **NOT included in the repository** due to their large size (239MB).

```
Dataset/
└── HDFS_v1/
    └── preprocessed/
        ├── Event_occurrence_matrix.csv  (51 MB)
        ├── anomaly_label.csv            (18 MB)
        ├── HDFS.npz                     (50 MB)
        └── Event_traces.csv             (120 MB)
```

## How to Get the Dataset

### Option 1: Download from Source

The HDFS dataset is publicly available from:
- **Source**: [LogHub Repository](https://github.com/logpai/loghub)
- **Direct Link**: https://zenodo.org/record/3227177

### Option 2: Generate Synthetic Data

The project includes synthetic data generation. No dataset download needed!

```python
from anomaly_detection_rl import generate_synthetic_data, preprocess_data

# Generate synthetic metrics and logs
metrics, logs = generate_synthetic_data(n_points=10000, anomaly_rate=0.15)
data = preprocess_data(metrics, logs)

# Use for training/evaluation
# ...
```

### Option 3: Use Your Own Data

Replace the data generation with your actual monitoring data:

```python
import pandas as pd

# Load your metrics
metrics_df = pd.read_csv('your_metrics.csv')
logs_df = pd.read_csv('your_logs.csv')

# Preprocess
from anomaly_detection_rl import preprocess_data
data = preprocess_data(metrics_df, logs_df)
```

## Dataset Placement

If you download the HDFS dataset:

1. Create the directory structure:
   ```bash
   mkdir -p Dataset/HDFS_v1/preprocessed
   ```

2. Place the downloaded files:
   ```
   Dataset/
   └── HDFS_v1/
       └── preprocessed/
           ├── Event_occurrence_matrix.csv
           ├── anomaly_label.csv
           ├── HDFS.npz
           └── Event_traces.csv
   ```

3. The `.gitignore` will automatically exclude these large files

## Alternative: Cloud Storage

For team collaboration, consider storing the dataset in:
- **AWS S3**: `aws s3 sync s3://your-bucket/datasets/ Dataset/`
- **Google Cloud Storage**: `gsutil -m cp -r gs://your-bucket/datasets/ Dataset/`
- **Azure Blob**: `azcopy copy "https://account.blob.core.windows.net/datasets/*" "Dataset/"`

## Notes

- **Size**: Original dataset ~239 MB
- **Format**: CSV and NPZ (NumPy compressed)
- **License**: Check LogHub repository for licensing
- **Citation**: If using HDFS dataset, cite the LogHub paper

## Quick Start Without Dataset

You can run the entire project without downloading any dataset:

```bash
# Activate environment
source venv/bin/activate

# Run demo with synthetic data
python examples/run_demo.py

# Perform root cause analysis
python examples/root_cause_analysis.py
```

All examples work with **synthetic data generation** built into the project!

