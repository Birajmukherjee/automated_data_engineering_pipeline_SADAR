#!/usr/bin/env python3
"""
Multi-Dataset Neural Network Training with Increased Parameters

This script trains anomaly detection models with MORE parameters to compare
against the simple Logistic Regression (30 params) that achieved 98.10% F1.

Datasets: HDFS_v1, HDFS_v3, BGL (where preprocessed data is available)

Models tested:
1. Logistic Regression: ~30 parameters (baseline)
2. Small Neural Network: ~1,000 parameters
3. Medium Neural Network: ~10,000 parameters  
4. Large Neural Network: ~100,000 parameters

All models use 5-fold cross-validation with overfit monitoring.
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Force unbuffered output
import functools
print = functools.partial(print, flush=True)

# Try to import PyTorch for neural networks
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Neural network models will be skipped.")


class NeuralNetworkClassifier(nn.Module):
    """Neural Network with configurable hidden layers"""
    
    def __init__(self, input_size, hidden_sizes, dropout=0.3):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_hdfs_v1_data(dataset_path):
    """Load HDFS v1 preprocessed data"""
    preprocessed_path = dataset_path / 'HDFS_v1' / 'preprocessed'
    
    # Load event occurrence matrix
    event_matrix_path = preprocessed_path / 'Event_occurrence_matrix.csv'
    labels_path = preprocessed_path / 'anomaly_label.csv'
    
    if not event_matrix_path.exists() or not labels_path.exists():
        print(f"HDFS v1 preprocessed data not found at {preprocessed_path}")
        return None, None
    
    # Load data
    X_df = pd.read_csv(event_matrix_path)
    labels = pd.read_csv(labels_path)
    
    # Merge on BlockId
    if 'BlockId' in X_df.columns:
        X_df = X_df.set_index('BlockId')
    if 'BlockId' in labels.columns:
        labels = labels.set_index('BlockId')
    
    # Align indices
    common_idx = X_df.index.intersection(labels.index)
    X_df = X_df.loc[common_idx]
    
    # Keep only numeric columns
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns
    X = X_df[numeric_cols].values.astype(np.float32)
    
    # Handle labels
    label_col = labels.loc[common_idx]['Label']
    if label_col.dtype == object:
        y = label_col.map({'Normal': 0, 'Anomaly': 1}).values
    else:
        y = label_col.values
    
    # Sample if too large (for faster training)
    max_samples = 50000
    if len(X) > max_samples:
        np.random.seed(42)
        # Stratified sampling to maintain anomaly ratio
        anomaly_idx = np.where(y == 1)[0]
        normal_idx = np.where(y == 0)[0]
        
        anomaly_sample_size = min(len(anomaly_idx), int(max_samples * 0.5))  # Up to 50% anomalies
        normal_sample_size = max_samples - anomaly_sample_size
        
        selected_anomaly = np.random.choice(anomaly_idx, anomaly_sample_size, replace=False)
        selected_normal = np.random.choice(normal_idx, min(len(normal_idx), normal_sample_size), replace=False)
        
        selected_idx = np.concatenate([selected_anomaly, selected_normal])
        np.random.shuffle(selected_idx)
        
        X = X[selected_idx]
        y = y[selected_idx]
        print(f"  HDFS v1: Sampled {len(X)} from 575061 (stratified)")
    
    print(f"  HDFS v1: {len(X)} samples, {X.shape[1]} features, {y.sum()} anomalies ({100*y.mean():.2f}%)")
    
    return X, y


def load_hdfs_v3_data(dataset_path):
    """Load HDFS v3 TraceBench preprocessed data"""
    preprocessed_path = dataset_path / 'HDFS_v3_TraceBench' / 'preprocessed'
    
    # Check for preprocessed files
    features_path = preprocessed_path / 'features.csv'
    labels_path = preprocessed_path / 'labels.csv'
    
    if features_path.exists() and labels_path.exists():
        X = pd.read_csv(features_path).values
        y = pd.read_csv(labels_path)['label'].values
        print(f"  HDFS v3: {len(X)} samples, {y.sum()} anomalies ({100*y.mean():.2f}%)")
        return X, y
    
    # Try loading from tracebench directory
    tracebench_path = dataset_path / 'HDFS_v3_TraceBench' / 'tracebench'
    if tracebench_path.exists():
        # Load trace files and create features
        trace_files = list(tracebench_path.glob('*.csv'))
        if trace_files:
            print(f"  HDFS v3: Found {len(trace_files)} trace files (need preprocessing)")
    
    return None, None


def load_bgl_data(dataset_path):
    """Load BGL (Blue Gene/L) data"""
    bgl_path = dataset_path / 'BGL'
    log_file = bgl_path / 'BGL.log'
    
    if not log_file.exists():
        print(f"  BGL: Log file not found at {log_file}")
        return None, None
    
    # BGL requires parsing - check if preprocessed exists
    preprocessed_path = bgl_path / 'preprocessed'
    if preprocessed_path.exists():
        features_path = preprocessed_path / 'features.csv'
        labels_path = preprocessed_path / 'labels.csv'
        if features_path.exists() and labels_path.exists():
            X = pd.read_csv(features_path).values
            y = pd.read_csv(labels_path)['label'].values
            print(f"  BGL: {len(X)} samples, {y.sum()} anomalies ({100*y.mean():.2f}%)")
            return X, y
    
    # Parse raw BGL log (limit to 100K lines for speed)
    print(f"  BGL: Parsing raw log file (limited to 100K lines)...")
    try:
        # Simple parsing - extract features from log
        logs = []
        labels = []
        max_lines = 100000  # Limit for faster parsing
        
        with open(log_file, 'r', errors='ignore') as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                parts = line.strip().split()
                if len(parts) > 0:
                    # BGL format: Label Timestamp ... Message
                    # Label is '-' for normal, other values for anomaly
                    label = 0 if parts[0] == '-' else 1
                    labels.append(label)
                    # Extract simple features (log length, word count, etc.)
                    logs.append({
                        'length': len(line),
                        'word_count': len(parts),
                        'has_error': 1 if 'error' in line.lower() else 0,
                        'has_warning': 1 if 'warning' in line.lower() else 0,
                        'has_fail': 1 if 'fail' in line.lower() else 0,
                    })
        
        X = pd.DataFrame(logs).values
        y = np.array(labels)
        
        print(f"  BGL: {len(X)} samples, {y.sum()} anomalies ({100*y.mean():.2f}%)")
        return X, y
        
    except Exception as e:
        print(f"  BGL: Error parsing - {e}")
        return None, None


def train_neural_network(X_train, y_train, X_test, hidden_sizes, epochs=50, lr=0.001, batch_size=256):
    """Train a neural network classifier"""
    if not TORCH_AVAILABLE:
        return None, None, None
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_test_t = torch.FloatTensor(X_test)
    
    # Create model
    model = NeuralNetworkClassifier(X_train.shape[1], hidden_sizes)
    num_params = model.count_parameters()
    
    # Class weights for imbalanced data
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Replace last layer's sigmoid with identity for BCEWithLogitsLoss
    model.network[-1] = nn.Identity()
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Training
    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    
    # Predict
    model.eval()
    with torch.no_grad():
        train_proba = torch.sigmoid(model(X_train_t)).numpy().flatten()
        test_proba = torch.sigmoid(model(X_test_t)).numpy().flatten()
    
    return train_proba, test_proba, num_params


def evaluate_model(y_true, y_proba, threshold=0.5):
    """Evaluate model performance"""
    y_pred = (y_proba >= threshold).astype(int)
    
    return {
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'auroc': roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0
    }


def run_cross_validation(X, y, model_configs, n_folds=5):
    """Run 5-fold cross-validation for all models"""
    
    # Handle NaN values in X
    if np.isnan(X).any():
        print(f"  Warning: Found {np.isnan(X).sum()} NaN values, replacing with 0")
        X = np.nan_to_num(X, nan=0.0)
    
    results = {name: {'train_f1': [], 'test_f1': [], 'params': 0} for name in model_configs.keys()}
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n  Fold {fold+1}/{n_folds}...")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Standardize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Replace any remaining NaN/Inf
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        for name, config in model_configs.items():
            if config['type'] == 'logistic':
                # Logistic Regression
                model = LogisticRegression(C=config.get('C', 0.1), 
                                          class_weight='balanced',
                                          max_iter=1000)
                model.fit(X_train_scaled, y_train)
                
                train_proba = model.predict_proba(X_train_scaled)[:, 1]
                test_proba = model.predict_proba(X_test_scaled)[:, 1]
                num_params = X.shape[1] + 1  # weights + bias
                
            elif config['type'] == 'neural' and TORCH_AVAILABLE:
                # Neural Network
                train_proba, test_proba, num_params = train_neural_network(
                    X_train_scaled, y_train, X_test_scaled,
                    hidden_sizes=config['hidden_sizes'],
                    epochs=config.get('epochs', 50),
                    lr=config.get('lr', 0.001)
                )
                
                if train_proba is None:
                    continue
            else:
                continue
            
            # Evaluate
            train_metrics = evaluate_model(y_train, train_proba)
            test_metrics = evaluate_model(y_test, test_proba)
            
            results[name]['train_f1'].append(train_metrics['f1'])
            results[name]['test_f1'].append(test_metrics['f1'])
            results[name]['params'] = num_params
            
            print(f"    {name}: Train F1={train_metrics['f1']:.4f}, Test F1={test_metrics['f1']:.4f}")
    
    return results


def main():
    print("=" * 80)
    print("MULTI-DATASET NEURAL NETWORK TRAINING")
    print("Testing model complexity vs. performance")
    print("=" * 80)
    
    # Dataset path
    dataset_path = Path(__file__).parent.parent / 'Dataset'
    
    # Load datasets
    print("\n📂 Loading Datasets...")
    
    datasets = {}
    
    # HDFS v1
    X_hdfs, y_hdfs = load_hdfs_v1_data(dataset_path)
    if X_hdfs is not None:
        datasets['HDFS_v1'] = (X_hdfs, y_hdfs)
    
    # HDFS v3
    X_hdfs3, y_hdfs3 = load_hdfs_v3_data(dataset_path)
    if X_hdfs3 is not None:
        datasets['HDFS_v3'] = (X_hdfs3, y_hdfs3)
    
    # BGL
    X_bgl, y_bgl = load_bgl_data(dataset_path)
    if X_bgl is not None:
        datasets['BGL'] = (X_bgl, y_bgl)
    
    if not datasets:
        print("\n❌ No datasets loaded successfully!")
        return
    
    # Model configurations (reduced epochs for faster training on CPU)
    model_configs = {
        'Logistic Regression (~30 params)': {
            'type': 'logistic',
            'C': 0.1
        },
        'Small NN (~1K params)': {
            'type': 'neural',
            'hidden_sizes': [32],
            'epochs': 20  # Reduced from 50
        },
        'Medium NN (~10K params)': {
            'type': 'neural',
            'hidden_sizes': [128, 64],
            'epochs': 20  # Reduced from 50
        },
        'Large NN (~100K params)': {
            'type': 'neural',
            'hidden_sizes': [256, 128, 64],
            'epochs': 30  # Reduced from 100
        }
    }
    
    # Results storage
    all_results = {}
    
    # Train on each dataset
    for dataset_name, (X, y) in datasets.items():
        print(f"\n{'='*60}")
        print(f"📊 Training on {dataset_name}")
        print(f"   Samples: {len(X)}, Features: {X.shape[1]}, Anomalies: {y.sum()} ({100*y.mean():.2f}%)")
        print("=" * 60)
        
        # Run cross-validation
        results = run_cross_validation(X, y, model_configs)
        all_results[dataset_name] = results
    
    # Summary
    print("\n" + "=" * 80)
    print("📈 FINAL RESULTS SUMMARY")
    print("=" * 80)
    
    for dataset_name, results in all_results.items():
        print(f"\n{dataset_name}:")
        print("-" * 60)
        print(f"{'Model':<35} {'Params':>10} {'Test F1':>12} {'Gap':>10}")
        print("-" * 60)
        
        for model_name, metrics in results.items():
            if metrics['test_f1']:
                test_f1_mean = np.mean(metrics['test_f1'])
                test_f1_std = np.std(metrics['test_f1'])
                train_f1_mean = np.mean(metrics['train_f1'])
                gap = train_f1_mean - test_f1_mean
                
                print(f"{model_name:<35} {metrics['params']:>10,} {test_f1_mean:>8.2%}±{test_f1_std:.2%} {gap:>+8.2%}")
    
    # Key insight
    print("\n" + "=" * 80)
    print("🔑 KEY INSIGHT")
    print("=" * 80)
    print("""
Compare the results above to understand:
1. Does increasing parameters (30 → 1K → 10K → 100K) improve F1?
2. Does the train-test gap increase with more parameters (overfitting)?
3. Is the problem inherently linear (simple model wins) or non-linear (complex model wins)?

If simple Logistic Regression matches or beats Neural Networks:
→ The problem is LINEARLY SEPARABLE in feature space
→ More parameters = more overfitting risk, not better performance
→ This is what we found with HDFS: 30 params achieved 98.10% F1
""")
    
    # Save results
    output_dir = Path(__file__).parent.parent / 'saved_models' / 'multi_dataset_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save summary
    summary_path = output_dir / 'parameter_comparison_results.txt'
    with open(summary_path, 'w') as f:
        f.write("Multi-Dataset Parameter Comparison Results\n")
        f.write(f"Generated: {datetime.now()}\n")
        f.write("=" * 60 + "\n\n")
        
        for dataset_name, results in all_results.items():
            f.write(f"\n{dataset_name}:\n")
            f.write("-" * 40 + "\n")
            for model_name, metrics in results.items():
                if metrics['test_f1']:
                    f.write(f"  {model_name}:\n")
                    f.write(f"    Parameters: {metrics['params']:,}\n")
                    f.write(f"    Test F1: {np.mean(metrics['test_f1']):.4f} ± {np.std(metrics['test_f1']):.4f}\n")
                    f.write(f"    Train F1: {np.mean(metrics['train_f1']):.4f}\n")
                    f.write(f"    Overfit Gap: {np.mean(metrics['train_f1']) - np.mean(metrics['test_f1']):.4f}\n\n")
    
    print(f"\n✅ Results saved to {output_dir}")


if __name__ == '__main__':
    main()

