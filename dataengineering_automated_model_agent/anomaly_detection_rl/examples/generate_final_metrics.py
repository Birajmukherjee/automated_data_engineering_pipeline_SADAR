#!/usr/bin/env python3
"""
Generate Final Metrics and Confusion Matrices for HDFS and BGL datasets

This script generates:
1. Confusion matrices for Logistic Regression, Medium NN, Large NN
2. Precision, Recall, F1 scores for each model
3. ROC curves for each model
4. All saved to saved_models/final_results/

Models:
- Logistic Regression
- Medium Neural Network (~10K params)
- Large Neural Network (~50K params)
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score, 
                             roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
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
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_hdfs_v1_data(dataset_path):
    """Load HDFS v1 preprocessed data"""
    preprocessed_path = dataset_path / 'HDFS_v1' / 'preprocessed'
    
    event_matrix_path = preprocessed_path / 'Event_occurrence_matrix.csv'
    labels_path = preprocessed_path / 'anomaly_label.csv'
    
    if not event_matrix_path.exists() or not labels_path.exists():
        print(f"HDFS v1 preprocessed data not found at {preprocessed_path}")
        return None, None
    
    X_df = pd.read_csv(event_matrix_path)
    labels = pd.read_csv(labels_path)
    
    if 'BlockId' in X_df.columns:
        X_df = X_df.set_index('BlockId')
    if 'BlockId' in labels.columns:
        labels = labels.set_index('BlockId')
    
    common_idx = X_df.index.intersection(labels.index)
    X_df = X_df.loc[common_idx]
    
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns
    X = X_df[numeric_cols].values.astype(np.float32)
    
    label_col = labels.loc[common_idx]['Label']
    if label_col.dtype == object:
        y = label_col.map({'Normal': 0, 'Anomaly': 1}).values
    else:
        y = label_col.values
    
    # Sample for faster training
    max_samples = 50000
    if len(X) > max_samples:
        np.random.seed(42)
        anomaly_idx = np.where(y == 1)[0]
        normal_idx = np.where(y == 0)[0]
        
        anomaly_sample_size = min(len(anomaly_idx), int(max_samples * 0.5))
        normal_sample_size = max_samples - anomaly_sample_size
        
        selected_anomaly = np.random.choice(anomaly_idx, anomaly_sample_size, replace=False)
        selected_normal = np.random.choice(normal_idx, min(len(normal_idx), normal_sample_size), replace=False)
        
        selected_idx = np.concatenate([selected_anomaly, selected_normal])
        np.random.shuffle(selected_idx)
        
        X = X[selected_idx]
        y = y[selected_idx]
    
    return X, y


def load_bgl_data(dataset_path):
    """Load BGL (Blue Gene/L) data"""
    bgl_path = dataset_path / 'BGL'
    log_file = bgl_path / 'BGL.log'
    
    if not log_file.exists():
        print(f"  BGL: Log file not found at {log_file}")
        return None, None
    
    print(f"  BGL: Parsing raw log file (limited to 100K lines)...")
    try:
        logs = []
        labels = []
        max_lines = 100000
        
        with open(log_file, 'r', errors='ignore') as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                parts = line.strip().split()
                if len(parts) > 0:
                    label = 0 if parts[0] == '-' else 1
                    labels.append(label)
                    logs.append({
                        'length': len(line),
                        'word_count': len(parts),
                        'has_error': 1 if 'error' in line.lower() else 0,
                        'has_warning': 1 if 'warning' in line.lower() else 0,
                        'has_fail': 1 if 'fail' in line.lower() else 0,
                    })
        
        X = pd.DataFrame(logs).values
        y = np.array(labels)
        
        return X, y
        
    except Exception as e:
        print(f"  BGL: Error parsing - {e}")
        return None, None


def train_neural_network(X_train, y_train, X_test, hidden_sizes, epochs=50, lr=0.001, batch_size=256):
    """Train a neural network classifier"""
    if not TORCH_AVAILABLE:
        return None, None, None
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_test_t = torch.FloatTensor(X_test)
    
    model = NeuralNetworkClassifier(X_train.shape[1], hidden_sizes)
    num_params = model.count_parameters()
    
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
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
    
    model.eval()
    with torch.no_grad():
        train_proba = torch.sigmoid(model(X_train_t)).numpy().flatten()
        test_proba = torch.sigmoid(model(X_test_t)).numpy().flatten()
    
    return train_proba, test_proba, num_params


def plot_confusion_matrix(y_true, y_pred, title, output_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    return cm


def plot_roc_curve(y_true, y_proba, title, output_path):
    """Plot and save ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auroc = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUROC = {auroc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    return auroc


def evaluate_and_save(X, y, dataset_name, output_dir):
    """Train models and save all metrics and visualizations"""
    
    print(f"\n{'='*60}")
    print(f"📊 Generating Final Metrics for {dataset_name}")
    print(f"   Samples: {len(X)}, Features: {X.shape[1]}, Anomalies: {y.sum()} ({100*y.mean():.2f}%)")
    print("=" * 60)
    
    # Handle NaN values
    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0)
    
    # Split data (80/20 for final evaluation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Model configurations
    models = {
        'Logistic_Regression': {
            'type': 'logistic',
            'C': 0.1
        },
        'Medium_NN': {
            'type': 'neural',
            'hidden_sizes': [128, 64],
            'epochs': 30
        },
        'Large_NN': {
            'type': 'neural',
            'hidden_sizes': [256, 128, 64],
            'epochs': 40
        }
    }
    
    results = []
    
    for model_name, config in models.items():
        print(f"\n  Training {model_name}...")
        
        if config['type'] == 'logistic':
            model = LogisticRegression(C=config.get('C', 0.1), 
                                      class_weight='balanced',
                                      max_iter=1000)
            model.fit(X_train_scaled, y_train)
            
            train_proba = model.predict_proba(X_train_scaled)[:, 1]
            test_proba = model.predict_proba(X_test_scaled)[:, 1]
            num_params = X.shape[1] + 1
            
        elif config['type'] == 'neural' and TORCH_AVAILABLE:
            train_proba, test_proba, num_params = train_neural_network(
                X_train_scaled, y_train, X_test_scaled,
                hidden_sizes=config['hidden_sizes'],
                epochs=config.get('epochs', 50)
            )
            
            if train_proba is None:
                print(f"    Skipped (PyTorch not available)")
                continue
        else:
            continue
        
        # Predictions
        y_train_pred = (train_proba >= 0.5).astype(int)
        y_test_pred = (test_proba >= 0.5).astype(int)
        
        # Metrics
        train_f1 = f1_score(y_train, y_train_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
        precision = precision_score(y_test, y_test_pred, zero_division=0)
        recall = recall_score(y_test, y_test_pred, zero_division=0)
        auroc = roc_auc_score(y_test, test_proba) if len(np.unique(y_test)) > 1 else 0
        
        print(f"    Precision: {precision:.4f}")
        print(f"    Recall: {recall:.4f}")
        print(f"    F1 Score: {test_f1:.4f}")
        print(f"    AUROC: {auroc:.4f}")
        print(f"    Parameters: {num_params:,}")
        
        # Save confusion matrix
        cm_title = f'{dataset_name} - {model_name}\nConfusion Matrix'
        cm_path = output_dir / f'{dataset_name}_{model_name}_confusion_matrix.png'
        cm = plot_confusion_matrix(y_test, y_test_pred, cm_title, cm_path)
        print(f"    Saved: {cm_path.name}")
        
        # Save ROC curve
        roc_title = f'{dataset_name} - {model_name}\nROC Curve'
        roc_path = output_dir / f'{dataset_name}_{model_name}_roc_curve.png'
        plot_roc_curve(y_test, test_proba, roc_title, roc_path)
        print(f"    Saved: {roc_path.name}")
        
        # Store results
        results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Parameters': num_params,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': test_f1,
            'AUROC': auroc,
            'Train_F1': train_f1,
            'Overfit_Gap': train_f1 - test_f1,
            'TN': cm[0, 0],
            'FP': cm[0, 1],
            'FN': cm[1, 0],
            'TP': cm[1, 1]
        })
    
    return results


def create_combined_summary(all_results, output_dir):
    """Create a combined summary visualization"""
    df = pd.DataFrame(all_results)
    
    # Save metrics CSV
    metrics_path = output_dir / 'final_metrics_summary.csv'
    df.to_csv(metrics_path, index=False)
    print(f"\n✅ Saved metrics to {metrics_path}")
    
    # Create comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, dataset in enumerate(df['Dataset'].unique()):
        ax = axes[idx]
        subset = df[df['Dataset'] == dataset]
        
        x = range(len(subset))
        width = 0.25
        
        ax.bar([i - width for i in x], subset['Precision'], width, label='Precision', color='#2ecc71')
        ax.bar([i for i in x], subset['Recall'], width, label='Recall', color='#3498db')
        ax.bar([i + width for i in x], subset['F1_Score'], width, label='F1 Score', color='#e74c3c')
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title(f'{dataset} - Model Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '\n') for m in subset['Model']])
        ax.legend()
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (_, row) in enumerate(subset.iterrows()):
            ax.text(i - width, row['Precision'] + 0.02, f"{row['Precision']:.2f}", ha='center', fontsize=8)
            ax.text(i, row['Recall'] + 0.02, f"{row['Recall']:.2f}", ha='center', fontsize=8)
            ax.text(i + width, row['F1_Score'] + 0.02, f"{row['F1_Score']:.2f}", ha='center', fontsize=8)
    
    plt.tight_layout()
    summary_path = output_dir / 'model_comparison_summary.png'
    plt.savefig(summary_path, dpi=150)
    plt.close()
    print(f"✅ Saved comparison chart to {summary_path}")
    
    return df


def main():
    print("=" * 80)
    print("GENERATING FINAL METRICS AND CONFUSION MATRICES")
    print("For HDFS and BGL Datasets")
    print("=" * 80)
    
    # Paths
    dataset_path = Path(__file__).parent.parent / 'Dataset'
    output_dir = Path(__file__).parent.parent / 'saved_models' / 'final_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # Load and process HDFS
    print("\n📂 Loading HDFS Dataset...")
    X_hdfs, y_hdfs = load_hdfs_v1_data(dataset_path)
    if X_hdfs is not None:
        print(f"  Loaded: {len(X_hdfs)} samples, {X_hdfs.shape[1]} features")
        results = evaluate_and_save(X_hdfs, y_hdfs, 'HDFS', output_dir)
        all_results.extend(results)
    else:
        print("  ❌ Failed to load HDFS data")
    
    # Load and process BGL
    print("\n📂 Loading BGL Dataset...")
    X_bgl, y_bgl = load_bgl_data(dataset_path)
    if X_bgl is not None:
        print(f"  Loaded: {len(X_bgl)} samples, {X_bgl.shape[1]} features")
        results = evaluate_and_save(X_bgl, y_bgl, 'BGL', output_dir)
        all_results.extend(results)
    else:
        print("  ❌ Failed to load BGL data")
    
    # Create combined summary
    if all_results:
        print("\n" + "=" * 80)
        print("📈 CREATING FINAL SUMMARY")
        print("=" * 80)
        
        df = create_combined_summary(all_results, output_dir)
        
        # Print summary table
        print("\n" + "=" * 80)
        print("FINAL RESULTS SUMMARY")
        print("=" * 80)
        print(df.to_string(index=False))
        
        # Save detailed report
        report_path = output_dir / 'final_report.txt'
        with open(report_path, 'w') as f:
            f.write("FINAL METRICS REPORT\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write("=" * 60 + "\n\n")
            
            for dataset in df['Dataset'].unique():
                f.write(f"\n{dataset} DATASET\n")
                f.write("-" * 40 + "\n")
                subset = df[df['Dataset'] == dataset]
                
                for _, row in subset.iterrows():
                    f.write(f"\n{row['Model']}:\n")
                    f.write(f"  Parameters: {row['Parameters']:,}\n")
                    f.write(f"  Precision: {row['Precision']:.4f}\n")
                    f.write(f"  Recall: {row['Recall']:.4f}\n")
                    f.write(f"  F1 Score: {row['F1_Score']:.4f}\n")
                    f.write(f"  AUROC: {row['AUROC']:.4f}\n")
                    f.write(f"  Confusion Matrix: TN={row['TN']}, FP={row['FP']}, FN={row['FN']}, TP={row['TP']}\n")
        
        print(f"\n✅ Report saved to {report_path}")
    
    print("\n" + "=" * 80)
    print("✅ ALL METRICS AND VISUALIZATIONS GENERATED")
    print(f"📁 Output directory: {output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()

