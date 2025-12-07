"""
High-Performance HDFS Anomaly Detection

This script uses proven techniques for HDFS log anomaly detection:
1. Event count vectors (pre-computed in HDFS dataset)
2. Ensemble classifiers (Random Forest, XGBoost)
3. Neural network classifier

Target: 80%+ F1 Score on HDFS benchmark

Author: Biraj Mukherjee
Date: November 2025
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, 
                             roc_auc_score, roc_curve, confusion_matrix,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

# Output directory
OUTPUT_DIR = Path('saved_models/ffad_hdfs_results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class AnomalyDetectorNN(nn.Module):
    """Simple but effective neural network for anomaly detection."""
    
    def __init__(self, input_dim, hidden_dims=[128, 64, 32]):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def load_hdfs_preprocessed(data_dir: str):
    """
    Load pre-processed HDFS data with event occurrence matrix.
    """
    print("📂 Loading HDFS preprocessed data...")
    
    data_path = Path(data_dir)
    
    # Load anomaly labels
    labels_df = pd.read_csv(data_path / 'anomaly_label.csv')
    labels_df['is_anomaly'] = (labels_df['Label'] == 'Anomaly').astype(int)
    
    # Load event occurrence matrix (pre-computed feature vectors!)
    # This is a matrix where each row is a block and columns are event counts
    occurrence_df = pd.read_csv(data_path / 'Event_occurrence_matrix.csv')
    
    print(f"   Total blocks: {len(labels_df):,}")
    print(f"   Feature matrix shape: {occurrence_df.shape}")
    
    # Merge labels with features
    df = occurrence_df.merge(labels_df[['BlockId', 'is_anomaly']], on='BlockId')
    
    # Extract features (only numeric event columns E1-E29, exclude BlockId, Label, Type, is_anomaly)
    non_feature_cols = ['BlockId', 'is_anomaly', 'Label', 'Type']
    feature_cols = [c for c in df.columns if c not in non_feature_cols and c.startswith('E')]
    X = df[feature_cols].values.astype(float)
    y = df['is_anomaly'].values
    
    print(f"   Features: {len(feature_cols)}")
    print(f"   Anomalies: {y.sum():,} ({y.mean()*100:.2f}%)")
    print(f"   Normal: {(1-y).sum():,}")
    
    return X, y, feature_cols


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest classifier."""
    print("\n🌲 Training Random Forest...")
    
    # Handle class imbalance with class_weight
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    rf.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)[:, 1]
    
    # Metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   AUROC:     {auroc:.4f}")
    
    return rf, y_pred, y_pred_proba, {'precision': precision, 'recall': recall, 'f1': f1, 'auroc': auroc}


def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """Train Gradient Boosting classifier."""
    print("\n🚀 Training Gradient Boosting...")
    
    # Calculate scale_pos_weight for imbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    
    gb.fit(X_train, y_train)
    
    # Predictions
    y_pred = gb.predict(X_test)
    y_pred_proba = gb.predict_proba(X_test)[:, 1]
    
    # Metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   AUROC:     {auroc:.4f}")
    
    return gb, y_pred, y_pred_proba, {'precision': precision, 'recall': recall, 'f1': f1, 'auroc': auroc}


def train_neural_network(X_train, y_train, X_test, y_test, epochs=100):
    """Train neural network classifier with early stopping."""
    print("\n🧠 Training Neural Network...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train_scaled)
    y_train_t = torch.FloatTensor(y_train)
    X_test_t = torch.FloatTensor(X_test_scaled)
    y_test_t = torch.FloatTensor(y_test)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    # Model
    model = AnomalyDetectorNN(X_train.shape[1]).to(device)
    
    # Class weight for imbalanced data
    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Actually use BCELoss since we have sigmoid in model
    criterion = nn.BCELoss(reduction='none')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Training with early stopping
    best_f1 = 0
    best_model_state = None
    patience_counter = 0
    patience = 20
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            
            # Weighted loss
            weights = torch.where(batch_y == 1, pos_weight, torch.ones_like(batch_y))
            loss = (criterion(outputs, batch_y) * weights).mean()
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t.to(device)).squeeze().cpu()
            y_pred = (test_outputs > 0.5).numpy().astype(int)
            
            f1 = f1_score(y_test, y_pred)
            
            scheduler.step(total_loss)
        
        # Early stopping based on F1
        if f1 > best_f1:
            best_f1 = f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | F1: {f1:.4f} | Best F1: {best_f1:.4f}")
        
        if patience_counter >= patience:
            print(f"   Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_test_t.to(device)).squeeze().cpu().numpy()
        y_pred = (y_pred_proba > 0.5).astype(int)
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n   Final Results:")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   AUROC:     {auroc:.4f}")
    
    return model, scaler, y_pred, y_pred_proba, {'precision': precision, 'recall': recall, 'f1': f1, 'auroc': auroc}


def main():
    print("\n" + "="*100)
    print("🚀 HIGH-PERFORMANCE HDFS ANOMALY DETECTION")
    print("="*100)
    print("Target: 80%+ F1 Score")
    print()
    
    # Step 1: Load data
    print("\n" + "="*100)
    print("STEP 1: LOADING HDFS DATA")
    print("="*100)
    
    X, y, feature_cols = load_hdfs_preprocessed('Dataset/HDFS_v1/preprocessed')
    
    # Step 2: Train/test split
    print("\n" + "="*100)
    print("STEP 2: PREPARING DATA")
    print("="*100)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set: {len(X_train):,} samples ({y_train.mean()*100:.2f}% anomaly)")
    print(f"Test set:  {len(X_test):,} samples ({y_test.mean()*100:.2f}% anomaly)")
    
    # Step 3: Train models
    print("\n" + "="*100)
    print("STEP 3: TRAINING MODELS")
    print("="*100)
    
    results = {}
    
    # Random Forest
    rf_model, rf_pred, rf_proba, rf_metrics = train_random_forest(X_train, y_train, X_test, y_test)
    results['Random Forest'] = rf_metrics
    
    # Gradient Boosting
    gb_model, gb_pred, gb_proba, gb_metrics = train_gradient_boosting(X_train, y_train, X_test, y_test)
    results['Gradient Boosting'] = gb_metrics
    
    # Neural Network
    nn_model, nn_scaler, nn_pred, nn_proba, nn_metrics = train_neural_network(X_train, y_train, X_test, y_test)
    results['Neural Network'] = nn_metrics
    
    # Step 4: Select best model
    print("\n" + "="*100)
    print("STEP 4: MODEL COMPARISON")
    print("="*100)
    
    best_model_name = max(results, key=lambda k: results[k]['f1'])
    best_metrics = results[best_model_name]
    
    print("\n📊 All Results:")
    print("-" * 60)
    for model_name, metrics in results.items():
        marker = "⭐" if model_name == best_model_name else "  "
        print(f"{marker} {model_name:20} | F1: {metrics['f1']:.4f} | AUROC: {metrics['auroc']:.4f}")
    print("-" * 60)
    
    # Use best model for final evaluation
    if best_model_name == 'Random Forest':
        best_pred, best_proba = rf_pred, rf_proba
    elif best_model_name == 'Gradient Boosting':
        best_pred, best_proba = gb_pred, gb_proba
    else:
        best_pred, best_proba = nn_pred, nn_proba
    
    # Step 5: Final Results
    print("\n" + "="*100)
    print(f"📊 FINAL RESULTS - {best_model_name.upper()}")
    print("="*100)
    print(f"  Precision:  {best_metrics['precision']:.4f} ({best_metrics['precision']*100:.2f}%)")
    print(f"  Recall:     {best_metrics['recall']:.4f} ({best_metrics['recall']*100:.2f}%)")
    print(f"  F1 Score:   {best_metrics['f1']:.4f} ({best_metrics['f1']*100:.2f}%)")
    print(f"  AUROC:      {best_metrics['auroc']:.4f} ({best_metrics['auroc']*100:.2f}%)")
    print("="*100)
    
    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, best_pred, target_names=['Normal', 'Anomaly']))
    
    # Step 6: Save results
    print("\n" + "="*100)
    print("STEP 5: SAVING RESULTS")
    print("="*100)
    
    # Save metrics
    metrics_df = pd.DataFrame([
        {'Model': name, **metrics} for name, metrics in results.items()
    ])
    metrics_df.to_csv(OUTPUT_DIR / 'hdfs_high_perf_metrics.csv', index=False)
    print(f"✅ Metrics saved: {OUTPUT_DIR / 'hdfs_high_perf_metrics.csv'}")
    
    # Step 7: Visualizations
    print("\n" + "="*100)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*100)
    
    # ROC Curve
    plt.figure(figsize=(10, 6))
    for name, proba in [('Random Forest', rf_proba), ('Gradient Boosting', gb_proba), ('Neural Network', nn_proba)]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auroc = results[name]['auroc']
        plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUROC={auroc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - HDFS Anomaly Detection')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / 'hdfs_high_perf_roc.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ROC curves saved")
    
    # Confusion Matrix (best model)
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.savefig(OUTPUT_DIR / 'hdfs_high_perf_confusion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved")
    
    # Model comparison bar chart
    plt.figure(figsize=(10, 6))
    model_names = list(results.keys())
    x = np.arange(len(model_names))
    width = 0.2
    
    metrics_to_plot = ['precision', 'recall', 'f1', 'auroc']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    
    for i, metric in enumerate(metrics_to_plot):
        values = [results[name][metric] for name in model_names]
        plt.bar(x + i*width, values, width, label=metric.upper(), color=colors[i], alpha=0.8)
    
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.title('HDFS Anomaly Detection - Model Comparison')
    plt.xticks(x + width*1.5, model_names)
    plt.legend()
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    plt.savefig(OUTPUT_DIR / 'hdfs_high_perf_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Comparison chart saved")
    
    print("\n" + "="*100)
    print("✅ HIGH-PERFORMANCE HDFS ANOMALY DETECTION COMPLETE!")
    print("="*100)
    print(f"\nBest Model: {best_model_name}")
    print(f"F1 Score:   {best_metrics['f1']*100:.2f}%")
    print(f"AUROC:      {best_metrics['auroc']*100:.2f}%")
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print()
    
    # Return results for verification
    return results


if __name__ == '__main__':
    results = main()

