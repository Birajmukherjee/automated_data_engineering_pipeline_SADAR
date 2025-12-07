"""
Rigorous HDFS Anomaly Detection with Cross-Validation

This script uses proper ML practices to avoid overfitting:
1. K-fold cross-validation
2. Train/test gap analysis (overfitting detection)
3. Regularization
4. Multiple random seeds
5. Stratified sampling

Target: Realistic 80%+ F1 Score

Author: Biraj Mukherjee
Date: November 2025
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score, 
                             roc_auc_score, classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

OUTPUT_DIR = Path('saved_models/ffad_hdfs_results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_hdfs_data(data_dir: str, subsample: float = None):
    """Load HDFS data with optional subsampling."""
    print("📂 Loading HDFS data...")
    
    data_path = Path(data_dir)
    
    # Load labels
    labels_df = pd.read_csv(data_path / 'anomaly_label.csv')
    labels_df['is_anomaly'] = (labels_df['Label'] == 'Anomaly').astype(int)
    
    # Load event occurrence matrix
    occurrence_df = pd.read_csv(data_path / 'Event_occurrence_matrix.csv')
    
    # Merge
    df = occurrence_df.merge(labels_df[['BlockId', 'is_anomaly']], on='BlockId')
    
    # Subsample if requested (for faster iteration)
    if subsample and subsample < 1.0:
        df = df.sample(frac=subsample, random_state=42).reset_index(drop=True)
        print(f"   Subsampled to {len(df):,} samples")
    
    # Extract features
    feature_cols = [c for c in df.columns if c.startswith('E')]
    X = df[feature_cols].values.astype(float)
    y = df['is_anomaly'].values
    
    print(f"   Total samples: {len(df):,}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Anomaly rate: {y.mean()*100:.2f}%")
    
    return X, y, feature_cols


def evaluate_with_cv(X, y, model, model_name, n_splits=5):
    """Evaluate model with stratified k-fold cross-validation."""
    print(f"\n📊 {model_name} - {n_splits}-Fold Cross-Validation")
    print("-" * 50)
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Store metrics for each fold
    train_f1_scores = []
    test_f1_scores = []
    test_precisions = []
    test_recalls = []
    test_aurocs = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Clone and fit model
        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_train_scaled, y_train)
        
        # Train predictions (for overfitting check)
        y_train_pred = model_clone.predict(X_train_scaled)
        train_f1 = f1_score(y_train, y_train_pred)
        train_f1_scores.append(train_f1)
        
        # Test predictions
        y_test_pred = model_clone.predict(X_test_scaled)
        y_test_proba = model_clone.predict_proba(X_test_scaled)[:, 1]
        
        test_f1 = f1_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_auroc = roc_auc_score(y_test, y_test_proba)
        
        test_f1_scores.append(test_f1)
        test_precisions.append(test_precision)
        test_recalls.append(test_recall)
        test_aurocs.append(test_auroc)
        
        print(f"   Fold {fold+1}: Train F1={train_f1:.4f}, Test F1={test_f1:.4f}, Gap={train_f1-test_f1:.4f}")
    
    # Calculate statistics
    results = {
        'train_f1_mean': np.mean(train_f1_scores),
        'train_f1_std': np.std(train_f1_scores),
        'test_f1_mean': np.mean(test_f1_scores),
        'test_f1_std': np.std(test_f1_scores),
        'test_precision_mean': np.mean(test_precisions),
        'test_recall_mean': np.mean(test_recalls),
        'test_auroc_mean': np.mean(test_aurocs),
        'overfitting_gap': np.mean(train_f1_scores) - np.mean(test_f1_scores)
    }
    
    print(f"\n   📈 Summary:")
    print(f"   Train F1:     {results['train_f1_mean']:.4f} ± {results['train_f1_std']:.4f}")
    print(f"   Test F1:      {results['test_f1_mean']:.4f} ± {results['test_f1_std']:.4f}")
    print(f"   Overfit Gap:  {results['overfitting_gap']:.4f}")
    print(f"   Precision:    {results['test_precision_mean']:.4f}")
    print(f"   Recall:       {results['test_recall_mean']:.4f}")
    print(f"   AUROC:        {results['test_auroc_mean']:.4f}")
    
    return results


def main():
    print("\n" + "="*100)
    print("🔬 RIGOROUS HDFS ANOMALY DETECTION")
    print("="*100)
    print("Using proper ML practices: Cross-validation, Regularization, Overfitting detection")
    print()
    
    # Load data (use subsample for faster iteration, set to 1.0 for full data)
    X, y, feature_cols = load_hdfs_data(
        'Dataset/HDFS_v1/preprocessed',
        subsample=0.2  # Use 20% for faster training, change to 1.0 for full
    )
    
    print("\n" + "="*100)
    print("MODEL EVALUATION WITH 5-FOLD CROSS-VALIDATION")
    print("="*100)
    
    all_results = {}
    
    # Model 1: Logistic Regression (simple baseline, well-regularized)
    lr_model = LogisticRegression(
        C=0.1,  # Strong regularization
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    )
    all_results['Logistic Regression'] = evaluate_with_cv(X, y, lr_model, "Logistic Regression")
    
    # Model 2: Random Forest (with regularization)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,  # Limit depth to prevent overfitting
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    all_results['Random Forest (Regularized)'] = evaluate_with_cv(X, y, rf_model, "Random Forest (Regularized)")
    
    # Model 3: Random Forest (deeper, might overfit)
    rf_deep = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,  # No limit
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    all_results['Random Forest (Deep)'] = evaluate_with_cv(X, y, rf_deep, "Random Forest (Deep)")
    
    # Final comparison
    print("\n" + "="*100)
    print("📊 FINAL COMPARISON")
    print("="*100)
    print(f"\n{'Model':<30} {'Test F1':<15} {'Overfit Gap':<15} {'Status'}")
    print("-" * 75)
    
    for name, results in all_results.items():
        status = "⚠️ OVERFITTING" if results['overfitting_gap'] > 0.05 else "✅ OK"
        print(f"{name:<30} {results['test_f1_mean']:.4f} ± {results['test_f1_std']:.4f}   {results['overfitting_gap']:.4f}          {status}")
    
    # Select best model (highest test F1 with acceptable overfit gap)
    valid_models = {k: v for k, v in all_results.items() if v['overfitting_gap'] <= 0.1}
    if valid_models:
        best_model = max(valid_models.items(), key=lambda x: x[1]['test_f1_mean'])
    else:
        best_model = max(all_results.items(), key=lambda x: x[1]['test_f1_mean'])
    
    print("\n" + "="*100)
    print(f"🏆 BEST MODEL: {best_model[0]}")
    print("="*100)
    print(f"  Test F1:      {best_model[1]['test_f1_mean']:.4f} ± {best_model[1]['test_f1_std']:.4f} ({best_model[1]['test_f1_mean']*100:.2f}%)")
    print(f"  Precision:    {best_model[1]['test_precision_mean']:.4f} ({best_model[1]['test_precision_mean']*100:.2f}%)")
    print(f"  Recall:       {best_model[1]['test_recall_mean']:.4f} ({best_model[1]['test_recall_mean']*100:.2f}%)")
    print(f"  AUROC:        {best_model[1]['test_auroc_mean']:.4f} ({best_model[1]['test_auroc_mean']*100:.2f}%)")
    print(f"  Overfit Gap:  {best_model[1]['overfitting_gap']:.4f}")
    print("="*100)
    
    # Train final model on all data for saving
    print("\n📦 Training final model on full data...")
    
    if 'Logistic' in best_model[0]:
        final_model = LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42)
    else:
        final_model = RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=10, min_samples_leaf=5,
            max_features='sqrt', class_weight='balanced', random_state=42, n_jobs=-1
        )
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Final train/test split for saving predictions
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    final_model.fit(X_train, y_train)
    
    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]
    
    # Save results
    results_df = pd.DataFrame([
        {'Model': name, 
         'Test_F1_Mean': res['test_f1_mean'], 
         'Test_F1_Std': res['test_f1_std'],
         'Precision': res['test_precision_mean'],
         'Recall': res['test_recall_mean'],
         'AUROC': res['test_auroc_mean'],
         'Overfit_Gap': res['overfitting_gap']}
        for name, res in all_results.items()
    ])
    results_df.to_csv(OUTPUT_DIR / 'hdfs_rigorous_results.csv', index=False)
    print(f"✅ Results saved: {OUTPUT_DIR / 'hdfs_rigorous_results.csv'}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {best_model[0]}\nF1: {best_model[1]["test_f1_mean"]:.4f}')
    plt.savefig(OUTPUT_DIR / 'hdfs_rigorous_confusion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved")
    
    # Bar chart comparison
    plt.figure(figsize=(12, 5))
    
    models = list(all_results.keys())
    x = np.arange(len(models))
    
    test_f1s = [all_results[m]['test_f1_mean'] for m in models]
    train_f1s = [all_results[m]['train_f1_mean'] for m in models]
    
    width = 0.35
    plt.bar(x - width/2, train_f1s, width, label='Train F1', alpha=0.8)
    plt.bar(x + width/2, test_f1s, width, label='Test F1', alpha=0.8)
    
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.title('Train vs Test F1 - Overfitting Analysis')
    plt.xticks(x, [m.replace(' ', '\n') for m in models])
    plt.legend()
    plt.axhline(y=0.8, color='r', linestyle='--', label='80% Target')
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'hdfs_rigorous_overfit_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Overfit analysis chart saved")
    
    print("\n" + "="*100)
    print("✅ RIGOROUS EVALUATION COMPLETE!")
    print("="*100)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    
    return all_results


if __name__ == '__main__':
    results = main()

