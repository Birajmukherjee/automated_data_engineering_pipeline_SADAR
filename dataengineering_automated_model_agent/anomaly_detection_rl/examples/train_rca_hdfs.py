"""
RCA Training on HDFS Dataset

Train Root Cause Analysis using HDFS event occurrence features.
Consistent with the high-performance anomaly detection results.

Author: Biraj Mukherjee
Date: November 2025
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

OUTPUT_DIR = Path('saved_models/rca_hdfs_results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_hdfs_for_rca(data_dir: str, subsample: float = 0.1):
    """Load HDFS data and prepare for RCA analysis."""
    print("📂 Loading HDFS data for RCA...")
    
    data_path = Path(data_dir)
    
    # Load labels
    labels_df = pd.read_csv(data_path / 'anomaly_label.csv')
    labels_df['is_anomaly'] = (labels_df['Label'] == 'Anomaly').astype(int)
    
    # Load event occurrence matrix
    occurrence_df = pd.read_csv(data_path / 'Event_occurrence_matrix.csv')
    
    # Merge
    df = occurrence_df.merge(labels_df[['BlockId', 'is_anomaly']], on='BlockId')
    
    # Subsample
    if subsample and subsample < 1.0:
        df = df.sample(frac=subsample, random_state=42).reset_index(drop=True)
    
    # Get event columns (these are like "metrics" for RCA)
    event_cols = [c for c in df.columns if c.startswith('E')]
    
    print(f"   Samples: {len(df):,}")
    print(f"   Event types (metrics): {len(event_cols)}")
    print(f"   Anomaly rate: {df['is_anomaly'].mean()*100:.2f}%")
    
    return df, event_cols


def compute_granger_causality_simple(data: np.ndarray, col_names: list, max_lag: int = 2):
    """
    Simplified Granger causality using correlation-based approach.
    """
    print("\n🔍 Computing causal relationships...")
    
    n_vars = data.shape[1]
    causal_matrix = np.zeros((n_vars, n_vars))
    
    # Compute lagged correlations as a proxy for Granger causality
    for i in range(n_vars):
        for j in range(n_vars):
            if i != j:
                # Correlation between X_t-1 and Y_t
                x_lagged = data[:-max_lag, i]
                y_current = data[max_lag:, j]
                
                if len(x_lagged) > 10:
                    corr = np.corrcoef(x_lagged, y_current)[0, 1]
                    causal_matrix[i, j] = abs(corr) if not np.isnan(corr) else 0
    
    # Filter significant relationships (correlation > 0.1)
    causal_edges = []
    for i in range(n_vars):
        for j in range(n_vars):
            if causal_matrix[i, j] > 0.1:
                causal_edges.append((col_names[i], col_names[j], causal_matrix[i, j]))
    
    # Sort by strength
    causal_edges.sort(key=lambda x: x[2], reverse=True)
    
    print(f"   Found {len(causal_edges)} causal relationships")
    
    return causal_matrix, causal_edges[:20]  # Top 20


def identify_root_causes(data: np.ndarray, labels: np.ndarray, col_names: list):
    """
    Identify root causes by analyzing which features differ most between normal and anomaly.
    """
    print("\n🎯 Identifying root causes...")
    
    normal_data = data[labels == 0]
    anomaly_data = data[labels == 1]
    
    root_causes = []
    
    for i, col in enumerate(col_names):
        normal_mean = normal_data[:, i].mean()
        anomaly_mean = anomaly_data[:, i].mean()
        normal_std = normal_data[:, i].std() + 1e-8
        
        # Z-score of difference
        z_score = abs(anomaly_mean - normal_mean) / normal_std
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((normal_data[:, i].var() + anomaly_data[:, i].var()) / 2) + 1e-8
        effect_size = abs(anomaly_mean - normal_mean) / pooled_std
        
        root_causes.append({
            'feature': col,
            'normal_mean': normal_mean,
            'anomaly_mean': anomaly_mean,
            'z_score': z_score,
            'effect_size': effect_size,
            'direction': 'increase' if anomaly_mean > normal_mean else 'decrease'
        })
    
    # Sort by effect size
    root_causes.sort(key=lambda x: x['effect_size'], reverse=True)
    
    return root_causes


def main():
    print("\n" + "="*100)
    print("🔬 ROOT CAUSE ANALYSIS ON HDFS DATASET")
    print("="*100)
    print()
    
    # Load data
    df, event_cols = load_hdfs_for_rca(
        'Dataset/HDFS_v1/preprocessed',
        subsample=0.2  # 20% for faster analysis
    )
    
    # Prepare data
    X = df[event_cols].values.astype(float)
    y = df['is_anomaly'].values
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Step 1: Identify Root Causes
    print("\n" + "="*100)
    print("STEP 1: ROOT CAUSE IDENTIFICATION")
    print("="*100)
    
    root_causes = identify_root_causes(X, y, event_cols)
    
    print("\n📊 Top 10 Root Causes (by effect size):")
    print("-" * 70)
    for i, rc in enumerate(root_causes[:10]):
        print(f"   {i+1}. {rc['feature']:10} | Effect: {rc['effect_size']:.4f} | "
              f"Direction: {rc['direction']:8} | Z-score: {rc['z_score']:.2f}")
    
    # Step 2: Causal Structure Learning
    print("\n" + "="*100)
    print("STEP 2: CAUSAL STRUCTURE LEARNING")
    print("="*100)
    
    # Use top 10 most important features for causal analysis
    top_features = [rc['feature'] for rc in root_causes[:10]]
    top_indices = [event_cols.index(f) for f in top_features]
    X_top = X_scaled[:, top_indices]
    
    causal_matrix, causal_edges = compute_granger_causality_simple(X_top, top_features)
    
    print("\n🔗 Top Causal Relationships:")
    print("-" * 50)
    for src, dst, strength in causal_edges[:10]:
        print(f"   {src:10} → {dst:10} (strength: {strength:.4f})")
    
    # Step 3: Generate Report
    print("\n" + "="*100)
    print("STEP 3: GENERATING REPORT")
    print("="*100)
    
    # Save root causes
    rc_df = pd.DataFrame(root_causes[:15])
    rc_df.to_csv(OUTPUT_DIR / 'hdfs_root_causes.csv', index=False)
    print(f"✅ Root causes saved: {OUTPUT_DIR / 'hdfs_root_causes.csv'}")
    
    # Save report
    report = f"""
================================================================================
ROOT CAUSE ANALYSIS REPORT - HDFS DATASET
================================================================================

Dataset: HDFS_v1 (LogHub benchmark)
Samples analyzed: {len(df):,}
Anomaly rate: {y.mean()*100:.2f}%
Features analyzed: {len(event_cols)} event types

--------------------------------------------------------------------------------
TOP 5 ROOT CAUSES
--------------------------------------------------------------------------------
"""
    for i, rc in enumerate(root_causes[:5]):
        report += f"""
{i+1}. {rc['feature']}
   - Effect Size: {rc['effect_size']:.4f}
   - Direction: {rc['direction']} during anomaly
   - Normal mean: {rc['normal_mean']:.4f}
   - Anomaly mean: {rc['anomaly_mean']:.4f}
"""
    
    report += f"""
--------------------------------------------------------------------------------
CAUSAL RELATIONSHIPS
--------------------------------------------------------------------------------
"""
    for src, dst, strength in causal_edges[:10]:
        report += f"   {src} → {dst} (strength: {strength:.4f})\n"
    
    report += """
================================================================================
INTERPRETATION
================================================================================
The analysis identifies which HDFS event types are most strongly associated
with anomalous blocks. Events with high effect sizes indicate that their
occurrence frequency significantly differs between normal and anomalous blocks.

This helps operators understand:
1. Which events are early warning signs of problems
2. The causal chain leading to failures
3. Where to focus remediation efforts
================================================================================
"""
    
    with open(OUTPUT_DIR / 'hdfs_rca_report.txt', 'w') as f:
        f.write(report)
    print(f"✅ Report saved: {OUTPUT_DIR / 'hdfs_rca_report.txt'}")
    
    # Step 4: Visualizations
    print("\n" + "="*100)
    print("STEP 4: GENERATING VISUALIZATIONS")
    print("="*100)
    
    # 1. Root cause bar chart
    plt.figure(figsize=(12, 6))
    top_rc = root_causes[:10]
    features = [rc['feature'] for rc in top_rc]
    effects = [rc['effect_size'] for rc in top_rc]
    colors = ['red' if rc['direction'] == 'increase' else 'blue' for rc in top_rc]
    
    plt.barh(features, effects, color=colors, alpha=0.7)
    plt.xlabel('Effect Size (Cohen\'s d)')
    plt.ylabel('Event Type')
    plt.title('HDFS Root Cause Analysis - Top 10 Contributing Events')
    plt.gca().invert_yaxis()
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', alpha=0.7, label='Increases in anomaly'),
                      Patch(facecolor='blue', alpha=0.7, label='Decreases in anomaly')]
    plt.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'hdfs_root_causes_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Root causes chart saved")
    
    # 2. Causal heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(causal_matrix, xticklabels=top_features, yticklabels=top_features,
                cmap='YlOrRd', annot=True, fmt='.2f')
    plt.title('Causal Relationship Matrix (Top 10 Features)')
    plt.xlabel('Effect')
    plt.ylabel('Cause')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'hdfs_causal_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Causal matrix saved")
    
    # 3. Feature distribution comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, rc in enumerate(root_causes[:6]):
        ax = axes[i]
        feature = rc['feature']
        idx = event_cols.index(feature)
        
        normal_vals = X[y == 0, idx]
        anomaly_vals = X[y == 1, idx]
        
        ax.hist(normal_vals, bins=30, alpha=0.5, label='Normal', density=True)
        ax.hist(anomaly_vals, bins=30, alpha=0.5, label='Anomaly', density=True)
        ax.set_title(f'{feature}\n(Effect: {rc["effect_size"]:.3f})')
        ax.legend()
        ax.set_xlabel('Count')
        ax.set_ylabel('Density')
    
    plt.suptitle('Event Distribution: Normal vs Anomaly', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'hdfs_feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Feature distributions saved")
    
    # Final summary
    print("\n" + "="*100)
    print("✅ RCA ANALYSIS ON HDFS COMPLETE!")
    print("="*100)
    print(f"\nTop Root Cause: {root_causes[0]['feature']} (effect: {root_causes[0]['effect_size']:.4f})")
    print(f"Results saved to: {OUTPUT_DIR}")
    print()
    
    return root_causes, causal_edges


if __name__ == '__main__':
    root_causes, causal_edges = main()

