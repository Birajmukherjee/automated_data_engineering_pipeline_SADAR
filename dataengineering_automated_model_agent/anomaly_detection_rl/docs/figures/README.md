# Thesis Figures

This document provides the mapping of figures referenced in the Final Thesis Report to their actual file locations.

## Architecture Diagrams (To Be Created)

The following architecture diagrams need to be created and placed in `docs/figures/`:

| Figure | Description | Suggested Tool | File Name |
|--------|-------------|----------------|-----------|
| **Figure 1.1** | SADAR System Architecture Overview | Draw.io, Lucidchart, Excalidraw | `sadar_system_architecture.png` |
| **Figure 3.2** | Neural Network Architecture (Medium NN) | Draw.io, Lucidchart | `neural_network_architecture.png` |
| **Figure 3.3** | DQN Agent Architecture | Draw.io, Lucidchart | `dqn_agent_architecture.png` |
| **Figure 3.4** | SADAR Data Flow Pipeline | Draw.io, Lucidchart | `sadar_data_flow.png` |

### Architecture Diagram Specifications

#### Figure 1.1: SADAR System Architecture Overview
Components to include:
```
┌─────────────────────────────────────────────────────────────────────┐
│                     SADAR System Architecture                        │
├─────────────┬──────────────────┬──────────────────┬─────────────────┤
│ Data Layer  │ Detection Layer  │   RCA Layer      │ Remediation     │
├─────────────┼──────────────────┼──────────────────┼─────────────────┤
│ Raw Logs    │ Logistic Reg     │ Effect Size      │ DQN Agent       │
│ HDFS/BGL    │ Medium NN        │ Analysis         │ 6 Actions       │
│ Preprocessing│ (~10K params)   │ (Cohen's d)      │ Policy Learning │
└─────────────┴──────────────────┴──────────────────┴─────────────────┘
                           ↓ Feedback Loop ↑
```

#### Figure 3.2: Neural Network Architecture (Medium NN)
Components to include:
- Input Layer: n features (29 for HDFS, 5 for BGL)
- Dense Layer 1: 128 units, ReLU, BatchNorm, Dropout(0.3)
- Dense Layer 2: 64 units, ReLU, BatchNorm, Dropout(0.3)
- Output Layer: 1 unit, Sigmoid
- Total: ~10,000 parameters

#### Figure 3.3: DQN Agent Architecture
Components to include:
- State Input: 30 features (29 events + anomaly score)
- Dense Layer 1: 128 units, ReLU
- Dense Layer 2: 64 units, ReLU
- Output: 6 Q-values (one per action)
- Experience Replay Buffer
- Target Network (for stability)

#### Figure 3.4: SADAR Data Flow Pipeline
Flow to show:
```
Raw Logs → Log Parsing → Event Count Vectors → StandardScaler →
→ Anomaly Detection Model → Anomaly Score →
→ Effect Size RCA → Root Cause Ranking →
→ DQN Agent → Action Selection → Remediation Execution
                    ↓
              Feedback Loop (System State Update)
```

---

## Available Figures (Generated from Experiments)

All experimental figures are stored in the `saved_models/` directory:

### Anomaly Detection Figures
| Figure | Description | Path |
|--------|-------------|------|
| HDFS High Performance Comparison | Comparison of models (LogReg, RF, GB) | `saved_models/ffad_hdfs_results/hdfs_high_perf_comparison.png` |
| HDFS High Performance Confusion Matrix | Final model confusion matrix | `saved_models/ffad_hdfs_results/hdfs_high_perf_confusion.png` |
| HDFS High Performance ROC Curve | ROC curve with AUROC | `saved_models/ffad_hdfs_results/hdfs_high_perf_roc.png` |
| FFAD Training Curves | GNN training progression (showing collapse) | `saved_models/ffad_hdfs_results/ffad_hdfs_training_curves.png` |
| FFAD Score Distribution | Anomaly score distribution | `saved_models/ffad_hdfs_results/ffad_hdfs_score_distribution.png` |
| FFAD Confusion Matrix | FFAD model confusion matrix | `saved_models/ffad_hdfs_results/ffad_hdfs_confusion_matrix.png` |
| FFAD ROC Curve | FFAD ROC curve | `saved_models/ffad_hdfs_results/ffad_hdfs_roc_curve.png` |

### Root Cause Analysis Figures
| Figure | Description | Path |
|--------|-------------|------|
| HDFS Root Causes Chart | Effect size analysis ranking | `saved_models/rca_hdfs_results/hdfs_root_causes_chart.png` |
| HDFS Feature Distributions | Event distribution analysis | `saved_models/rca_hdfs_results/hdfs_feature_distributions.png` |
| HDFS Causal Matrix | Causal relationships matrix | `saved_models/rca_hdfs_results/hdfs_causal_matrix.png` |

### Remediation Figures
| Figure | Description | Path |
|--------|-------------|------|
| Remediation Training Curves | DQN learning curves | `saved_models/remediation_hdfs_results/remediation_training_curves.png` |
| Remediation Action Distribution | Action policy pie chart | `saved_models/remediation_hdfs_results/remediation_action_distribution.png` |
| Remediation Performance Summary | Summary metrics | `saved_models/remediation_hdfs_results/remediation_performance_summary.png` |

### Multi-Dataset Results (Final Results)
| Figure | Description | Path |
|--------|-------------|------|
| Model Comparison Summary | All models on HDFS and BGL | `saved_models/final_results/model_comparison_summary.png` |
| HDFS Logistic Regression Confusion | LR confusion matrix on HDFS | `saved_models/final_results/HDFS_Logistic_Regression_confusion_matrix.png` |
| HDFS Medium NN Confusion | Medium NN confusion matrix on HDFS | `saved_models/final_results/HDFS_Medium_NN_confusion_matrix.png` |
| HDFS Large NN Confusion | Large NN confusion matrix on HDFS | `saved_models/final_results/HDFS_Large_NN_confusion_matrix.png` |
| BGL Logistic Regression Confusion | LR confusion matrix on BGL | `saved_models/final_results/BGL_Logistic_Regression_confusion_matrix.png` |
| BGL Medium NN Confusion | Medium NN confusion matrix on BGL | `saved_models/final_results/BGL_Medium_NN_confusion_matrix.png` |
| BGL Large NN Confusion | Large NN confusion matrix on BGL | `saved_models/final_results/BGL_Large_NN_confusion_matrix.png` |

---

## To Copy Figures to This Folder

Run the following commands in terminal:

```bash
cd /Users/biraj.mukherjee/Documents/Local_github/dataengineering_automated_model_agent/anomaly_detection_rl

# Anomaly Detection
cp saved_models/ffad_hdfs_results/hdfs_high_perf_comparison.png docs/figures/
cp saved_models/ffad_hdfs_results/hdfs_high_perf_confusion.png docs/figures/
cp saved_models/ffad_hdfs_results/hdfs_high_perf_roc.png docs/figures/
cp saved_models/ffad_hdfs_results/ffad_hdfs_training_curves.png docs/figures/

# RCA
cp saved_models/rca_hdfs_results/hdfs_root_causes_chart.png docs/figures/
cp saved_models/rca_hdfs_results/hdfs_feature_distributions.png docs/figures/

# Remediation
cp saved_models/remediation_hdfs_results/remediation_training_curves.png docs/figures/
cp saved_models/remediation_hdfs_results/remediation_action_distribution.png docs/figures/
cp saved_models/remediation_hdfs_results/remediation_performance_summary.png docs/figures/

# Multi-Dataset Results
cp saved_models/final_results/model_comparison_summary.png docs/figures/
cp saved_models/final_results/*.png docs/figures/
```

---

## Figure Naming Convention for Thesis

When copying for the thesis document, rename as:
- `Figure_1.1_SADAR_System_Architecture.png` (to be created)
- `Figure_3.1_HDFS_Event_Distribution.png`
- `Figure_3.2_Neural_Network_Architecture.png` (to be created)
- `Figure_3.3_DQN_Agent_Architecture.png` (to be created)
- `Figure_3.4_SADAR_Data_Flow.png` (to be created)
- `Figure_4.1_Training_Progression_GNN_Collapse.png`
- `Figure_4.2_Model_Performance_Comparison.png`
- `Figure_4.3_Confusion_Matrix_Final_Model.png`
- `Figure_4.4_ROC_Curve_Final_Model.png`
- `Figure_4.5_Effect_Size_Analysis_RCA.png`
- `Figure_4.6_DQN_Training_Curves.png`
- `Figure_4.7_Remediation_Action_Distribution.png`
- `Figure_4.8_Remediation_Performance_Summary.png`
