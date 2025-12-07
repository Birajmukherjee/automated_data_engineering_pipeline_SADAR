# Submilestones for Final Thesis Report

## Autonomous AI Agent for Data Engineering Pipeline

**Student**: Biraj Mukherjee  
**Program**: MSc Data Engineering  
**University**: Liverpool John Moores University  
**Date**: November 2025

---

## Chapter-wise Submilestones

| Chapter | Title | Details to Follow | Status |
|---------|-------|-------------------|--------|
| **Front Matter** | Dedication, Acknowledgements | Personal dedications and gratitude to supervisors, university, and family | ✅ Complete |
| **Abstract** | Research Summary | 2-paragraph summary: problem context + key results (98.10% F1, 95.92% remediation success) | ✅ Complete |
| **Chapter 1** | Introduction | Establishes research context, problem statement (detection without understanding, lack of autonomous response), objectives, and significance of autonomous AI agents for data engineering pipelines | ✅ Complete |
| **Chapter 2** | Literature Review | Critically reviews anomaly detection (DeepLog, LogRobust, FFAD), RCA techniques (Granger, PC, Bayesian), and RL-based remediation methods, identifying the gap of integrated end-to-end autonomous systems | ✅ Complete |
| **Chapter 3** | Research Methodology | Describes the HDFS dataset (575K samples, 2.93% anomaly rate), 5-fold CV validation strategy, and comparison of FFAD GNN vs Logistic Regression approaches | ✅ Complete |
| **Chapter 4** | Results and Evaluation | Presents 98.10% F1 detection (Logistic Regression), E9/E11 root causes via effect size analysis, and 95.92% remediation success with comprehensive performance comparison | ✅ Complete |
| **Chapter 5** | Discussion | Analyzes why simple models (29 params) outperformed complex GNNs (166K params) and the critical importance of rigorous validation in ML research | ✅ Complete |
| **Chapter 6** | Conclusion and Future Work | Summarizes key contributions—simple models win when properly validated—and outlines multi-domain extension opportunities | ✅ Complete |
| **References** | Bibliography | Complete list of 14 cited works including DeepLog, LogRobust, FFAD, and foundational AIOps literature | ✅ Complete |
| **Appendices** | Supplementary Material | Model configurations, complete 5-fold CV results, effect size tables, and code repository documentation | ✅ Complete |

---

## Key Results Summary

| Component | Metric | Result |
|-----------|--------|--------|
| **Anomaly Detection** | F1 Score | 98.10% ± 0.39% |
| **Anomaly Detection** | Validation | 5-fold CV, 0.07% overfit gap |
| **Root Cause Analysis** | Primary Cause | E9 (Block Replication), effect=1.07 |
| **Root Cause Analysis** | Secondary Cause | E11 (Block Verification), effect=1.06 |
| **Remediation** | Success Rate | 95.92% |
| **Remediation** | False Positive Rate | 0.12% |
| **System** | End-to-End Latency | < 5ms |

---

## Approach Comparison (Key Finding)

| Approach | F1 Score | Parameters | Validated | Status |
|----------|----------|------------|-----------|--------|
| FFAD GNN | 0.00% | 166,533 | No | ❌ Collapsed |
| Random Forest | 99.28% | ~100K | No (single split) | ⚠️ Suspicious |
| **Logistic Regression** | **98.10%** | **29** | **Yes (5-fold CV)** | ✅ **FINAL** |

**Key Insight**: Simple, well-validated models outperform complex unvalidated ones when the problem structure is understood.

---

## Timeline

| Milestone | Target Date | Status |
|-----------|-------------|--------|
| Literature Review Complete | Week 1-2 | ✅ Done |
| Methodology Finalized | Week 3 | ✅ Done |
| Experiments Complete | Week 4-6 | ✅ Done |
| Results Analysis | Week 7 | ✅ Done |
| Discussion Written | Week 8 | ✅ Done |
| Final Draft | Week 9-10 | ✅ Done |
| Submission | November 2025 | 🎯 Ready |

---

*Last Updated: November 30, 2025*

