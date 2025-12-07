"""
Anomaly Detection with Reinforcement Learning

A comprehensive package for detecting anomalies, performing root cause analysis,
and applying automated remediation using reinforcement learning.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .data import generate_synthetic_data, preprocess_data
from .real_data_loader import load_real_log_data, load_real_metric_data, load_multiple_metric_files, preprocess_real_data
from .models import FFADAutoencoder, SafePPO, build_temporal_graph, rca_granger, rca_pc_graph, train_detect_model, load_detect_model
from .evaluate import evaluate_detection, simulate_remediation, plot_results

from .rca import (
    GrangerCausalityAnalyzer,
    PCAlgorithm,
    CausalGraph,
    BayesianNetworkRCA,
    RCAPipeline,
    RootCauseReport
)

from .remediation import (
    SafePPO,
    RemediationEnvironment,
    ActionSpace,
    SafetyConstraints,
    RemediationPipeline,
    RemediationReport
)

__all__ = [
    "generate_synthetic_data",
    "preprocess_data",
    "load_real_log_data",
    "load_real_metric_data",
    "load_multiple_metric_files",
    "preprocess_real_data",
    "FFADAutoencoder",
    "SafePPO",
    "build_temporal_graph",
    "rca_granger",
    "rca_pc_graph",
    "train_detect_model",
    "load_detect_model",
    "evaluate_detection",
    "simulate_remediation",
    "plot_results",
    # Phase 3: RCA components
    "GrangerCausalityAnalyzer",
    "PCAlgorithm",
    "CausalGraph",
    "BayesianNetworkRCA",
    "RCAPipeline",
    "RootCauseReport",
    # Phase 4: Remediation components
    "RemediationEnvironment",
    "ActionSpace",
    "SafetyConstraints",
    "RemediationPipeline",
    "RemediationReport",
]

