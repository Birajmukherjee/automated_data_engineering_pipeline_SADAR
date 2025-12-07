"""
FFAD (Fine-grained Multi-modal Anomaly Detection) Module

This module implements the FFAD framework for anomaly detection in data pipelines.
Key components:
- Graph Builder: Construct temporal-causal graphs from logs and metrics
- Multi-modal Fusion: GNN-based fusion of log and metric data
- Frequency Filter: FFT-based noise filtering
- FFAD Model: Complete anomaly detection model

Based on: Yang et al. (2025) - "Enhancing web service anomaly detection via 
fine-grained multi-modal association and frequency domain analysis"

Author: Biraj Mukherjee
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
"""

from .graph_builder import TemporalCausalGraph
from .multimodal_fusion import (
    EdgeAwareGATConv,
    MultiModalGNN,
    MultiModalFusionModel,
    networkx_to_pyg,
    train_gnn
)
from .frequency_filter import (
    FrequencyDomainAnalyzer,
    FrequencyFeatureExtractor,
    FrequencyAnomalyDetector,
    extract_frequency_features,
    train_frequency_detector
)
from .ffad_model import (
    FFADModel,
    FFADPipeline
)

__all__ = [
    'TemporalCausalGraph',
    'EdgeAwareGATConv',
    'MultiModalGNN',
    'MultiModalFusionModel',
    'networkx_to_pyg',
    'train_gnn',
    'FrequencyDomainAnalyzer',
    'FrequencyFeatureExtractor',
    'FrequencyAnomalyDetector',
    'extract_frequency_features',
    'train_frequency_detector',
    'FFADModel',
    'FFADPipeline',
]

__version__ = '0.1.0'

