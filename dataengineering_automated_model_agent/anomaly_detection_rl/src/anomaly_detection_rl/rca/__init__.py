"""
Root Cause Analysis (RCA) Module
=================================

This module implements various Root Cause Analysis techniques for identifying
the underlying causes of detected anomalies in distributed systems.

Components:
1. Granger Causality - Temporal causation analysis
2. PC Algorithm - Causal structure discovery
3. Bayesian Networks - Probabilistic inference
4. RCA Pipeline - Unified root cause localization

Author: Biraj Mukherjee
Date: November 2025
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
"""

from .granger_causality import GrangerCausalityAnalyzer
from .pc_algorithm import PCAlgorithm, CausalGraph
from .bayesian_network import BayesianNetworkRCA
from .rca_pipeline import RCAPipeline, RootCauseReport

__all__ = [
    'GrangerCausalityAnalyzer',
    'PCAlgorithm',
    'CausalGraph',
    'BayesianNetworkRCA',
    'RCAPipeline',
    'RootCauseReport',
]

__version__ = '0.1.0'

