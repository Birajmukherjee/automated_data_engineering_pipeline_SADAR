"""
Autonomous Remediation Module
=============================

This module implements safe autonomous remediation for detected anomalies
using Reinforcement Learning with uncertainty-aware action selection.

Components:
1. SafePPO - Safe Proximal Policy Optimization agent
2. RemediationEnvironment - Simulation environment for testing
3. ActionSpace - Available remediation actions
4. SafetyConstraints - Uncertainty-based safety mechanisms
5. RemediationPipeline - End-to-end remediation orchestration

Author: Biraj Mukherjee
Date: November 2025
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
"""

from .safe_ppo import SafePPO, PPONetwork, ValueNetwork
from .environment import RemediationEnvironment, SystemState
from .actions import ActionSpace, RemediationAction
from .safety import SafetyConstraints, UncertaintyEstimator
from .pipeline import RemediationPipeline, RemediationReport

__all__ = [
    'SafePPO',
    'PPONetwork',
    'ValueNetwork',
    'RemediationEnvironment',
    'SystemState',
    'ActionSpace',
    'RemediationAction',
    'SafetyConstraints',
    'UncertaintyEstimator',
    'RemediationPipeline',
    'RemediationReport',
]

__version__ = '0.1.0'

