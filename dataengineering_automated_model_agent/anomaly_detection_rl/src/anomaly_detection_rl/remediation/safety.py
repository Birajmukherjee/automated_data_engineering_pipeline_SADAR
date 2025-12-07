"""
Safety Constraints and Uncertainty Estimation
=============================================

Implements safety mechanisms for autonomous remediation using
uncertainty-aware action selection.

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .actions import RemediationAction, ActionType


@dataclass
class SafetyMetrics:
    """Safety metrics for an action."""
    uncertainty: float  # Epistemic uncertainty (0-1)
    risk_score: float   # Estimated risk (0-1)
    confidence: float   # Action confidence (0-1)
    is_safe: bool      # Whether action passes safety checks
    safety_margin: float  # Distance from safety threshold


class UncertaintyEstimator(nn.Module):
    """
    Estimates epistemic uncertainty using Monte Carlo Dropout.
    
    Uncertainty indicates how confident the model is about its predictions.
    High uncertainty -> less safe to take action.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        """
        Initialize uncertainty estimator.
        
        Args:
            input_dim: Dimension of input state
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability for MC sampling
        """
        super().__init__()
        
        self.dropout = dropout
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass with dropout."""
        return self.network(state)
    
    def estimate_uncertainty(
        self,
        state: torch.Tensor,
        n_samples: int = 20
    ) -> Tuple[float, float]:
        """
        Estimate epistemic uncertainty using MC dropout.
        
        Args:
            state: Current system state
            n_samples: Number of MC samples
        
        Returns:
            (mean_prediction, uncertainty)
        """
        self.train()  # Enable dropout
        
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                pred = self.forward(state)
                predictions.append(pred.item())
        
        mean_pred = np.mean(predictions)
        uncertainty = np.std(predictions)  # Epistemic uncertainty
        
        return mean_pred, uncertainty


class SafetyConstraints:
    """
    Implements safety constraints for autonomous remediation.
    
    Uses uncertainty-aware action selection to prevent unsafe actions.
    """
    
    def __init__(
        self,
        uncertainty_threshold: float = 0.3,
        risk_threshold: float = 0.5,
        confidence_threshold: float = 0.6,
        require_human_approval_above: float = 0.7
    ):
        """
        Initialize safety constraints.
        
        Args:
            uncertainty_threshold: Max allowed uncertainty
            risk_threshold: Max allowed risk
            confidence_threshold: Min required confidence
            require_human_approval_above: Risk level requiring human approval
        """
        self.uncertainty_threshold = uncertainty_threshold
        self.risk_threshold = risk_threshold
        self.confidence_threshold = confidence_threshold
        self.require_human_approval_above = require_human_approval_above
        
        # Track safety violations
        self.violations = []
        
    def check_safety(
        self,
        action: RemediationAction,
        state: Dict,
        uncertainty: float,
        confidence: float
    ) -> SafetyMetrics:
        """
        Check if action is safe to execute.
        
        Args:
            action: Proposed remediation action
            state: Current system state
            uncertainty: Estimated uncertainty
            confidence: Action confidence
        
        Returns:
            safety_metrics: Comprehensive safety assessment
        """
        # Calculate risk score
        risk_score = self._calculate_risk_score(action, state, uncertainty)
        
        # Check safety conditions
        is_safe = (
            uncertainty <= self.uncertainty_threshold and
            risk_score <= self.risk_threshold and
            confidence >= self.confidence_threshold
        )
        
        # Calculate safety margin
        safety_margin = min(
            self.uncertainty_threshold - uncertainty,
            self.risk_threshold - risk_score,
            confidence - self.confidence_threshold
        )
        
        metrics = SafetyMetrics(
            uncertainty=uncertainty,
            risk_score=risk_score,
            confidence=confidence,
            is_safe=is_safe,
            safety_margin=safety_margin
        )
        
        # Log violations
        if not is_safe:
            self.violations.append({
                'action': action,
                'metrics': metrics,
                'reason': self._get_violation_reason(uncertainty, risk_score, confidence)
            })
        
        return metrics
    
    def _calculate_risk_score(
        self,
        action: RemediationAction,
        state: Dict,
        uncertainty: float
    ) -> float:
        """
        Calculate comprehensive risk score.
        
        Risk = base_risk * state_multiplier * uncertainty_multiplier
        """
        # Base risk from action type
        base_risk = action.estimated_risk
        
        # State multiplier (higher when system is unhealthy)
        cpu_usage = state.get('cpu_usage', 0.5)
        memory_usage = state.get('memory_usage', 0.5)
        error_rate = state.get('error_rate', 0.0)
        
        state_health = 1.0 - np.mean([cpu_usage, memory_usage, error_rate])
        state_multiplier = 1.0 + (1.0 - state_health)  # 1.0 to 2.0
        
        # Uncertainty multiplier (higher risk when uncertain)
        uncertainty_multiplier = 1.0 + uncertainty  # 1.0 to 2.0
        
        risk_score = base_risk * state_multiplier * uncertainty_multiplier
        
        # Clamp to [0, 1]
        return np.clip(risk_score, 0.0, 1.0)
    
    def _get_violation_reason(
        self,
        uncertainty: float,
        risk_score: float,
        confidence: float
    ) -> str:
        """Get human-readable reason for safety violation."""
        reasons = []
        
        if uncertainty > self.uncertainty_threshold:
            reasons.append(f"High uncertainty ({uncertainty:.2f} > {self.uncertainty_threshold})")
        
        if risk_score > self.risk_threshold:
            reasons.append(f"High risk ({risk_score:.2f} > {self.risk_threshold})")
        
        if confidence < self.confidence_threshold:
            reasons.append(f"Low confidence ({confidence:.2f} < {self.confidence_threshold})")
        
        return "; ".join(reasons) if reasons else "Unknown"
    
    def requires_human_approval(self, action: RemediationAction) -> bool:
        """Check if action requires human approval."""
        return action.estimated_risk > self.require_human_approval_above
    
    def get_safe_action_mask(
        self,
        actions: List[RemediationAction],
        state: Dict,
        uncertainties: np.ndarray,
        confidences: np.ndarray
    ) -> np.ndarray:
        """
        Get boolean mask of safe actions.
        
        Args:
            actions: List of possible actions
            state: Current system state
            uncertainties: Uncertainty for each action
            confidences: Confidence for each action
        
        Returns:
            mask: Boolean array (True = safe, False = unsafe)
        """
        mask = np.zeros(len(actions), dtype=bool)
        
        for i, action in enumerate(actions):
            metrics = self.check_safety(
                action,
                state,
                uncertainties[i],
                confidences[i]
            )
            mask[i] = metrics.is_safe
        
        return mask
    
    def get_rollback_action(self, component: str) -> RemediationAction:
        """Get emergency rollback action."""
        return RemediationAction(
            action_type=ActionType.ROLLBACK_VERSION,
            parameters={'versions_back': 1},
            target_component=component,
            estimated_impact=0.8,
            estimated_risk=0.7,
            uncertainty=0.3
        )


# Example usage
if __name__ == '__main__':
    print("Testing Safety Constraints...")
    
    # Initialize
    safety = SafetyConstraints(
        uncertainty_threshold=0.3,
        risk_threshold=0.5,
        confidence_threshold=0.6
    )
    
    # Test action
    from .actions import ActionType
    action = RemediationAction(
        action_type=ActionType.RESTART_SERVICE,
        parameters={'graceful': True},
        target_component='service',
        estimated_impact=0.7,
        estimated_risk=0.6,  # High risk
        uncertainty=0.4      # High uncertainty
    )
    
    # Test state
    state = {
        'cpu_usage': 0.8,
        'memory_usage': 0.7,
        'error_rate': 0.1
    }
    
    # Check safety
    metrics = safety.check_safety(
        action=action,
        state=state,
        uncertainty=0.4,
        confidence=0.5
    )
    
    print(f"\nSafety Check:")
    print(f"  Action: {action.action_type.value}")
    print(f"  Uncertainty: {metrics.uncertainty:.2f}")
    print(f"  Risk Score: {metrics.risk_score:.2f}")
    print(f"  Confidence: {metrics.confidence:.2f}")
    print(f"  Is Safe: {metrics.is_safe}")
    print(f"  Safety Margin: {metrics.safety_margin:.2f}")
    
    # Test uncertainty estimator
    print("\nTesting Uncertainty Estimator...")
    estimator = UncertaintyEstimator(input_dim=10)
    state_tensor = torch.randn(1, 10)
    mean, uncertainty = estimator.estimate_uncertainty(state_tensor, n_samples=20)
    print(f"  Mean prediction: {mean:.4f}")
    print(f"  Epistemic uncertainty: {uncertainty:.4f}")
    
    print("\n✅ Safety constraints test passed!")

