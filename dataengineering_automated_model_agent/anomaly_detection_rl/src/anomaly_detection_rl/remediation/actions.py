"""
Remediation Action Space
========================

Defines the available remediation actions for autonomous agents.

Actions include:
- Scale: Increase/decrease resources (CPU, memory, replicas)
- Restart: Restart services/containers
- Rollback: Revert to previous version
- Tune: Adjust configuration parameters
- Wait: Observe without action

Author: Biraj Mukherjee
Date: November 2025
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Any
import numpy as np


class ActionType(Enum):
    """Types of remediation actions."""
    SCALE_UP_CPU = "scale_up_cpu"
    SCALE_DOWN_CPU = "scale_down_cpu"
    SCALE_UP_MEMORY = "scale_up_memory"
    SCALE_DOWN_MEMORY = "scale_down_memory"
    SCALE_UP_REPLICAS = "scale_up_replicas"
    SCALE_DOWN_REPLICAS = "scale_down_replicas"
    RESTART_SERVICE = "restart_service"
    ROLLBACK_VERSION = "rollback_version"
    TUNE_CACHE_SIZE = "tune_cache_size"
    TUNE_THREAD_POOL = "tune_thread_pool"
    TUNE_TIMEOUT = "tune_timeout"
    WAIT_OBSERVE = "wait_observe"
    NO_ACTION = "no_action"


@dataclass
class RemediationAction:
    """
    Represents a single remediation action.
    """
    action_type: ActionType
    parameters: Dict[str, Any]
    target_component: str
    estimated_impact: float  # 0-1 scale
    estimated_risk: float    # 0-1 scale
    uncertainty: float       # 0-1 scale
    
    def __str__(self) -> str:
        return (f"Action: {self.action_type.value} on {self.target_component} "
                f"(impact={self.estimated_impact:.2f}, risk={self.estimated_risk:.2f})")


class ActionSpace:
    """
    Manages the space of available remediation actions.
    """
    
    def __init__(self, components: List[str] = None):
        """
        Initialize action space.
        
        Args:
            components: List of system components that can be targeted
        """
        self.components = components or ['service', 'database', 'cache', 'api']
        self.action_types = list(ActionType)
        
        # Define action parameters
        self.action_params = {
            ActionType.SCALE_UP_CPU: {'amount': [10, 20, 50]},  # % increase
            ActionType.SCALE_DOWN_CPU: {'amount': [10, 20, 50]},  # % decrease
            ActionType.SCALE_UP_MEMORY: {'amount': [10, 20, 50]},  # % increase
            ActionType.SCALE_DOWN_MEMORY: {'amount': [10, 20, 50]},  # % decrease
            ActionType.SCALE_UP_REPLICAS: {'count': [1, 2, 3]},
            ActionType.SCALE_DOWN_REPLICAS: {'count': [1, 2]},
            ActionType.RESTART_SERVICE: {'graceful': [True, False]},
            ActionType.ROLLBACK_VERSION: {'versions_back': [1, 2]},
            ActionType.TUNE_CACHE_SIZE: {'size_mb': [128, 256, 512, 1024]},
            ActionType.TUNE_THREAD_POOL: {'threads': [10, 20, 50, 100]},
            ActionType.TUNE_TIMEOUT: {'timeout_sec': [5, 10, 30, 60]},
            ActionType.WAIT_OBSERVE: {'duration_sec': [30, 60, 120]},
            ActionType.NO_ACTION: {},
        }
        
        # Define action risks (domain knowledge)
        self.action_risks = {
            ActionType.SCALE_UP_CPU: 0.2,
            ActionType.SCALE_DOWN_CPU: 0.3,
            ActionType.SCALE_UP_MEMORY: 0.2,
            ActionType.SCALE_DOWN_MEMORY: 0.4,
            ActionType.SCALE_UP_REPLICAS: 0.2,
            ActionType.SCALE_DOWN_REPLICAS: 0.5,
            ActionType.RESTART_SERVICE: 0.6,  # High risk
            ActionType.ROLLBACK_VERSION: 0.7,  # Very high risk
            ActionType.TUNE_CACHE_SIZE: 0.3,
            ActionType.TUNE_THREAD_POOL: 0.3,
            ActionType.TUNE_TIMEOUT: 0.4,
            ActionType.WAIT_OBSERVE: 0.1,  # Safe
            ActionType.NO_ACTION: 0.0,  # No risk
        }
        
        # Build action list
        self.actions = self._build_action_list()
        
    def _build_action_list(self) -> List[RemediationAction]:
        """Build list of all possible actions."""
        actions = []
        
        for action_type in self.action_types:
            params = self.action_params.get(action_type, {})
            
            # For each component
            for component in self.components:
                # Skip component-specific actions for inappropriate components
                if self._is_action_applicable(action_type, component):
                    # Generate action with default parameters
                    if params:
                        # Use first parameter value as default
                        default_params = {k: v[0] for k, v in params.items()}
                    else:
                        default_params = {}
                    
                    action = RemediationAction(
                        action_type=action_type,
                        parameters=default_params,
                        target_component=component,
                        estimated_impact=0.5,  # Neutral
                        estimated_risk=self.action_risks.get(action_type, 0.5),
                        uncertainty=0.5  # Unknown initially
                    )
                    actions.append(action)
        
        return actions
    
    def _is_action_applicable(self, action_type: ActionType, component: str) -> bool:
        """Check if action is applicable to component."""
        # Define which actions apply to which components
        applicability = {
            'service': {ActionType.SCALE_UP_CPU, ActionType.SCALE_DOWN_CPU,
                       ActionType.SCALE_UP_MEMORY, ActionType.SCALE_DOWN_MEMORY,
                       ActionType.SCALE_UP_REPLICAS, ActionType.SCALE_DOWN_REPLICAS,
                       ActionType.RESTART_SERVICE, ActionType.ROLLBACK_VERSION,
                       ActionType.TUNE_THREAD_POOL, ActionType.TUNE_TIMEOUT,
                       ActionType.WAIT_OBSERVE, ActionType.NO_ACTION},
            'database': {ActionType.SCALE_UP_CPU, ActionType.SCALE_DOWN_CPU,
                        ActionType.SCALE_UP_MEMORY, ActionType.SCALE_DOWN_MEMORY,
                        ActionType.RESTART_SERVICE, ActionType.TUNE_CACHE_SIZE,
                        ActionType.TUNE_THREAD_POOL, ActionType.WAIT_OBSERVE,
                        ActionType.NO_ACTION},
            'cache': {ActionType.SCALE_UP_MEMORY, ActionType.SCALE_DOWN_MEMORY,
                     ActionType.RESTART_SERVICE, ActionType.TUNE_CACHE_SIZE,
                     ActionType.WAIT_OBSERVE, ActionType.NO_ACTION},
            'api': {ActionType.SCALE_UP_REPLICAS, ActionType.SCALE_DOWN_REPLICAS,
                   ActionType.RESTART_SERVICE, ActionType.ROLLBACK_VERSION,
                   ActionType.TUNE_TIMEOUT, ActionType.WAIT_OBSERVE,
                   ActionType.NO_ACTION},
        }
        
        return action_type in applicability.get(component, set())
    
    def get_action_by_index(self, index: int) -> RemediationAction:
        """Get action by index."""
        return self.actions[index]
    
    def get_action_index(self, action: RemediationAction) -> int:
        """Get index of action."""
        for i, a in enumerate(self.actions):
            if (a.action_type == action.action_type and 
                a.target_component == action.target_component):
                return i
        return 0  # Default to first action
    
    def sample_random_action(self) -> RemediationAction:
        """Sample a random action."""
        return np.random.choice(self.actions)
    
    def get_safe_actions(self, risk_threshold: float = 0.5) -> List[RemediationAction]:
        """Get actions below risk threshold."""
        return [a for a in self.actions if a.estimated_risk <= risk_threshold]
    
    def filter_by_component(self, component: str) -> List[RemediationAction]:
        """Get actions for specific component."""
        return [a for a in self.actions if a.target_component == component]
    
    def get_action_space_size(self) -> int:
        """Get total number of actions."""
        return len(self.actions)
    
    def to_one_hot(self, action: RemediationAction) -> np.ndarray:
        """Convert action to one-hot encoding."""
        one_hot = np.zeros(len(self.actions))
        idx = self.get_action_index(action)
        one_hot[idx] = 1
        return one_hot


# Example usage
if __name__ == '__main__':
    print("Testing ActionSpace...")
    
    # Initialize
    action_space = ActionSpace(components=['service', 'database'])
    
    print(f"\nTotal actions: {action_space.get_action_space_size()}")
    
    # Show some actions
    print("\nSample actions:")
    for i in range(min(5, len(action_space.actions))):
        print(f"  {i}: {action_space.actions[i]}")
    
    # Get safe actions
    safe_actions = action_space.get_safe_actions(risk_threshold=0.3)
    print(f"\nSafe actions (risk <= 0.3): {len(safe_actions)}")
    for action in safe_actions[:3]:
        print(f"  {action}")
    
    # Filter by component
    service_actions = action_space.filter_by_component('service')
    print(f"\nService actions: {len(service_actions)}")
    
    print("\n✅ ActionSpace test passed!")

