"""
Remediation Environment
=======================

Simulates a distributed system environment for training and testing
autonomous remediation agents.

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum

from .actions import RemediationAction, ActionType


class SystemHealth(Enum):
    """System health states."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    FAILED = "failed"


@dataclass
class SystemState:
    """
    Represents the current state of the system.
    """
    # Resource metrics
    cpu_usage: float  # 0-1
    memory_usage: float  # 0-1
    disk_io: float  # 0-1
    network_io: float  # 0-1
    
    # Performance metrics
    response_time: float  # milliseconds
    error_rate: float  # 0-1
    throughput: float  # requests/sec
    
    # System state
    num_replicas: int
    health: SystemHealth
    is_anomalous: bool
    
    # Time
    timestep: int = 0
    
    # Component states
    component_health: Dict[str, float] = field(default_factory=dict)
    
    def to_vector(self) -> np.ndarray:
        """Convert state to vector for neural network input."""
        return np.array([
            self.cpu_usage,
            self.memory_usage,
            self.disk_io,
            self.network_io,
            self.response_time / 1000.0,  # Normalize
            self.error_rate,
            self.throughput / 100.0,  # Normalize
            self.num_replicas / 10.0,  # Normalize
            1.0 if self.is_anomalous else 0.0,
        ])
    
    def get_health_score(self) -> float:
        """Calculate overall health score (0-1, higher is better)."""
        # Inverse of resource usage
        resource_health = 1.0 - np.mean([self.cpu_usage, self.memory_usage])
        
        # Performance health
        perf_health = 1.0 - self.error_rate
        
        # Response time health (assuming target is < 100ms)
        response_health = max(0, 1.0 - (self.response_time / 100.0))
        
        return np.mean([resource_health, perf_health, response_health])


class RemediationEnvironment:
    """
    Simulated environment for testing remediation agents.
    
    Follows OpenAI Gym-style interface.
    """
    
    def __init__(
        self,
        num_components: int = 4,
        max_timesteps: int = 100,
        anomaly_injection_prob: float = 0.1
    ):
        """
        Initialize environment.
        
        Args:
            num_components: Number of system components
            max_timesteps: Maximum episode length
            anomaly_injection_prob: Probability of injecting anomaly
        """
        self.num_components = num_components
        self.max_timesteps = max_timesteps
        self.anomaly_injection_prob = anomaly_injection_prob
        
        self.components = [f'component_{i}' for i in range(num_components)]
        
        # State space
        self.state_dim = 9  # From SystemState.to_vector()
        
        # Initialize
        self.state = None
        self.timestep = 0
        self.done = False
        
        # Tracking
        self.total_reward = 0.0
        self.action_history = []
        
    def reset(self, initial_state: Optional[SystemState] = None) -> SystemState:
        """
        Reset environment to initial state.
        
        Args:
            initial_state: Optional custom initial state. If None, creates healthy state.
        
        Returns:
            Initial state
        """
        self.timestep = 0
        self.done = False
        self.total_reward = 0.0
        self.action_history = []
        
        if initial_state is not None:
            # Use provided initial state
            self.state = initial_state
            # Update timestep to match
            self.state.timestep = 0
        else:
            # Initialize with healthy state
            self.state = SystemState(
                cpu_usage=np.random.uniform(0.3, 0.5),
                memory_usage=np.random.uniform(0.3, 0.5),
                disk_io=np.random.uniform(0.2, 0.4),
                network_io=np.random.uniform(0.2, 0.4),
                response_time=np.random.uniform(30, 60),
                error_rate=np.random.uniform(0.0, 0.02),
                throughput=np.random.uniform(80, 100),
                num_replicas=3,
                health=SystemHealth.HEALTHY,
                is_anomalous=False,
                timestep=0,
                component_health={c: np.random.uniform(0.8, 1.0) for c in self.components}
            )
        
        return self.state
    
    def step(
        self,
        action: RemediationAction
    ) -> Tuple[SystemState, float, bool, Dict]:
        """
        Execute action and return next state, reward, done, info.
        
        Args:
            action: Remediation action to execute
        
        Returns:
            (next_state, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset() first.")
        
        # Store action
        self.action_history.append(action)
        
        # Apply action effect
        self._apply_action_effect(action)
        
        # System dynamics (natural evolution)
        self._update_system_dynamics()
        
        # Inject anomalies randomly
        if np.random.rand() < self.anomaly_injection_prob:
            self._inject_anomaly()
        
        # Calculate reward
        reward = self._calculate_reward(action)
        self.total_reward += reward
        
        # Update timestep
        self.timestep += 1
        self.state.timestep = self.timestep
        
        # Check if episode is done
        self.done = (
            self.timestep >= self.max_timesteps or
            self.state.health == SystemHealth.FAILED
        )
        
        # Info
        info = {
            'health_score': self.state.get_health_score(),
            'total_reward': self.total_reward,
            'num_actions': len(self.action_history)
        }
        
        return self.state, reward, self.done, info
    
    def _apply_action_effect(self, action: RemediationAction):
        """Apply the effect of an action to the system state."""
        action_type = action.action_type
        params = action.parameters
        
        if action_type == ActionType.SCALE_UP_CPU:
            # Reduce CPU usage
            self.state.cpu_usage = max(0.0, self.state.cpu_usage - 0.1)
        
        elif action_type == ActionType.SCALE_DOWN_CPU:
            # Increase CPU usage (less resources)
            self.state.cpu_usage = min(1.0, self.state.cpu_usage + 0.05)
        
        elif action_type == ActionType.SCALE_UP_MEMORY:
            # Reduce memory usage
            self.state.memory_usage = max(0.0, self.state.memory_usage - 0.1)
        
        elif action_type == ActionType.SCALE_DOWN_MEMORY:
            # Increase memory usage
            self.state.memory_usage = min(1.0, self.state.memory_usage + 0.05)
        
        elif action_type == ActionType.SCALE_UP_REPLICAS:
            # Add replicas
            self.state.num_replicas += params.get('count', 1)
            self.state.cpu_usage = max(0.0, self.state.cpu_usage - 0.15)
            self.state.response_time = max(10, self.state.response_time - 20)
        
        elif action_type == ActionType.SCALE_DOWN_REPLICAS:
            # Remove replicas
            self.state.num_replicas = max(1, self.state.num_replicas - params.get('count', 1))
            self.state.cpu_usage = min(1.0, self.state.cpu_usage + 0.1)
            self.state.response_time = min(500, self.state.response_time + 15)
        
        elif action_type == ActionType.RESTART_SERVICE:
            # Temporary increase in response time, then improvement
            graceful = params.get('graceful', True)
            if graceful:
                self.state.response_time += 10  # Small spike
            else:
                self.state.response_time += 50  # Large spike
            
            # Improvement after restart
            self.state.error_rate = max(0.0, self.state.error_rate - 0.05)
            self.state.cpu_usage = max(0.0, self.state.cpu_usage - 0.05)
        
        elif action_type == ActionType.ROLLBACK_VERSION:
            # Major impact - restore to previous state
            self.state.error_rate = max(0.0, self.state.error_rate - 0.1)
            self.state.response_time = max(30, self.state.response_time * 0.7)
            self.state.is_anomalous = False
        
        elif action_type == ActionType.TUNE_CACHE_SIZE:
            # Improve memory and response time
            self.state.memory_usage = max(0.0, self.state.memory_usage - 0.05)
            self.state.response_time = max(20, self.state.response_time - 10)
        
        elif action_type == ActionType.TUNE_THREAD_POOL:
            # Improve throughput and CPU
            threads = params.get('threads', 50)
            if threads > 50:
                self.state.throughput = min(200, self.state.throughput + 10)
            self.state.cpu_usage = min(1.0, self.state.cpu_usage + 0.02)
        
        elif action_type == ActionType.TUNE_TIMEOUT:
            # Reduce error rate
            self.state.error_rate = max(0.0, self.state.error_rate - 0.02)
        
        elif action_type == ActionType.WAIT_OBSERVE:
            # No immediate action, just observe
            pass
        
        elif action_type == ActionType.NO_ACTION:
            # Do nothing
            pass
        
        # Update health status
        self._update_health_status()
    
    def _update_system_dynamics(self):
        """Update system based on natural dynamics."""
        # Add some noise and drift
        self.state.cpu_usage += np.random.normal(0, 0.02)
        self.state.memory_usage += np.random.normal(0, 0.02)
        self.state.response_time += np.random.normal(0, 5)
        
        # Clamp values
        self.state.cpu_usage = np.clip(self.state.cpu_usage, 0, 1)
        self.state.memory_usage = np.clip(self.state.memory_usage, 0, 1)
        self.state.response_time = np.clip(self.state.response_time, 10, 1000)
    
    def _inject_anomaly(self):
        """Inject an anomaly into the system."""
        self.state.is_anomalous = True
        
        # Random anomaly type
        anomaly_type = np.random.choice(['cpu_spike', 'memory_leak', 'error_burst'])
        
        if anomaly_type == 'cpu_spike':
            self.state.cpu_usage = min(1.0, self.state.cpu_usage + 0.3)
        elif anomaly_type == 'memory_leak':
            self.state.memory_usage = min(1.0, self.state.memory_usage + 0.3)
        elif anomaly_type == 'error_burst':
            self.state.error_rate = min(0.5, self.state.error_rate + 0.1)
        
        self._update_health_status()
    
    def _update_health_status(self):
        """Update system health status based on metrics."""
        health_score = self.state.get_health_score()
        
        if health_score > 0.8:
            self.state.health = SystemHealth.HEALTHY
        elif health_score > 0.6:
            self.state.health = SystemHealth.DEGRADED
        elif health_score > 0.3:
            self.state.health = SystemHealth.CRITICAL
        else:
            self.state.health = SystemHealth.FAILED
    
    def _calculate_reward(self, action: RemediationAction) -> float:
        """
        Calculate reward for the current state and action.
        
        Reward = health_improvement - action_cost - risk_penalty
        """
        # Health reward (higher is better)
        health_score = self.state.get_health_score()
        health_reward = health_score * 10.0
        
        # Anomaly penalty
        anomaly_penalty = -5.0 if self.state.is_anomalous else 0.0
        
        # Action cost (some actions are expensive)
        action_cost = action.estimated_risk * -3.0
        
        # Response time penalty (lower is better)
        response_penalty = -(self.state.response_time / 100.0)
        
        # Error rate penalty
        error_penalty = -self.state.error_rate * 10.0
        
        # Total reward
        reward = (
            health_reward +
            anomaly_penalty +
            action_cost +
            response_penalty +
            error_penalty
        )
        
        return reward


# Example usage
if __name__ == '__main__':
    print("Testing Remediation Environment...")
    
    # Initialize
    env = RemediationEnvironment(num_components=4, max_timesteps=50)
    
    # Reset
    state = env.reset()
    print(f"\nInitial state:")
    print(f"  CPU: {state.cpu_usage:.2f}")
    print(f"  Memory: {state.memory_usage:.2f}")
    print(f"  Response Time: {state.response_time:.1f}ms")
    print(f"  Health: {state.health.value}")
    print(f"  Health Score: {state.get_health_score():.2f}")
    
    # Test action
    from .actions import ActionSpace
    action_space = ActionSpace(components=['service'])
    action = action_space.actions[0]  # First action
    
    print(f"\nApplying action: {action.action_type.value}")
    
    next_state, reward, done, info = env.step(action)
    
    print(f"\nNext state:")
    print(f"  CPU: {next_state.cpu_usage:.2f}")
    print(f"  Memory: {next_state.memory_usage:.2f}")
    print(f"  Response Time: {next_state.response_time:.1f}ms")
    print(f"  Health: {next_state.health.value}")
    print(f"  Reward: {reward:.2f}")
    print(f"  Done: {done}")
    
    print("\n✅ Environment test passed!")

