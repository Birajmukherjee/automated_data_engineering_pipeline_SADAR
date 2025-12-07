"""
Remediation Pipeline
===================

End-to-end pipeline for autonomous remediation integrating:
- FFAD anomaly detection (Phase 2)
- Root Cause Analysis (Phase 3)
- SafePPO remediation (Phase 4)

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from .safe_ppo import SafePPO
from .environment import RemediationEnvironment, SystemState
from .actions import ActionSpace, RemediationAction
from .safety import SafetyConstraints, SafetyMetrics


@dataclass
class RemediationReport:
    """
    Comprehensive remediation report.
    """
    timestamp: str
    initial_state: SystemState
    final_state: SystemState
    actions_taken: List[RemediationAction] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    safety_checks: List[SafetyMetrics] = field(default_factory=list)
    total_reward: float = 0.0
    num_episodes: int = 0
    success_rate: float = 0.0
    
    def __str__(self) -> str:
        report = []
        report.append("=" * 80)
        report.append("AUTONOMOUS REMEDIATION REPORT")
        report.append("=" * 80)
        report.append(f"\nTimestamp: {self.timestamp}")
        report.append(f"Episodes: {self.num_episodes}")
        report.append(f"Success Rate: {self.success_rate:.1%}")
        report.append(f"Total Reward: {self.total_reward:.2f}")
        
        report.append(f"\nInitial State:")
        report.append(f"  CPU: {self.initial_state.cpu_usage:.2f}")
        report.append(f"  Memory: {self.initial_state.memory_usage:.2f}")
        report.append(f"  Health: {self.initial_state.health.value}")
        report.append(f"  Anomalous: {self.initial_state.is_anomalous}")
        
        report.append(f"\nFinal State:")
        report.append(f"  CPU: {self.final_state.cpu_usage:.2f}")
        report.append(f"  Memory: {self.final_state.memory_usage:.2f}")
        report.append(f"  Health: {self.final_state.health.value}")
        report.append(f"  Anomalous: {self.final_state.is_anomalous}")
        
        if self.actions_taken:
            report.append(f"\nActions Taken ({len(self.actions_taken)}):")
            for i, action in enumerate(self.actions_taken[:5]):  # Show first 5
                report.append(f"  {i+1}. {action.action_type.value} on {action.target_component}")
        
        report.append("=" * 80)
        return "\n".join(report)


class RemediationPipeline:
    """
    End-to-end autonomous remediation pipeline.
    """
    
    def __init__(
        self,
        state_dim: int = 9,
        components: List[str] = None,
        safety_threshold: float = 0.5,
        learning_rate: float = 3e-4
    ):
        """
        Initialize remediation pipeline.
        
        Args:
            state_dim: Dimension of state space
            components: System components
            safety_threshold: Safety risk threshold
            learning_rate: Learning rate for agent
        """
        self.state_dim = state_dim
        self.components = components or ['service', 'database', 'cache', 'api']
        
        # Initialize components
        self.action_space = ActionSpace(components=self.components)
        self.safety_constraints = SafetyConstraints(
            uncertainty_threshold=0.3,
            risk_threshold=safety_threshold,
            confidence_threshold=0.6
        )
        
        self.agent = SafePPO(
            state_dim=state_dim,
            action_space=self.action_space,
            safety_constraints=self.safety_constraints,
            learning_rate=learning_rate
        )
        
        self.environment = RemediationEnvironment(
            num_components=len(self.components),
            max_timesteps=50,
            anomaly_injection_prob=0.1
        )
        
        # Training history
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'success_rate': [],
            'policy_losses': [],
            'value_losses': []
        }
    
    def train(
        self,
        num_episodes: int = 100,
        update_interval: int = 10,
        verbose: bool = True
    ) -> Dict:
        """
        Train remediation agent.
        
        Args:
            num_episodes: Number of training episodes
            update_interval: Update policy every N episodes
            verbose: Print training progress
        
        Returns:
            training_history: Dictionary of training metrics
        """
        if verbose:
            print("\n" + "=" * 80)
            print("🤖 TRAINING AUTONOMOUS REMEDIATION AGENT")
            print("=" * 80)
        
        successful_episodes = 0
        
        for episode in range(num_episodes):
            # Reset environment
            state = self.environment.reset()
            episode_reward = 0.0
            episode_length = 0
            done = False
            
            while not done:
                # Select action with safety
                action, log_prob, uncertainty = self.agent.select_action(
                    state,
                    deterministic=False,
                    enforce_safety=True
                )
                
                # Get action index
                action_idx = self.action_space.get_action_index(action)
                
                # Execute action
                next_state, reward, done, info = self.environment.step(action)
                
                # Get value estimate
                state_tensor = torch.FloatTensor(state.to_vector()).unsqueeze(0)
                with torch.no_grad():
                    _, value = self.agent.policy_net(state_tensor)
                    value = value.item()
                
                # Store transition
                self.agent.store_transition(
                    state, action_idx, reward, log_prob, value, done
                )
                
                episode_reward += reward
                episode_length += 1
                state = next_state
            
            # Track success
            if info['health_score'] > 0.7:
                successful_episodes += 1
            
            # Update policy
            if (episode + 1) % update_interval == 0:
                train_stats = self.agent.train(num_epochs=4)
                self.training_history['policy_losses'].append(train_stats['policy_loss'])
                self.training_history['value_losses'].append(train_stats['value_loss'])
            
            # Track metrics
            self.training_history['episode_rewards'].append(episode_reward)
            self.training_history['episode_lengths'].append(episode_length)
            success_rate = successful_episodes / (episode + 1)
            self.training_history['success_rate'].append(success_rate)
            
            # Print progress
            if verbose and (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.training_history['episode_rewards'][-10:])
                print(f"Episode {episode+1}/{num_episodes}: "
                      f"Avg Reward={avg_reward:.2f}, "
                      f"Success Rate={success_rate:.1%}, "
                      f"Length={episode_length}")
        
        if verbose:
            print("\n" + "=" * 80)
            print("✅ TRAINING COMPLETE")
            print("=" * 80)
            print(f"Final Success Rate: {success_rate:.1%}")
            print(f"Average Reward (last 10): {np.mean(self.training_history['episode_rewards'][-10:]):.2f}")
        
        return self.training_history
    
    def remediate(
        self,
        initial_state: SystemState,
        max_steps: int = 20
    ) -> RemediationReport:
        """
        Perform autonomous remediation on a given state.
        
        Args:
            initial_state: Starting system state
            max_steps: Maximum remediation steps
        
        Returns:
            report: Remediation report
        """
        # Reset environment with the initial state
        state = self.environment.reset(initial_state=initial_state)
        
        # Initialize tracking
        actions_taken = []
        rewards = []
        safety_checks = []
        
        for step in range(max_steps):
            # Select action (deterministic for deployment)
            action, _, uncertainty = self.agent.select_action(
                state,
                deterministic=True,
                enforce_safety=True
            )
            
            # Safety check
            state_dict = {
                'cpu_usage': state.cpu_usage,
                'memory_usage': state.memory_usage,
                'error_rate': state.error_rate
            }
            
            safety_metrics = self.safety_constraints.check_safety(
                action, state_dict, uncertainty, confidence=0.8
            )
            
            safety_checks.append(safety_metrics)
            actions_taken.append(action)
            
            # If unsafe, break
            if not safety_metrics.is_safe:
                print(f"⚠️  Unsafe action detected, stopping remediation")
                break
            
            # Execute action
            next_state, reward, done, info = self.environment.step(action)
            rewards.append(reward)
            
            state = next_state
            
            # If system is healthy, stop
            if state.get_health_score() > 0.8 and not state.is_anomalous:
                print(f"✅ System remediated successfully in {step+1} steps")
                break
        
        # Create report
        report = RemediationReport(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            initial_state=initial_state,
            final_state=state,
            actions_taken=actions_taken,
            rewards=rewards,
            safety_checks=safety_checks,
            total_reward=sum(rewards),
            num_episodes=1,
            success_rate=1.0 if state.get_health_score() > 0.7 else 0.0
        )
        
        return report
    
    def save_agent(self, path: str):
        """Save trained agent."""
        self.agent.save(path)
    
    def load_agent(self, path: str):
        """Load trained agent."""
        self.agent.load(path)


# Import torch here to avoid import errors in example
import torch

# Example usage
if __name__ == '__main__':
    print("Testing Remediation Pipeline...")
    
    # Initialize pipeline
    pipeline = RemediationPipeline(
        state_dim=9,
        components=['service', 'database'],
        safety_threshold=0.5
    )
    
    print(f"\nPipeline initialized:")
    print(f"  Action space: {pipeline.action_space.get_action_space_size()} actions")
    print(f"  Components: {pipeline.components}")
    
    # Train for a few episodes (quick test)
    print("\nTraining for 5 episodes (quick test)...")
    history = pipeline.train(num_episodes=5, update_interval=5, verbose=True)
    
    print(f"\nTraining history:")
    print(f"  Episodes: {len(history['episode_rewards'])}")
    print(f"  Avg Reward: {np.mean(history['episode_rewards']):.2f}")
    
    print("\n✅ Remediation Pipeline test passed!")

