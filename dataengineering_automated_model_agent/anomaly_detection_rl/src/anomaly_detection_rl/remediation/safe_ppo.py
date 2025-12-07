"""
Safe Proximal Policy Optimization (SafePPO)
===========================================

Implements PPO with safety constraints for autonomous remediation.

Key Features:
- Proximal Policy Optimization (PPO) algorithm
- Uncertainty-aware action selection
- Safety constraints integration
- Rollback mechanisms for failed actions

Author: Biraj Mukherjee
Date: November 2025
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import deque

from .safety import SafetyConstraints, UncertaintyEstimator
from .actions import RemediationAction, ActionSpace
from .environment import SystemState


class PPONetwork(nn.Module):
    """
    Policy network for PPO.
    
    Outputs action probabilities and state value.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        """
        Initialize PPO network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Policy head (actor)
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Value head (critic)
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: State tensor
        
        Returns:
            (action_probs, state_value)
        """
        features = self.features(state)
        action_probs = self.policy(features)
        state_value = self.value(features)
        return action_probs, state_value


class ValueNetwork(nn.Module):
    """Separate value network for PPO."""
    
    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class SafePPO:
    """
    Safe Proximal Policy Optimization agent.
    
    Combines PPO with safety constraints for autonomous remediation.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_space: ActionSpace,
        safety_constraints: SafetyConstraints,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        hidden_dim: int = 128
    ):
        """
        Initialize SafePPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_space: Available actions
            safety_constraints: Safety checker
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon: PPO clip parameter
            value_coef: Value loss coefficient
            entropy_coef: Entropy bonus coefficient
            hidden_dim: Hidden layer dimension
        """
        self.state_dim = state_dim
        self.action_space = action_space
        self.action_dim = action_space.get_action_space_size()
        self.safety_constraints = safety_constraints
        
        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        # Networks
        self.policy_net = PPONetwork(state_dim, self.action_dim, hidden_dim)
        self.uncertainty_net = UncertaintyEstimator(state_dim, hidden_dim)
        
        # Optimizers
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.uncertainty_optimizer = optim.Adam(self.uncertainty_net.parameters(), lr=learning_rate)
        
        # Memory for training
        self.memory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        # Training stats
        self.episode_rewards = deque(maxlen=100)
        self.policy_losses = []
        self.value_losses = []
        
    def select_action(
        self,
        state: SystemState,
        deterministic: bool = False,
        enforce_safety: bool = True
    ) -> Tuple[RemediationAction, float, float]:
        """
        Select action using policy with safety constraints.
        
        Args:
            state: Current system state
            deterministic: If True, select action with highest probability
            enforce_safety: If True, only select safe actions
        
        Returns:
            (action, log_prob, uncertainty)
        """
        # Convert state to tensor
        state_vector = state.to_vector()
        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
        
        with torch.no_grad():
            # Get action probabilities and value
            action_probs, _ = self.policy_net(state_tensor)
            action_probs = action_probs.squeeze()
            
            # Estimate uncertainty
            _, uncertainty = self.uncertainty_net.estimate_uncertainty(state_tensor, n_samples=10)
        
        # Apply safety mask if enabled
        if enforce_safety:
            # Get uncertainties and confidences for all actions
            uncertainties = np.ones(self.action_dim) * uncertainty
            confidences = action_probs.numpy()
            
            # Get safe action mask
            state_dict = {
                'cpu_usage': state.cpu_usage,
                'memory_usage': state.memory_usage,
                'error_rate': state.error_rate
            }
            
            safe_mask = self.safety_constraints.get_safe_action_mask(
                self.action_space.actions,
                state_dict,
                uncertainties,
                confidences
            )
            
            # If no safe actions, allow low-risk actions
            if not safe_mask.any():
                print("⚠️  No safe actions available, selecting low-risk action")
                safe_actions = self.action_space.get_safe_actions(risk_threshold=0.5)
                safe_indices = [self.action_space.get_action_index(a) for a in safe_actions]
                safe_mask = np.zeros(self.action_dim, dtype=bool)
                if safe_indices:
                    safe_mask[safe_indices] = True
                else:
                    # Last resort: allow any action
                    safe_mask[:] = True
            
            # Mask unsafe actions
            safe_probs = action_probs.numpy() * safe_mask
            safe_probs = safe_probs / safe_probs.sum()  # Renormalize
            action_probs = torch.FloatTensor(safe_probs)
        
        # Select action
        if deterministic:
            action_idx = action_probs.argmax().item()
        else:
            dist = Categorical(action_probs)
            action_idx = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(action_idx))
        
        # Get action
        action = self.action_space.get_action_by_index(action_idx)
        
        # Log probability for training
        if not deterministic:
            return action, log_prob.item(), uncertainty
        else:
            return action, 0.0, uncertainty
    
    def store_transition(
        self,
        state: SystemState,
        action_idx: int,
        reward: float,
        log_prob: float,
        value: float,
        done: bool
    ):
        """Store transition in memory."""
        self.memory['states'].append(state.to_vector())
        self.memory['actions'].append(action_idx)
        self.memory['rewards'].append(reward)
        self.memory['log_probs'].append(log_prob)
        self.memory['values'].append(value)
        self.memory['dones'].append(done)
    
    def compute_returns(self, rewards: List[float], dones: List[bool]) -> List[float]:
        """Compute discounted returns."""
        returns = []
        R = 0
        
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done:
                R = 0
            R = reward + self.gamma * R
            returns.insert(0, R)
        
        return returns
    
    def train(self, num_epochs: int = 4) -> Dict[str, float]:
        """
        Train policy using PPO algorithm.
        
        Args:
            num_epochs: Number of epochs to train on collected data
        
        Returns:
            training_stats: Dictionary of training statistics
        """
        if len(self.memory['states']) == 0:
            return {'policy_loss': 0.0, 'value_loss': 0.0}
        
        # Convert memory to tensors
        states = torch.FloatTensor(np.array(self.memory['states']))
        actions = torch.LongTensor(self.memory['actions'])
        old_log_probs = torch.FloatTensor(self.memory['log_probs'])
        returns = torch.FloatTensor(self.compute_returns(
            self.memory['rewards'],
            self.memory['dones']
        ))
        
        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Training loop
        total_policy_loss = 0.0
        total_value_loss = 0.0
        
        for epoch in range(num_epochs):
            # Forward pass
            action_probs, values = self.policy_net(states)
            values = values.squeeze()
            
            # Compute advantages
            advantages = returns - values.detach()
            
            # Policy loss (PPO objective)
            dist = Categorical(action_probs)
            new_log_probs = dist.log_prob(actions)
            
            ratio = torch.exp(new_log_probs - old_log_probs)
            surrogate1 = ratio * advantages
            surrogate2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
            
            policy_loss = -torch.min(surrogate1, surrogate2).mean()
            
            # Value loss
            value_loss = nn.MSELoss()(values, returns)
            
            # Entropy bonus (encourage exploration)
            entropy = dist.entropy().mean()
            
            # Total loss
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
            
            # Backward pass
            self.policy_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            self.policy_optimizer.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
        
        # Store stats
        avg_policy_loss = total_policy_loss / num_epochs
        avg_value_loss = total_value_loss / num_epochs
        
        self.policy_losses.append(avg_policy_loss)
        self.value_losses.append(avg_value_loss)
        
        # Clear memory
        self.memory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        return {
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss
        }
    
    def save(self, path: str):
        """Save model weights."""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'uncertainty_net': self.uncertainty_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'uncertainty_optimizer': self.uncertainty_optimizer.state_dict(),
        }, path)
        print(f"✓ Model saved to: {path}")
    
    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.uncertainty_net.load_state_dict(checkpoint['uncertainty_net'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.uncertainty_optimizer.load_state_dict(checkpoint['uncertainty_optimizer'])
        print(f"✓ Model loaded from: {path}")


# Example usage
if __name__ == '__main__':
    print("Testing SafePPO...")
    
    # Initialize
    from .actions import ActionSpace
    from .safety import SafetyConstraints
    
    action_space = ActionSpace(components=['service'])
    safety = SafetyConstraints()
    
    agent = SafePPO(
        state_dim=9,
        action_space=action_space,
        safety_constraints=safety
    )
    
    print(f"\nAgent initialized:")
    print(f"  State dim: {agent.state_dim}")
    print(f"  Action dim: {agent.action_dim}")
    print(f"  Policy network: {sum(p.numel() for p in agent.policy_net.parameters())} parameters")
    
    # Test action selection
    from .environment import SystemState, SystemHealth
    
    test_state = SystemState(
        cpu_usage=0.7,
        memory_usage=0.6,
        disk_io=0.3,
        network_io=0.3,
        response_time=80,
        error_rate=0.05,
        throughput=90,
        num_replicas=3,
        health=SystemHealth.DEGRADED,
        is_anomalous=True
    )
    
    action, log_prob, uncertainty = agent.select_action(test_state, deterministic=False)
    
    print(f"\nSelected action:")
    print(f"  {action}")
    print(f"  Log prob: {log_prob:.4f}")
    print(f"  Uncertainty: {uncertainty:.4f}")
    
    print("\n✅ SafePPO test passed!")

