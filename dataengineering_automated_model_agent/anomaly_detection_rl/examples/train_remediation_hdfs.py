"""
Autonomous Remediation Training on HDFS Dataset

Train a reinforcement learning agent for autonomous remediation
using HDFS anomaly patterns.

Author: Biraj Mukherjee
Date: November 2025
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)

OUTPUT_DIR = Path('saved_models/remediation_hdfs_results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class HDFSRemediationEnv:
    """
    Simulated HDFS remediation environment.
    
    State: Event occurrence counts (normalized)
    Actions: 
        0: No action
        1: Restart DataNode
        2: Clear cache
        3: Rebalance blocks
        4: Increase replication
        5: Run FSCK (filesystem check)
    """
    
    def __init__(self, event_data: np.ndarray, labels: np.ndarray, event_names: list):
        self.event_data = event_data
        self.labels = labels
        self.event_names = event_names
        self.n_samples = len(event_data)
        self.state_dim = event_data.shape[1]
        self.n_actions = 6
        
        self.action_names = [
            'No Action',
            'Restart DataNode',
            'Clear Cache', 
            'Rebalance Blocks',
            'Increase Replication',
            'Run FSCK'
        ]
        
        # Track statistics
        self.reset_stats()
    
    def reset_stats(self):
        self.total_actions = 0
        self.successful_remediations = 0
        self.false_positives = 0
        self.missed_anomalies = 0
    
    def reset(self):
        """Reset to a random state."""
        self.current_idx = np.random.randint(0, self.n_samples)
        self.steps = 0
        return self._get_state()
    
    def _get_state(self):
        """Get current state (normalized event counts)."""
        return self.event_data[self.current_idx].copy()
    
    def step(self, action):
        """
        Take an action and return (next_state, reward, done, info).
        """
        self.steps += 1
        self.total_actions += 1
        
        current_state = self._get_state()
        is_anomaly = self.labels[self.current_idx] == 1
        
        # Calculate reward based on action appropriateness
        if action == 0:  # No action
            if is_anomaly:
                reward = -1.0  # Missed anomaly
                self.missed_anomalies += 1
            else:
                reward = 0.1  # Correct - no action needed
        else:  # Some remediation action
            if is_anomaly:
                # Reward depends on action effectiveness
                # Simulate that different actions work better for different anomalies
                action_effectiveness = self._get_action_effectiveness(current_state, action)
                reward = action_effectiveness
                if action_effectiveness > 0.5:
                    self.successful_remediations += 1
            else:
                reward = -0.5  # False positive - unnecessary action
                self.false_positives += 1
        
        # Move to next sample
        self.current_idx = np.random.randint(0, self.n_samples)
        next_state = self._get_state()
        
        # Episode ends after some steps
        done = self.steps >= 50
        
        info = {
            'is_anomaly': is_anomaly,
            'action_name': self.action_names[action]
        }
        
        return next_state, reward, done, info
    
    def _get_action_effectiveness(self, state, action):
        """
        Simulate action effectiveness based on state.
        Different actions work better for different anomaly patterns.
        """
        # Use state features to determine best action
        state_sum = state.sum()
        state_max = state.max()
        
        if action == 1:  # Restart DataNode
            # Good for high activity states
            return 0.8 if state_sum > np.median(self.event_data.sum(axis=1)) else 0.3
        elif action == 2:  # Clear cache
            # Good for memory-related patterns
            return 0.7 if state_max > 10 else 0.4
        elif action == 3:  # Rebalance
            # Good for imbalanced states
            return 0.75 if state.std() > state.mean() else 0.35
        elif action == 4:  # Increase replication
            # Generally helpful
            return 0.6
        elif action == 5:  # FSCK
            # Good for severe anomalies
            return 0.85 if state_sum > np.percentile(self.event_data.sum(axis=1), 90) else 0.4
        
        return 0.5


class DQNAgent:
    """Deep Q-Network agent for remediation."""
    
    def __init__(self, state_dim, n_actions, hidden_dim=128):
        self.state_dim = state_dim
        self.n_actions = n_actions
        
        # Q-Network
        self.q_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )
        
        # Target network
        self.target_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.001)
        self.memory = deque(maxlen=10000)
        
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 64
        self.update_target_every = 100
        self.steps = 0
    
    def select_action(self, state, training=True):
        """Epsilon-greedy action selection."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_network(state_t)
            return q_values.argmax().item()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay memory."""
        self.memory.append((state, action, reward, next_state, done))
    
    def train_step(self):
        """Train on a batch from replay memory."""
        if len(self.memory) < self.batch_size:
            return 0
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        # Current Q values
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target_network(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
        
        # Loss
        loss = nn.MSELoss()(current_q.squeeze(), target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()


def load_hdfs_data(data_dir: str, subsample: float = 0.2):
    """Load HDFS data for remediation training."""
    print("📂 Loading HDFS data...")
    
    data_path = Path(data_dir)
    
    labels_df = pd.read_csv(data_path / 'anomaly_label.csv')
    labels_df['is_anomaly'] = (labels_df['Label'] == 'Anomaly').astype(int)
    
    occurrence_df = pd.read_csv(data_path / 'Event_occurrence_matrix.csv')
    df = occurrence_df.merge(labels_df[['BlockId', 'is_anomaly']], on='BlockId')
    
    if subsample < 1.0:
        df = df.sample(frac=subsample, random_state=42).reset_index(drop=True)
    
    event_cols = [c for c in df.columns if c.startswith('E')]
    X = df[event_cols].values.astype(float)
    y = df['is_anomaly'].values
    
    # Normalize
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    
    print(f"   Samples: {len(df):,}")
    print(f"   Features: {len(event_cols)}")
    print(f"   Anomaly rate: {y.mean()*100:.2f}%")
    
    return X, y, event_cols


def main():
    print("\n" + "="*100)
    print("🤖 AUTONOMOUS REMEDIATION TRAINING ON HDFS")
    print("="*100)
    print()
    
    # Load data
    X, y, event_cols = load_hdfs_data('Dataset/HDFS_v1/preprocessed', subsample=0.1)
    
    # Create environment
    env = HDFSRemediationEnv(X, y, event_cols)
    
    print(f"\n✅ Environment created:")
    print(f"   State dimension: {env.state_dim}")
    print(f"   Actions: {env.n_actions}")
    print(f"   Action names: {env.action_names}")
    
    # Create agent
    agent = DQNAgent(env.state_dim, env.n_actions)
    
    # Training
    print("\n" + "="*100)
    print("TRAINING REMEDIATION AGENT")
    print("="*100)
    
    n_episodes = 500
    episode_rewards = []
    episode_successes = []
    losses = []
    
    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        episode_loss = 0
        n_steps = 0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            
            state = next_state
            total_reward += reward
            episode_loss += loss
            n_steps += 1
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        losses.append(episode_loss / n_steps if n_steps > 0 else 0)
        
        # Calculate success rate for this episode
        success_rate = env.successful_remediations / max(env.total_actions, 1)
        episode_successes.append(success_rate)
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_success = np.mean(episode_successes[-50:])
            print(f"   Episode {episode+1}/{n_episodes} | "
                  f"Avg Reward: {avg_reward:.3f} | "
                  f"Success Rate: {avg_success:.2%} | "
                  f"Epsilon: {agent.epsilon:.3f}")
        
        env.reset_stats()
    
    # Final evaluation
    print("\n" + "="*100)
    print("EVALUATING TRAINED AGENT")
    print("="*100)
    
    env.reset_stats()
    eval_rewards = []
    action_counts = {i: 0 for i in range(env.n_actions)}
    
    for _ in range(100):
        state = env.reset()
        total_reward = 0
        
        while True:
            action = agent.select_action(state, training=False)
            action_counts[action] += 1
            next_state, reward, done, info = env.step(action)
            state = next_state
            total_reward += reward
            if done:
                break
        
        eval_rewards.append(total_reward)
    
    success_rate = env.successful_remediations / max(env.total_actions - action_counts[0], 1)
    false_positive_rate = env.false_positives / max(env.total_actions, 1)
    
    print(f"\n📊 Final Evaluation Results:")
    print(f"   Average Reward: {np.mean(eval_rewards):.3f}")
    print(f"   Success Rate: {success_rate:.2%}")
    print(f"   False Positive Rate: {false_positive_rate:.2%}")
    
    print(f"\n   Action Distribution:")
    for action_id, count in action_counts.items():
        pct = count / sum(action_counts.values()) * 100
        print(f"     {env.action_names[action_id]:20}: {count:5} ({pct:.1f}%)")
    
    # Save results
    print("\n" + "="*100)
    print("SAVING RESULTS")
    print("="*100)
    
    # Save model
    torch.save(agent.q_network.state_dict(), OUTPUT_DIR / 'remediation_agent_hdfs.pt')
    print(f"✅ Model saved: {OUTPUT_DIR / 'remediation_agent_hdfs.pt'}")
    
    # Save metrics
    metrics_df = pd.DataFrame({
        'Metric': ['Success Rate', 'False Positive Rate', 'Avg Reward', 'Total Episodes'],
        'Value': [success_rate, false_positive_rate, np.mean(eval_rewards), n_episodes]
    })
    metrics_df.to_csv(OUTPUT_DIR / 'remediation_metrics_hdfs.csv', index=False)
    print(f"✅ Metrics saved: {OUTPUT_DIR / 'remediation_metrics_hdfs.csv'}")
    
    # Visualizations
    print("\n" + "="*100)
    print("GENERATING VISUALIZATIONS")
    print("="*100)
    
    # 1. Training rewards
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, alpha=0.3, color='blue')
    # Moving average
    window = 50
    if len(episode_rewards) >= window:
        ma = pd.Series(episode_rewards).rolling(window).mean()
        plt.plot(ma, color='blue', linewidth=2, label=f'{window}-episode MA')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Rewards')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(episode_successes, alpha=0.3, color='green')
    if len(episode_successes) >= window:
        ma = pd.Series(episode_successes).rolling(window).mean()
        plt.plot(ma, color='green', linewidth=2, label=f'{window}-episode MA')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate')
    plt.title('Success Rate Over Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'remediation_training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Training curves saved")
    
    # 2. Action distribution pie chart
    plt.figure(figsize=(10, 6))
    labels = [env.action_names[i] for i in range(env.n_actions)]
    sizes = [action_counts[i] for i in range(env.n_actions)]
    colors = plt.cm.Set3(np.linspace(0, 1, env.n_actions))
    
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Remediation Action Distribution')
    plt.savefig(OUTPUT_DIR / 'remediation_action_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Action distribution saved")
    
    # 3. Performance summary
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ['Success Rate', 'Precision\n(1-FP Rate)', 'Avg Reward\n(normalized)']
    values = [success_rate, 1 - false_positive_rate, (np.mean(eval_rewards) + 1) / 2]
    colors = ['green', 'blue', 'orange']
    
    bars = ax.bar(metrics, values, color=colors, alpha=0.7)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.set_title('Remediation Agent Performance Summary')
    ax.axhline(y=0.8, color='red', linestyle='--', label='80% Target')
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.2%}', ha='center', va='bottom', fontsize=10)
    
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'remediation_performance_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Performance summary saved")
    
    print("\n" + "="*100)
    print("✅ AUTONOMOUS REMEDIATION TRAINING COMPLETE!")
    print("="*100)
    print(f"\nFinal Results:")
    print(f"   Success Rate: {success_rate:.2%}")
    print(f"   False Positive Rate: {false_positive_rate:.2%}")
    print(f"   Avg Reward: {np.mean(eval_rewards):.3f}")
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print()
    
    return agent, metrics_df


if __name__ == '__main__':
    agent, metrics = main()

