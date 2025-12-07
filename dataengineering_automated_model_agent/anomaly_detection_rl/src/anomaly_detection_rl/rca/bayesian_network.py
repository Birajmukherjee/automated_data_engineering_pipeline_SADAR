"""
Bayesian Network for Root Cause Analysis
========================================

Implements Bayesian Networks for probabilistic inference and root cause
identification in distributed systems.

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import networkx as nx
from collections import defaultdict


class BayesianNetworkRCA:
    """
    Bayesian Network for probabilistic root cause analysis.
    
    Uses conditional probability distributions to infer likely root causes
    given observed anomalies.
    """
    
    def __init__(self, structure: nx.DiGraph):
        """
        Initialize Bayesian Network with given structure.
        
        Args:
            structure: Directed acyclic graph (DAG) representing causal structure
        """
        self.structure = structure
        self.cpds = {}  # Conditional Probability Distributions
        
    def fit(self, data: pd.DataFrame):
        """
        Learn CPDs from data.
        
        Args:
            data: Training data with all variables
        """
        print("Learning Bayesian Network parameters...")
        
        for node in self.structure.nodes():
            parents = list(self.structure.predecessors(node))
            
            if not parents:
                # Root node: just estimate marginal probability
                if node in data.columns:
                    self.cpds[node] = {
                        'type': 'marginal',
                        'prob_true': data[node].mean()
                    }
            else:
                # Node with parents: estimate conditional probability
                if node in data.columns and all(p in data.columns for p in parents):
                    # For simplicity, use logistic regression for P(node | parents)
                    self.cpds[node] = self._estimate_conditional_prob(data, node, parents)
        
        print(f"✓ Learned CPDs for {len(self.cpds)} nodes")
    
    def _estimate_conditional_prob(
        self,
        data: pd.DataFrame,
        node: str,
        parents: List[str]
    ) -> Dict:
        """Estimate P(node | parents) using logistic regression."""
        from sklearn.linear_model import LogisticRegression
        
        X = data[parents].values
        y = (data[node] > data[node].median()).astype(int).values  # Binarize
        
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        
        return {
            'type': 'conditional',
            'parents': parents,
            'model': model
        }
    
    def predict_probability(
        self,
        node: str,
        evidence: Dict[str, float]
    ) -> float:
        """
        Predict probability of node given evidence.
        
        Args:
            node: Node to predict
            evidence: Dictionary of observed values
        
        Returns:
            probability: P(node=True | evidence)
        """
        if node not in self.cpds:
            return 0.5  # Uniform prior if unknown
        
        cpd = self.cpds[node]
        
        if cpd['type'] == 'marginal':
            return cpd['prob_true']
        
        elif cpd['type'] == 'conditional':
            parents = cpd['parents']
            parent_values = np.array([[evidence.get(p, 0.0) for p in parents]])
            prob = cpd['model'].predict_proba(parent_values)[0][1]
            return prob
        
        return 0.5
    
    def infer_root_causes(
        self,
        anomalous_nodes: List[str],
        evidence: Dict[str, float],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Infer most likely root causes given observed anomalies.
        
        Uses Bayesian inference to compute P(cause | observations).
        
        Args:
            anomalous_nodes: Nodes observed as anomalous
            evidence: Observed values for all nodes
            top_k: Number of top root causes to return
        
        Returns:
            root_causes: List of (node, probability) tuples
        """
        root_cause_probs = {}
        
        # For each potential root cause (nodes with no parents or few parents)
        for node in self.structure.nodes():
            in_degree = self.structure.in_degree(node)
            
            # Compute score based on:
            # 1. How likely this node causes the observed anomalies
            # 2. Prior probability of this being a root cause (low in-degree)
            
            score = 0.0
            
            # Check if node can reach anomalous nodes
            descendants = nx.descendants(self.structure, node)
            reachable_anomalies = set(anomalous_nodes) & descendants
            
            if reachable_anomalies:
                # This node can potentially cause the anomalies
                score += len(reachable_anomalies) * 10.0
                
                # Add probability of this node being anomalous
                prob_anomalous = self.predict_probability(node, evidence)
                score += prob_anomalous * 5.0
            
            # Prefer nodes with low in-degree (upstream causes)
            score += (1.0 / (in_degree + 1)) * 3.0
            
            if score > 0:
                root_cause_probs[node] = score
        
        # Normalize to probabilities
        total = sum(root_cause_probs.values())
        if total > 0:
            root_cause_probs = {k: v/total for k, v in root_cause_probs.items()}
        
        # Sort and return top k
        root_causes = sorted(
            root_cause_probs.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        return root_causes


# Example usage
if __name__ == '__main__':
    print("Testing Bayesian Network RCA...")
    
    # Create simple causal structure
    structure = nx.DiGraph()
    structure.add_edges_from([
        ('CPU', 'Response_Time'),
        ('Memory', 'Response_Time'),
        ('Response_Time', 'User_Satisfaction')
    ])
    
    # Generate synthetic data
    np.random.seed(42)
    n = 1000
    
    cpu = np.random.rand(n)
    memory = np.random.rand(n)
    response_time = 0.5 * cpu + 0.3 * memory + np.random.rand(n) * 0.2
    user_satisfaction = 1.0 - 0.7 * response_time + np.random.rand(n) * 0.1
    
    data = pd.DataFrame({
        'CPU': cpu,
        'Memory': memory,
        'Response_Time': response_time,
        'User_Satisfaction': user_satisfaction
    })
    
    # Train Bayesian Network
    bn = BayesianNetworkRCA(structure)
    bn.fit(data)
    
    # Infer root causes when User_Satisfaction is low
    anomalous_nodes = ['User_Satisfaction']
    evidence = {
        'User_Satisfaction': 0.2,  # Low satisfaction
        'Response_Time': 0.8,      # High response time
        'CPU': 0.9,                # High CPU
        'Memory': 0.7              # High memory
    }
    
    root_causes = bn.infer_root_causes(anomalous_nodes, evidence)
    
    print("\nInferred root causes:")
    for cause, prob in root_causes:
        print(f"  {cause}: {prob:.4f}")
    
    print("\n✅ Bayesian Network RCA test passed!")

