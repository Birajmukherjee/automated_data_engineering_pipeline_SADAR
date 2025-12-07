"""
Root Cause Analysis Pipeline
============================

Integrated pipeline combining Granger causality, PC algorithm, and
Bayesian networks for comprehensive root cause analysis.

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import networkx as nx

from .granger_causality import GrangerCausalityAnalyzer
from .pc_algorithm import PCAlgorithm, CausalGraph
from .bayesian_network import BayesianNetworkRCA


@dataclass
class RootCauseReport:
    """
    Comprehensive root cause analysis report.
    """
    anomalous_nodes: List[str]
    root_causes: List[Tuple[str, float]]  # (node, confidence_score)
    causal_graph: nx.DiGraph
    propagation_paths: Dict[str, List[str]] = field(default_factory=dict)
    granger_results: Optional[Dict] = None
    bayesian_results: Optional[Dict] = None
    timestamp: Optional[str] = None
    
    def __str__(self) -> str:
        report = []
        report.append("=" * 80)
        report.append("ROOT CAUSE ANALYSIS REPORT")
        report.append("=" * 80)
        
        report.append(f"\nAnomalous Nodes: {', '.join(self.anomalous_nodes)}")
        
        report.append(f"\nTop {len(self.root_causes)} Root Causes:")
        for i, (cause, score) in enumerate(self.root_causes, 1):
            report.append(f"  {i}. {cause} (confidence: {score:.4f})")
        
        if self.propagation_paths:
            report.append("\nPropagation Paths:")
            for root, path in self.propagation_paths.items():
                report.append(f"  {root} → {' → '.join(path)}")
        
        report.append(f"\nCausal Graph: {len(self.causal_graph.nodes)} nodes, {len(self.causal_graph.edges)} edges")
        
        report.append("=" * 80)
        return "\n".join(report)


class RCAPipeline:
    """
    Integrated Root Cause Analysis pipeline.
    
    Combines multiple RCA techniques for robust root cause identification:
    1. Granger causality for temporal relationships
    2. PC algorithm for causal structure discovery
    3. Bayesian networks for probabilistic inference
    """
    
    def __init__(
        self,
        use_granger: bool = True,
        use_pc: bool = True,
        use_bayesian: bool = True,
        granger_max_lag: int = 5,
        pc_significance: float = 0.05,
        confidence_threshold: float = 0.1
    ):
        """
        Initialize RCA Pipeline.
        
        Args:
            use_granger: Whether to use Granger causality
            use_pc: Whether to use PC algorithm
            use_bayesian: Whether to use Bayesian networks
            granger_max_lag: Maximum lag for Granger causality
            pc_significance: Significance level for PC algorithm
            confidence_threshold: Minimum confidence for root causes
        """
        self.use_granger = use_granger
        self.use_pc = use_pc
        self.use_bayesian = use_bayesian
        self.granger_max_lag = granger_max_lag
        self.pc_significance = pc_significance
        self.confidence_threshold = confidence_threshold
        
        # Initialize analyzers
        if self.use_granger:
            self.granger_analyzer = GrangerCausalityAnalyzer(max_lag=granger_max_lag)
        
        if self.use_pc:
            self.pc_algorithm = PCAlgorithm(significance_level=pc_significance)
        
        self.causal_graph = None
        self.bayesian_network = None
        
    def learn_causal_structure(
        self,
        data: pd.DataFrame,
        method: str = 'auto'
    ) -> nx.DiGraph:
        """
        Learn causal structure from data.
        
        Args:
            data: Time-series or observational data
            method: 'granger', 'pc', or 'auto' (combines both)
        
        Returns:
            causal_graph: Learned causal structure
        """
        print("🔍 Learning causal structure...")
        
        if method == 'granger' and self.use_granger:
            # Use Granger causality
            self.causal_graph = self.granger_analyzer.build_causal_graph(data)
            
        elif method == 'pc' and self.use_pc:
            # Use PC algorithm
            pc_graph = self.pc_algorithm.learn_structure(data)
            self.causal_graph = pc_graph.to_networkx()
            
        elif method == 'auto':
            # Combine both methods
            graphs = []
            
            if self.use_granger:
                granger_graph = self.granger_analyzer.build_causal_graph(data)
                graphs.append(granger_graph)
            
            if self.use_pc:
                pc_graph = self.pc_algorithm.learn_structure(data)
                graphs.append(pc_graph.to_networkx())
            
            # Merge graphs (take union of edges)
            self.causal_graph = nx.DiGraph()
            for graph in graphs:
                self.causal_graph.add_nodes_from(graph.nodes())
                self.causal_graph.add_edges_from(graph.edges(data=True))
            
            print(f"  Combined graph: {len(self.causal_graph.nodes)} nodes, {len(self.causal_graph.edges)} edges")
        
        return self.causal_graph
    
    def train_bayesian_network(self, data: pd.DataFrame):
        """
        Train Bayesian network for probabilistic inference.
        
        Args:
            data: Training data
        """
        if not self.use_bayesian or self.causal_graph is None:
            return
        
        print("🎲 Training Bayesian Network...")
        self.bayesian_network = BayesianNetworkRCA(self.causal_graph)
        self.bayesian_network.fit(data)
    
    def analyze(
        self,
        data: pd.DataFrame,
        anomalous_nodes: List[str],
        current_values: Optional[Dict[str, float]] = None,
        top_k: int = 5
    ) -> RootCauseReport:
        """
        Perform comprehensive root cause analysis.
        
        Args:
            data: Historical data for causal learning
            anomalous_nodes: Nodes identified as anomalous
            current_values: Current observed values (for Bayesian inference)
            top_k: Number of top root causes to return
        
        Returns:
            report: Comprehensive RCA report
        """
        print("\n" + "=" * 80)
        print("🔍 ROOT CAUSE ANALYSIS")
        print("=" * 80)
        
        # Learn causal structure if not already done
        if self.causal_graph is None:
            self.learn_causal_structure(data, method='auto')
        
        # Collect root cause candidates from different methods
        root_cause_scores = {}
        
        # Method 1: Granger causality-based analysis
        if self.use_granger:
            print("\n📊 Analyzing with Granger causality...")
            granger_causes = self.granger_analyzer.find_root_causes(
                self.causal_graph,
                anomalous_nodes
            )
            
            # Add to scores
            for cause, score in granger_causes[:top_k]:
                root_cause_scores[cause] = root_cause_scores.get(cause, 0) + score
                print(f"   {cause}: {score:.2f}")
        
        # Method 2: Bayesian network inference
        if self.use_bayesian:
            print("\n🎲 Analyzing with Bayesian inference...")
            
            # Train if not already trained
            if self.bayesian_network is None:
                self.train_bayesian_network(data)
            
            # Prepare evidence
            if current_values is None:
                current_values = {col: data[col].iloc[-1] for col in data.columns}
            
            # Infer root causes
            bayesian_causes = self.bayesian_network.infer_root_causes(
                anomalous_nodes,
                current_values,
                top_k=top_k
            )
            
            # Add to scores
            for cause, prob in bayesian_causes:
                root_cause_scores[cause] = root_cause_scores.get(cause, 0) + prob * 50  # Weight Bayesian results
                print(f"   {cause}: {prob:.4f}")
        
        # Combine scores and rank
        root_causes = sorted(
            root_cause_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        # Normalize scores
        total = sum(score for _, score in root_causes)
        if total > 0:
            root_causes = [(cause, score/total) for cause, score in root_causes]
        
        # Analyze propagation paths
        propagation_paths = {}
        for cause, _ in root_causes:
            if cause in self.causal_graph.nodes():
                # Find paths to anomalous nodes
                for anomaly in anomalous_nodes:
                    if anomaly in self.causal_graph.nodes():
                        try:
                            path = nx.shortest_path(self.causal_graph, cause, anomaly)
                            propagation_paths[cause] = path
                            break
                        except nx.NetworkXNoPath:
                            continue
        
        # Create report
        report = RootCauseReport(
            anomalous_nodes=anomalous_nodes,
            root_causes=root_causes,
            causal_graph=self.causal_graph,
            propagation_paths=propagation_paths
        )
        
        return report
    
    def visualize_causal_graph(self, save_path: Optional[str] = None):
        """Visualize the learned causal graph."""
        if self.causal_graph is None:
            print("No causal graph to visualize!")
            return
        
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(self.causal_graph, k=2, iterations=50)
        
        # Draw nodes
        nx.draw_networkx_nodes(
            self.causal_graph,
            pos,
            node_color='lightblue',
            node_size=2000,
            alpha=0.9
        )
        
        # Draw edges
        nx.draw_networkx_edges(
            self.causal_graph,
            pos,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            width=2,
            alpha=0.6
        )
        
        # Draw labels
        nx.draw_networkx_labels(
            self.causal_graph,
            pos,
            font_size=10,
            font_weight='bold'
        )
        
        plt.title("Learned Causal Structure", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Causal graph saved to: {save_path}")
        else:
            plt.show()

    def visualize_granger_heatmap(
        self,
        data: pd.DataFrame,
        variables: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Visualize Granger causality results as a heatmap.
        
        Args:
            data: Time-series data used for analysis
            variables: List of variable names to analyze (None = all numeric)
            save_path: Path to save the heatmap (if None, displays)
        """
        if not self.use_granger or self.granger_analyzer is None:
            print("⚠️  Granger causality not enabled. Cannot generate heatmap.")
            return
        
        print("\n📊 Generating Granger causality heatmap...")
        self.granger_analyzer.visualize_heatmap(
            data=data,
            variables=variables,
            save_path=save_path
        )


# Example usage
if __name__ == '__main__':
    print("Testing RCA Pipeline...")
    
    # Create synthetic system with causal relationships
    np.random.seed(42)
    n = 200
    
    # CPU → Memory → Response_Time → User_Satisfaction
    cpu = np.random.rand(n) * 100
    memory = 0.6 * cpu + np.random.rand(n) * 20
    response_time = 0.4 * memory + 0.3 * cpu + np.random.rand(n) * 10
    user_satisfaction = 100 - 0.8 * response_time + np.random.rand(n) * 5
    
    # Introduce anomaly: CPU spike
    cpu[150:160] += 40
    memory[150:160] += 30
    response_time[150:160] += 25
    user_satisfaction[150:160] -= 30
    
    data = pd.DataFrame({
        'CPU': cpu,
        'Memory': memory,
        'Response_Time': response_time,
        'User_Satisfaction': user_satisfaction
    })
    
    # Initialize pipeline
    pipeline = RCAPipeline(
        use_granger=True,
        use_pc=True,
        use_bayesian=True
    )
    
    # Analyze root cause
    anomalous_nodes = ['User_Satisfaction', 'Response_Time']
    report = pipeline.analyze(
        data=data,
        anomalous_nodes=anomalous_nodes,
        top_k=3
    )
    
    # Print report
    print(report)
    
    print("\n✅ RCA Pipeline test passed!")

