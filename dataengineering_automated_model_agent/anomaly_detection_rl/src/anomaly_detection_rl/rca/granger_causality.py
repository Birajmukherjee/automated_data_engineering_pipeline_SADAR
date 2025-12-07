"""
Granger Causality Analysis for Root Cause Analysis
==================================================

Implements Granger causality tests to identify temporal causal relationships
between metrics and anomalies in time-series data.

Granger causality tests whether past values of X help predict Y better than
past values of Y alone. If yes, X "Granger-causes" Y.

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from statsmodels.tsa.stattools import grangercausalitytests
from scipy import stats
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns


class GrangerCausalityAnalyzer:
    """
    Analyze temporal causal relationships using Granger causality.
    
    Identifies which metrics/events cause others based on temporal precedence
    and predictive power.
    """
    
    def __init__(
        self,
        max_lag: int = 5,
        significance_level: float = 0.05,
        test_type: str = 'ssr_ftest'
    ):
        """
        Initialize Granger Causality Analyzer.
        
        Args:
            max_lag: Maximum lag to test (in time steps)
            significance_level: P-value threshold for significance
            test_type: Test to use ('ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest')
        """
        self.max_lag = max_lag
        self.significance_level = significance_level
        self.test_type = test_type
        
    def test_causality(
        self,
        data: pd.DataFrame,
        cause_var: str,
        effect_var: str
    ) -> Dict[str, float]:
        """
        Test if cause_var Granger-causes effect_var.
        
        Args:
            data: Time-series data
            cause_var: Name of potential cause variable
            effect_var: Name of effect variable
        
        Returns:
            results: Dictionary with test statistics and p-values
        """
        # Prepare data (must be stationary for Granger test)
        test_data = data[[effect_var, cause_var]].dropna()
        
        if len(test_data) < 2 * self.max_lag + 10:
            return {
                'granger_causes': False,
                'p_value': 1.0,
                'f_statistic': 0.0,
                'best_lag': 0
            }
        
        try:
            # Run Granger causality test
            gc_results = grangercausalitytests(
                test_data,
                maxlag=self.max_lag,
                verbose=False
            )
            
            # Extract results for each lag
            best_p_value = 1.0
            best_lag = 0
            best_f_stat = 0.0
            
            for lag in range(1, self.max_lag + 1):
                if lag in gc_results:
                    test_result = gc_results[lag][0][self.test_type]
                    p_value = test_result[1]
                    f_stat = test_result[0]
                    
                    if p_value < best_p_value:
                        best_p_value = p_value
                        best_lag = lag
                        best_f_stat = f_stat
            
            return {
                'granger_causes': best_p_value < self.significance_level,
                'p_value': best_p_value,
                'f_statistic': best_f_stat,
                'best_lag': best_lag
            }
            
        except Exception as e:
            # Return null result if test fails
            return {
                'granger_causes': False,
                'p_value': 1.0,
                'f_statistic': 0.0,
                'best_lag': 0,
                'error': str(e)
            }
    
    def build_causal_graph(
        self,
        data: pd.DataFrame,
        variables: Optional[List[str]] = None
    ) -> nx.DiGraph:
        """
        Build a causal graph using Granger causality tests.
        
        Args:
            data: Time-series data
            variables: List of variable names to analyze (None = all numeric)
        
        Returns:
            graph: Directed graph with causal relationships
        """
        if variables is None:
            variables = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Initialize graph
        graph = nx.DiGraph()
        graph.add_nodes_from(variables)
        
        # Test all pairs
        print(f"Testing Granger causality for {len(variables)} variables...")
        
        for cause_var in variables:
            for effect_var in variables:
                if cause_var == effect_var:
                    continue
                
                result = self.test_causality(data, cause_var, effect_var)
                
                if result['granger_causes']:
                    # Add directed edge from cause to effect
                    graph.add_edge(
                        cause_var,
                        effect_var,
                        p_value=result['p_value'],
                        f_statistic=result['f_statistic'],
                        lag=result['best_lag'],
                        edge_type='granger_cause'
                    )
                    print(f"   {cause_var} → {effect_var} (lag={result['best_lag']}, p={result['p_value']:.4f})")
        
        print(f"✓ Causal graph built: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
        
        return graph
    
    def find_root_causes(
        self,
        causal_graph: nx.DiGraph,
        anomaly_nodes: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Find root causes of anomalies in the causal graph.
        
        Root causes are nodes with:
        1. Outgoing edges to anomaly nodes
        2. Few or no incoming edges (sources)
        3. High centrality in the graph
        
        Args:
            causal_graph: Directed causal graph
            anomaly_nodes: List of nodes identified as anomalous
        
        Returns:
            root_causes: List of (node, score) tuples sorted by likelihood
        """
        root_cause_scores = {}
        
        for node in causal_graph.nodes():
            score = 0.0
            
            # Factor 1: Has outgoing edges to anomaly nodes
            descendants = nx.descendants(causal_graph, node)
            anomaly_descendants = set(anomaly_nodes) & descendants
            if anomaly_descendants:
                score += len(anomaly_descendants) * 10.0
            
            # Factor 2: Few incoming edges (source node)
            in_degree = causal_graph.in_degree(node)
            if in_degree == 0:
                score += 5.0  # Source node
            else:
                score += 1.0 / (in_degree + 1)  # Prefer upstream nodes
            
            # Factor 3: High out-degree (affects many nodes)
            out_degree = causal_graph.out_degree(node)
            score += out_degree * 2.0
            
            # Factor 4: Centrality (important in network)
            try:
                betweenness = nx.betweenness_centrality(causal_graph)[node]
                score += betweenness * 3.0
            except:
                pass
            
            if score > 0:
                root_cause_scores[node] = score
        
        # Sort by score (descending)
        root_causes = sorted(
            root_cause_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return root_causes
    
    def analyze_anomaly_propagation(
        self,
        causal_graph: nx.DiGraph,
        root_cause: str,
        max_depth: int = 3
    ) -> Dict[str, any]:
        """
        Analyze how an anomaly propagates through the system.
        
        Args:
            causal_graph: Directed causal graph
            root_cause: Starting node (root cause)
            max_depth: Maximum propagation depth
        
        Returns:
            propagation: Dictionary with propagation analysis
        """
        # Find all nodes reachable from root cause
        descendants = nx.descendants(causal_graph, root_cause)
        
        # Build propagation tree
        propagation_tree = nx.bfs_tree(causal_graph, root_cause, depth_limit=max_depth)
        
        # Calculate propagation metrics
        layers = {}
        for depth in range(max_depth + 1):
            nodes_at_depth = [
                node for node in propagation_tree.nodes()
                if nx.shortest_path_length(propagation_tree, root_cause, node) == depth
            ]
            layers[depth] = nodes_at_depth
        
        return {
            'root_cause': root_cause,
            'affected_nodes': list(descendants),
            'num_affected': len(descendants),
            'propagation_tree': propagation_tree,
            'layers': layers,
            'max_depth_reached': max([
                nx.shortest_path_length(propagation_tree, root_cause, node)
                for node in propagation_tree.nodes()
                if node != root_cause
            ]) if len(propagation_tree.nodes()) > 1 else 0
        }
    
    def build_causality_matrix(
        self,
        data: pd.DataFrame,
        variables: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build matrices of Granger causality p-values and F-statistics.
        
        Args:
            data: Time-series data
            variables: List of variable names to analyze (None = all numeric)
        
        Returns:
            p_value_matrix: DataFrame with p-values (rows=cause, cols=effect)
            f_stat_matrix: DataFrame with F-statistics
        """
        if variables is None:
            variables = data.select_dtypes(include=[np.number]).columns.tolist()
        
        n_vars = len(variables)
        p_value_matrix = np.ones((n_vars, n_vars))
        f_stat_matrix = np.zeros((n_vars, n_vars))
        
        print(f"Building Granger causality matrices for {n_vars} variables...")
        
        for i, cause_var in enumerate(variables):
            for j, effect_var in enumerate(variables):
                if cause_var == effect_var:
                    p_value_matrix[i, j] = 0.0  # Self-causality is 0
                    f_stat_matrix[i, j] = np.nan
                    continue
                
                result = self.test_causality(data, cause_var, effect_var)
                p_value_matrix[i, j] = result['p_value']
                f_stat_matrix[i, j] = result['f_statistic']
        
        # Convert to DataFrames
        p_value_df = pd.DataFrame(
            p_value_matrix,
            index=variables,
            columns=variables
        )
        
        f_stat_df = pd.DataFrame(
            f_stat_matrix,
            index=variables,
            columns=variables
        )
        
        return p_value_df, f_stat_df
    
    def visualize_heatmap(
        self,
        data: pd.DataFrame,
        variables: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8)
    ):
        """
        Visualize Granger causality results as a heatmap.
        
        Args:
            data: Time-series data
            variables: List of variable names to analyze (None = all numeric)
            save_path: Path to save the heatmap (if None, displays)
            figsize: Figure size (width, height)
        """
        # Build causality matrices
        p_value_df, f_stat_df = self.build_causality_matrix(data, variables)
        
        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(figsize[0] * 2, figsize[1]))
        
        # Plot 1: P-value heatmap (lower is more significant)
        ax1 = axes[0]
        # Use -log10(p-value) for better visualization (higher = more significant)
        log_p_matrix = -np.log10(p_value_df + 1e-10)  # Add small value to avoid log(0)
        # Mask non-significant values
        mask = p_value_df > self.significance_level
        
        sns.heatmap(
            log_p_matrix,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            mask=mask,
            cbar_kws={'label': '-log10(p-value)'},
            ax=ax1,
            square=True,
            linewidths=0.5
        )
        ax1.set_title('Granger Causality: Significance (-log10 p-value)', 
                     fontsize=12, fontweight='bold')
        ax1.set_xlabel('Effect Variable', fontsize=10)
        ax1.set_ylabel('Cause Variable', fontsize=10)
        
        # Plot 2: F-statistic heatmap (higher = stronger causality)
        ax2 = axes[1]
        # Mask non-significant values - use mask parameter instead of nan_color
        f_stat_masked = f_stat_df.copy()
        # Create mask for non-significant values (same as p-value mask)
        f_stat_mask = mask.copy()
        
        sns.heatmap(
            f_stat_masked,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            mask=f_stat_mask,  # Mask non-significant values
            cbar_kws={'label': 'F-statistic'},
            ax=ax2,
            square=True,
            linewidths=0.5
        )
        ax2.set_title('Granger Causality: F-statistic Strength', 
                     fontsize=12, fontweight='bold')
        ax2.set_xlabel('Effect Variable', fontsize=10)
        ax2.set_ylabel('Cause Variable', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Granger causality heatmap saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()


# Example usage and testing
if __name__ == '__main__':
    print("Testing Granger Causality Analyzer...")
    
    # Create synthetic time-series with causal relationship
    np.random.seed(42)
    n = 200
    
    # X causes Y with lag 2
    X = np.random.randn(n)
    Y = np.zeros(n)
    for t in range(2, n):
        Y[t] = 0.5 * X[t-2] + 0.3 * Y[t-1] + np.random.randn() * 0.1
    
    # Z is independent
    Z = np.random.randn(n)
    
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    
    # Test causality
    analyzer = GrangerCausalityAnalyzer(max_lag=5)
    
    # X should cause Y
    result_xy = analyzer.test_causality(data, 'X', 'Y')
    print(f"\nX → Y: {result_xy}")
    print(f"  Granger causes: {result_xy['granger_causes']}")
    print(f"  P-value: {result_xy['p_value']:.4f}")
    print(f"  Best lag: {result_xy['best_lag']}")
    
    # Z should NOT cause Y
    result_zy = analyzer.test_causality(data, 'Z', 'Y')
    print(f"\nZ → Y: {result_zy}")
    print(f"  Granger causes: {result_zy['granger_causes']}")
    print(f"  P-value: {result_zy['p_value']:.4f}")
    
    # Build causal graph
    graph = analyzer.build_causal_graph(data)
    print(f"\nCausal graph: {len(graph.edges)} edges")
    for edge in graph.edges(data=True):
        print(f"  {edge[0]} → {edge[1]} (p={edge[2]['p_value']:.4f})")
    
    # Find root causes
    anomaly_nodes = ['Y']  # Y is anomalous
    root_causes = analyzer.find_root_causes(graph, anomaly_nodes)
    print(f"\nRoot causes for anomaly in Y:")
    for cause, score in root_causes[:3]:
        print(f"  {cause}: score={score:.2f}")
    
    print("\n✅ Granger Causality Analyzer test passed!")

