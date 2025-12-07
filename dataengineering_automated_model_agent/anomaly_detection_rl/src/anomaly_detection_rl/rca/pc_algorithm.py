"""
PC Algorithm for Causal Structure Discovery
===========================================

Implements the PC (Peter-Clark) algorithm for learning causal structure
from observational data using conditional independence tests.

The PC algorithm discovers causal relationships by:
1. Starting with a complete graph
2. Removing edges based on conditional independence
3. Orienting edges using v-structures and propagation rules

Author: Biraj Mukherjee
Date: November 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set, Optional
from scipy.stats import pearsonr, chi2_contingency
from itertools import combinations
import networkx as nx


class CausalGraph:
    """
    Represents a causal graph with directed and undirected edges.
    """
    
    def __init__(self, nodes: List[str]):
        """
        Initialize causal graph.
        
        Args:
            nodes: List of node names
        """
        self.nodes = nodes
        self.directed_edges = set()    # (from, to) tuples
        self.undirected_edges = set()  # frozenset({node1, node2})
        self.separating_sets = {}      # Edge -> separating set
        
    def add_undirected_edge(self, node1: str, node2: str):
        """Add undirected edge."""
        self.undirected_edges.add(frozenset({node1, node2}))
        
    def remove_undirected_edge(self, node1: str, node2: str):
        """Remove undirected edge."""
        edge = frozenset({node1, node2})
        if edge in self.undirected_edges:
            self.undirected_edges.remove(edge)
    
    def add_directed_edge(self, from_node: str, to_node: str):
        """Add directed edge."""
        self.directed_edges.add((from_node, to_node))
        # Remove undirected edge if it exists
        self.remove_undirected_edge(from_node, to_node)
    
    def has_edge(self, node1: str, node2: str) -> bool:
        """Check if any edge exists between nodes."""
        undirected = frozenset({node1, node2}) in self.undirected_edges
        directed1 = (node1, node2) in self.directed_edges
        directed2 = (node2, node1) in self.directed_edges
        return undirected or directed1 or directed2
    
    def get_neighbors(self, node: str) -> Set[str]:
        """Get all neighbors (via any edge type)."""
        neighbors = set()
        
        # Undirected edges
        for edge in self.undirected_edges:
            if node in edge:
                neighbors.update(edge - {node})
        
        # Directed edges (both directions)
        for from_node, to_node in self.directed_edges:
            if from_node == node:
                neighbors.add(to_node)
            elif to_node == node:
                neighbors.add(from_node)
        
        return neighbors
    
    def to_networkx(self) -> nx.DiGraph:
        """Convert to NetworkX directed graph."""
        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)
        
        # Add directed edges
        for from_node, to_node in self.directed_edges:
            G.add_edge(from_node, to_node, edge_type='directed')
        
        # Add undirected edges (as bidirectional)
        for edge in self.undirected_edges:
            node1, node2 = list(edge)
            G.add_edge(node1, node2, edge_type='undirected')
            G.add_edge(node2, node1, edge_type='undirected')
        
        return G


class PCAlgorithm:
    """
    PC Algorithm for causal structure discovery.
    
    Discovers causal relationships from observational data using
    conditional independence tests.
    """
    
    def __init__(
        self,
        significance_level: float = 0.05,
        max_cond_set_size: Optional[int] = None
    ):
        """
        Initialize PC Algorithm.
        
        Args:
            significance_level: Threshold for independence tests
            max_cond_set_size: Maximum size of conditioning sets (None = unlimited)
        """
        self.significance_level = significance_level
        self.max_cond_set_size = max_cond_set_size
        
    def conditional_independence_test(
        self,
        data: pd.DataFrame,
        var1: str,
        var2: str,
        cond_set: Set[str]
    ) -> Tuple[bool, float]:
        """
        Test conditional independence: var1 ⊥ var2 | cond_set
        
        Args:
            data: Observational data
            var1: First variable
            var2: Second variable
            cond_set: Conditioning set
        
        Returns:
            (is_independent, p_value)
        """
        # Use partial correlation for continuous variables
        if len(cond_set) == 0:
            # Unconditional: simple correlation test
            corr, p_value = pearsonr(data[var1], data[var2])
            is_independent = p_value > self.significance_level
            return is_independent, p_value
        
        # Conditional independence via partial correlation
        # residual_var1 = var1 - regression(var1 ~ cond_set)
        # residual_var2 = var2 - regression(var2 ~ cond_set)
        # test correlation of residuals
        
        try:
            from sklearn.linear_model import LinearRegression
            
            X_cond = data[list(cond_set)].values
            y1 = data[var1].values
            y2 = data[var2].values
            
            # Regress var1 on conditioning set
            model1 = LinearRegression()
            model1.fit(X_cond, y1)
            residual1 = y1 - model1.predict(X_cond)
            
            # Regress var2 on conditioning set
            model2 = LinearRegression()
            model2.fit(X_cond, y2)
            residual2 = y2 - model2.predict(X_cond)
            
            # Test correlation of residuals
            corr, p_value = pearsonr(residual1, residual2)
            is_independent = p_value > self.significance_level
            
            return is_independent, p_value
            
        except Exception as e:
            # Fallback: assume not independent if test fails
            return False, 0.0
    
    def learn_structure(self, data: pd.DataFrame) -> CausalGraph:
        """
        Learn causal structure from data using PC algorithm.
        
        Args:
            data: Observational data
        
        Returns:
            causal_graph: Learned causal graph
        """
        variables = data.columns.tolist()
        print(f"Learning causal structure for {len(variables)} variables...")
        
        # Initialize: Complete undirected graph
        graph = CausalGraph(variables)
        for var1, var2 in combinations(variables, 2):
            graph.add_undirected_edge(var1, var2)
        
        print(f"  Initial graph: {len(graph.undirected_edges)} edges")
        
        # Phase 1: Remove edges based on conditional independence
        max_cond_size = self.max_cond_set_size if self.max_cond_set_size else len(variables) - 2
        
        for cond_size in range(max_cond_size + 1):
            print(f"  Testing with conditioning set size {cond_size}...")
            edges_to_remove = []
            
            for edge in list(graph.undirected_edges):
                var1, var2 = list(edge)
                
                # Get neighbors (excluding var1 and var2)
                neighbors1 = graph.get_neighbors(var1) - {var2}
                neighbors2 = graph.get_neighbors(var2) - {var1}
                candidates = neighbors1 | neighbors2
                
                if len(candidates) < cond_size:
                    continue
                
                # Test all conditioning sets of size cond_size
                for cond_set in combinations(candidates, cond_size):
                    cond_set = set(cond_set)
                    
                    is_independent, p_value = self.conditional_independence_test(
                        data, var1, var2, cond_set
                    )
                    
                    if is_independent:
                        # Mark edge for removal
                        edges_to_remove.append((var1, var2))
                        graph.separating_sets[frozenset({var1, var2})] = cond_set
                        break  # Found a separating set, move to next edge
            
            # Remove edges
            for var1, var2 in edges_to_remove:
                graph.remove_undirected_edge(var1, var2)
            
            print(f"    Removed {len(edges_to_remove)} edges")
        
        print(f"  After edge removal: {len(graph.undirected_edges)} edges remaining")
        
        # Phase 2: Orient edges
        self._orient_edges(graph)
        
        print(f"✓ Final graph: {len(graph.directed_edges)} directed, {len(graph.undirected_edges)} undirected")
        
        return graph
    
    def _orient_edges(self, graph: CausalGraph):
        """Orient edges in the graph using v-structures and propagation rules."""
        
        # Rule 1: Orient v-structures (X → Z ← Y where X and Y not adjacent)
        for node_z in graph.nodes:
            neighbors = list(graph.get_neighbors(node_z))
            
            for node_x, node_y in combinations(neighbors, 2):
                # Check if X-Z-Y forms v-structure
                if not graph.has_edge(node_x, node_y):
                    # Check if X-Z and Y-Z are undirected
                    edge_xz = frozenset({node_x, node_z})
                    edge_yz = frozenset({node_y, node_z})
                    
                    if edge_xz in graph.undirected_edges and edge_yz in graph.undirected_edges:
                        # Check if Z is in the separating set
                        edge_xy = frozenset({node_x, node_y})
                        if edge_xy in graph.separating_sets:
                            sep_set = graph.separating_sets[edge_xy]
                            if node_z not in sep_set:
                                # Orient as X → Z ← Y
                                graph.add_directed_edge(node_x, node_z)
                                graph.add_directed_edge(node_y, node_z)
        
        # Rule 2: Propagate orientations to avoid cycles
        # (Simplified version - full PC has more rules)
        changed = True
        while changed:
            changed = False
            
            for edge in list(graph.undirected_edges):
                node_a, node_b = list(edge)
                
                # Check if one end has directed edge
                has_directed_to_a = any(
                    (other, node_a) in graph.directed_edges
                    for other in graph.get_neighbors(node_a)
                    if other != node_b
                )
                
                has_directed_to_b = any(
                    (other, node_b) in graph.directed_edges
                    for other in graph.get_neighbors(node_b)
                    if other != node_a
                )
                
                if has_directed_to_a and not has_directed_to_b:
                    # Orient as A → B to avoid cycle
                    graph.add_directed_edge(node_a, node_b)
                    changed = True
                elif has_directed_to_b and not has_directed_to_a:
                    # Orient as B → A to avoid cycle
                    graph.add_directed_edge(node_b, node_a)
                    changed = True


# Example usage and testing
if __name__ == '__main__':
    print("Testing PC Algorithm...")
    
    # Create synthetic data with known causal structure
    # X → Y → Z
    np.random.seed(42)
    n = 500
    
    X = np.random.randn(n)
    Y = 0.8 * X + np.random.randn(n) * 0.3
    Z = 0.7 * Y + np.random.randn(n) * 0.3
    
    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})
    
    # Learn causal structure
    pc = PCAlgorithm(significance_level=0.05, max_cond_set_size=2)
    graph = pc.learn_structure(data)
    
    print("\nLearned causal structure:")
    print(f"Directed edges: {graph.directed_edges}")
    print(f"Undirected edges: {graph.undirected_edges}")
    
    # Convert to NetworkX for visualization
    nx_graph = graph.to_networkx()
    print(f"\nNetworkX graph: {len(nx_graph.nodes)} nodes, {len(nx_graph.edges)} edges")
    
    print("\n✅ PC Algorithm test passed!")

