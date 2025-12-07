"""
Temporal-Causal Graph Builder for FFAD (Fine-grained Multi-modal Anomaly Detection)

This module constructs graphs that connect logs and metrics based on:
1. Temporal proximity (co-occurrence in time)
2. Causal relationships (learned or domain-based)
3. Semantic similarity (log templates, metric names)

Author: Biraj Mukherjee
Date: November 2025
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
"""

import networkx as nx
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Set
from datetime import datetime, timedelta
from collections import defaultdict
import torch
from scipy.spatial.distance import cosine


class TemporalCausalGraph:
    """
    Build a temporal-causal graph connecting logs and metrics.
    
    Graph Structure:
        - Nodes: Logs and metrics at specific timestamps
        - Edges: Temporal proximity, causal relationships, semantic similarity
    
    Edge Types:
        1. Temporal: Nodes within time window
        2. Causal: Learned causal relationships (e.g., Granger causality)
        3. Semantic: Similar log templates or metric names
    """
    
    def __init__(
        self,
        temporal_window: int = 60,  # seconds
        similarity_threshold: float = 0.7,
        use_causal_edges: bool = True,
        max_nodes: int = 10000
    ):
        """
        Initialize the graph builder.
        
        Args:
            temporal_window: Time window (seconds) for temporal edges
            similarity_threshold: Minimum similarity for semantic edges
            use_causal_edges: Whether to add causal edges
            max_nodes: Maximum nodes (for memory management)
        """
        self.graph = nx.DiGraph()
        self.temporal_window = temporal_window
        self.similarity_threshold = similarity_threshold
        self.use_causal_edges = use_causal_edges
        self.max_nodes = max_nodes
        
        # Node tracking
        self.log_nodes: List[str] = []
        self.metric_nodes: List[str] = []
        self.node_features: Dict[str, np.ndarray] = {}
        self.node_timestamps: Dict[str, datetime] = {}
        
        # Template and metric name tracking (for semantic edges)
        self.template_to_nodes: Dict[str, List[str]] = defaultdict(list)
        self.metric_name_to_nodes: Dict[str, List[str]] = defaultdict(list)
        
    def add_log_node(
        self,
        log_id: str,
        timestamp: datetime,
        template: str,
        features: np.ndarray,
        is_anomaly: bool = False,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Add a log entry as a node in the graph.
        
        Args:
            log_id: Unique identifier for the log
            timestamp: Timestamp of the log
            template: Log template (parsed structure)
            features: Feature vector for the log (embeddings)
            is_anomaly: Whether this log is anomalous
            metadata: Additional metadata (level, component, etc.)
        
        Returns:
            node_id: The created node ID
        """
        node_id = f"log_{log_id}"
        
        # Add node with attributes
        self.graph.add_node(
            node_id,
            node_type='log',
            timestamp=timestamp,
            template=template,
            features=features,
            is_anomaly=is_anomaly,
            metadata=metadata or {}
        )
        
        # Track node
        self.log_nodes.append(node_id)
        self.node_features[node_id] = features
        self.node_timestamps[node_id] = timestamp
        self.template_to_nodes[template].append(node_id)
        
        return node_id
    
    def add_metric_node(
        self,
        metric_id: str,
        timestamp: datetime,
        metric_name: str,
        value: float,
        features: np.ndarray,
        is_anomaly: bool = False,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Add a metric data point as a node in the graph.
        
        Args:
            metric_id: Unique identifier for the metric
            timestamp: Timestamp of the metric
            metric_name: Name of the metric (e.g., 'cpu_usage')
            value: Metric value
            features: Feature vector for the metric
            is_anomaly: Whether this metric is anomalous
            metadata: Additional metadata (host, service, etc.)
        
        Returns:
            node_id: The created node ID
        """
        node_id = f"metric_{metric_id}"
        
        # Add node with attributes
        self.graph.add_node(
            node_id,
            node_type='metric',
            timestamp=timestamp,
            metric_name=metric_name,
            value=value,
            features=features,
            is_anomaly=is_anomaly,
            metadata=metadata or {}
        )
        
        # Track node
        self.metric_nodes.append(node_id)
        self.node_features[node_id] = features
        self.node_timestamps[node_id] = timestamp
        self.metric_name_to_nodes[metric_name].append(node_id)
        
        return node_id
    
    def add_temporal_edge(
        self,
        source: str,
        target: str,
        weight: float = 1.0
    ):
        """
        Add a temporal edge between two nodes that are close in time.
        
        Args:
            source: Source node ID
            target: Target node ID
            weight: Edge weight (inverse of time difference)
        """
        self.graph.add_edge(
            source,
            target,
            edge_type='temporal',
            weight=weight
        )
    
    def add_causal_edge(
        self,
        source: str,
        target: str,
        causal_strength: float,
        causal_method: str = 'granger'
    ):
        """
        Add a causal edge indicating source causes/influences target.
        
        Args:
            source: Source node ID (cause)
            target: Target node ID (effect)
            causal_strength: Strength of causal relationship (0-1)
            causal_method: Method used to detect causality
        """
        self.graph.add_edge(
            source,
            target,
            edge_type='causal',
            weight=causal_strength,
            method=causal_method
        )
    
    def add_semantic_edge(
        self,
        source: str,
        target: str,
        similarity: float
    ):
        """
        Add a semantic edge between similar nodes.
        
        Args:
            source: Source node ID
            target: Target node ID
            similarity: Semantic similarity score (0-1)
        """
        self.graph.add_edge(
            source,
            target,
            edge_type='semantic',
            weight=similarity
        )
    
    def build_temporal_edges(self):
        """
        Build temporal edges between nodes within the temporal window.
        Connects logs and metrics that occur close in time.
        """
        print("Building temporal edges...")
        
        # Sort all nodes by timestamp
        all_nodes = [(node_id, ts) for node_id, ts in self.node_timestamps.items()]
        all_nodes.sort(key=lambda x: x[1])
        
        edge_count = 0
        
        # Sliding window approach
        for i, (node_i, ts_i) in enumerate(all_nodes):
            # Look ahead within temporal window
            for j in range(i + 1, len(all_nodes)):
                node_j, ts_j = all_nodes[j]
                
                time_diff = (ts_j - ts_i).total_seconds()
                
                # Stop if outside window
                if time_diff > self.temporal_window:
                    break
                
                # Calculate edge weight (closer in time = higher weight)
                weight = 1.0 - (time_diff / self.temporal_window)
                
                # Add bidirectional edges
                self.add_temporal_edge(node_i, node_j, weight)
                self.add_temporal_edge(node_j, node_i, weight)
                edge_count += 2
        
        print(f"Added {edge_count} temporal edges")
    
    def build_semantic_edges(self):
        """
        Build semantic edges between similar nodes.
        - Logs with same template are similar
        - Metrics with same name are similar
        """
        print("Building semantic edges...")
        edge_count = 0
        
        # Connect logs with same template
        for template, nodes in self.template_to_nodes.items():
            if len(nodes) > 1:
                # Connect all nodes with this template
                for i, node_i in enumerate(nodes):
                    for node_j in nodes[i+1:]:
                        # Calculate semantic similarity from features
                        sim = self._calculate_similarity(node_i, node_j)
                        
                        if sim >= self.similarity_threshold:
                            self.add_semantic_edge(node_i, node_j, sim)
                            self.add_semantic_edge(node_j, node_i, sim)
                            edge_count += 2
        
        # Connect metrics with same name
        for metric_name, nodes in self.metric_name_to_nodes.items():
            if len(nodes) > 1:
                # Connect consecutive metric readings
                for i in range(len(nodes) - 1):
                    node_i = nodes[i]
                    node_j = nodes[i + 1]
                    
                    # High similarity for same metric
                    self.add_semantic_edge(node_i, node_j, 0.95)
                    self.add_semantic_edge(node_j, node_i, 0.95)
                    edge_count += 2
        
        print(f"Added {edge_count} semantic edges")
    
    def build_causal_edges(
        self,
        causal_matrix: Optional[np.ndarray] = None,
        metric_names: Optional[List[str]] = None
    ):
        """
        Build causal edges based on learned causal relationships.
        
        Args:
            causal_matrix: NxN matrix where entry (i,j) indicates
                          strength of causal relationship from i to j
            metric_names: List of metric names corresponding to matrix rows/cols
        """
        if not self.use_causal_edges or causal_matrix is None:
            return
        
        print("Building causal edges...")
        edge_count = 0
        
        # Build causal edges between metric types
        for i, source_metric in enumerate(metric_names):
            for j, target_metric in enumerate(metric_names):
                if i == j:
                    continue
                
                causal_strength = causal_matrix[i, j]
                
                # Only add strong causal relationships
                if causal_strength > 0.1:
                    # Connect all nodes of these metric types
                    source_nodes = self.metric_name_to_nodes[source_metric]
                    target_nodes = self.metric_name_to_nodes[target_metric]
                    
                    for src in source_nodes:
                        for tgt in target_nodes:
                            # Only connect if temporally reasonable
                            ts_src = self.node_timestamps[src]
                            ts_tgt = self.node_timestamps[tgt]
                            
                            # Causal edge: source before or same time as target
                            if ts_src <= ts_tgt:
                                time_diff = (ts_tgt - ts_src).total_seconds()
                                if time_diff <= self.temporal_window * 2:
                                    self.add_causal_edge(
                                        src, tgt, causal_strength, 'granger'
                                    )
                                    edge_count += 1
        
        print(f"Added {edge_count} causal edges")
    
    def build_graph_from_dataframe(
        self,
        df: pd.DataFrame,
        log_feature_extractor=None,
        metric_feature_extractor=None
    ):
        """
        Build the complete graph from a preprocessed dataframe.
        
        Args:
            df: Preprocessed dataframe with logs and metrics
            log_feature_extractor: Function to extract log features
            metric_feature_extractor: Function to extract metric features
        """
        print(f"Building graph from dataframe with {len(df)} rows...")
        
        # Default feature extractors
        if log_feature_extractor is None:
            log_feature_extractor = self._default_log_features
        if metric_feature_extractor is None:
            metric_feature_extractor = self._default_metric_features
        
        # Add nodes
        for idx, row in df.iterrows():
            timestamp = pd.to_datetime(row['timestamp'])
            
            # Add log node if log data present
            if 'EventTemplate' in row and pd.notna(row['EventTemplate']):
                log_features = log_feature_extractor(row)
                self.add_log_node(
                    log_id=f"{idx}_log",
                    timestamp=timestamp,
                    template=row['EventTemplate'],
                    features=log_features,
                    is_anomaly=bool(row.get('log_anomaly', 0))
                )
            
            # Add metric nodes - only for numeric columns
            # Exclude non-numeric and special columns
            exclude_cols = ['timestamp', 'EventTemplate', 'log_anomaly', 'true_anomaly', 'Content',
                          'LineId', 'Label', 'Timestamp', 'Date', 'Node', 'Time', 'NodeRepeat',
                          'Type', 'Component', 'Level', 'EventId', 'is_anomaly', 'template_id']
            
            metric_cols = [col for col in df.columns if col not in exclude_cols]
            
            # Further filter to only numeric types
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            metric_cols = [col for col in metric_cols if col in numeric_cols]
            
            for metric_name in metric_cols:
                if pd.notna(row[metric_name]):
                    metric_features = metric_feature_extractor(row, metric_name)
                    self.add_metric_node(
                        metric_id=f"{idx}_{metric_name}",
                        timestamp=timestamp,
                        metric_name=metric_name,
                        value=float(row[metric_name]),
                        features=metric_features,
                        is_anomaly=bool(row.get('true_anomaly', 0))
                    )
            
            # Memory management: limit nodes
            if len(self.graph.nodes) >= self.max_nodes:
                print(f"Reached max nodes ({self.max_nodes}), stopping...")
                break
        
        print(f"Added {len(self.graph.nodes)} nodes")
        
        # Build edges
        self.build_temporal_edges()
        self.build_semantic_edges()
        
        print(f"Graph complete: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")
    
    def _calculate_similarity(self, node_i: str, node_j: str) -> float:
        """Calculate cosine similarity between node features."""
        feat_i = self.node_features[node_i]
        feat_j = self.node_features[node_j]
        
        # Cosine similarity: 1 - cosine_distance
        similarity = 1.0 - cosine(feat_i, feat_j)
        return max(0.0, similarity)  # Ensure non-negative
    
    def _default_log_features(self, row: pd.Series) -> np.ndarray:
        """Default log feature extraction (simple hash-based)."""
        template = row.get('EventTemplate', '')
        
        # Simple feature: hash of template (for demo)
        # In production, use BERT/LogBERT embeddings
        feature_dim = 64
        hash_val = hash(template) % (2**32)
        np.random.seed(hash_val)
        features = np.random.randn(feature_dim)
        
        return features / np.linalg.norm(features)  # Normalize
    
    def _default_metric_features(self, row: pd.Series, metric_name: str) -> np.ndarray:
        """Default metric feature extraction."""
        value = row.get(metric_name, 0.0)
        
        # Create feature vector: [value, squared, log, derivative_approximation]
        features = np.array([
            value,
            value ** 2,
            np.log1p(abs(value)),
            value * 0.1  # Placeholder for derivative
        ])
        
        # Add metric name embedding (simple hash)
        hash_val = hash(metric_name) % (2**32)
        np.random.seed(hash_val)
        name_features = np.random.randn(60)
        
        features = np.concatenate([features, name_features])
        
        return features / np.linalg.norm(features)  # Normalize
    
    def get_adjacency_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get adjacency matrix representation of the graph.
        
        Returns:
            adj_matrix: NxN adjacency matrix
            node_list: List of node IDs (order matches matrix)
        """
        node_list = list(self.graph.nodes())
        n = len(node_list)
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        
        adj_matrix = np.zeros((n, n))
        
        for source, target, data in self.graph.edges(data=True):
            i = node_to_idx[source]
            j = node_to_idx[target]
            adj_matrix[i, j] = data.get('weight', 1.0)
        
        return adj_matrix, node_list
    
    def get_node_features_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get node features as a matrix.
        
        Returns:
            feature_matrix: NxD matrix of node features
            node_list: List of node IDs (order matches matrix)
        """
        node_list = list(self.graph.nodes())
        
        if not node_list:
            return np.array([]), []
        
        # Stack all features
        feature_matrix = np.stack([
            self.node_features[node] for node in node_list
        ])
        
        return feature_matrix, node_list
    
    def get_pytorch_geometric_data(self):
        """
        Convert graph to PyTorch Geometric Data format.
        
        Returns:
            Data object compatible with PyTorch Geometric GNN models
        """
        try:
            from torch_geometric.data import Data
        except ImportError:
            raise ImportError("PyTorch Geometric not installed. Install: pip install torch-geometric")
        
        # Get node features
        feature_matrix, node_list = self.get_node_features_matrix()
        x = torch.from_numpy(feature_matrix).float()
        
        # Get edge index (COO format)
        edge_index = []
        edge_weight = []
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        
        for source, target, data in self.graph.edges(data=True):
            i = node_to_idx[source]
            j = node_to_idx[target]
            edge_index.append([i, j])
            edge_weight.append(data.get('weight', 1.0))
        
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weight, dtype=torch.float)
        
        # Get labels (anomaly or not)
        y = torch.tensor([
            self.graph.nodes[node].get('is_anomaly', 0)
            for node in node_list
        ], dtype=torch.long)
        
        # Create PyTorch Geometric Data object
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight, y=y)
        
        return data
    
    def visualize(self, output_path: str = 'graph_visualization.png', max_nodes: int = 100):
        """
        Visualize the graph (for small graphs).
        
        Args:
            output_path: Path to save visualization
            max_nodes: Maximum nodes to visualize
        """
        import matplotlib.pyplot as plt
        
        if len(self.graph.nodes) > max_nodes:
            print(f"Graph too large ({len(self.graph.nodes)} nodes). "
                  f"Sampling {max_nodes} nodes for visualization.")
            # Sample nodes
            sampled_nodes = list(self.graph.nodes())[:max_nodes]
            subgraph = self.graph.subgraph(sampled_nodes)
        else:
            subgraph = self.graph
        
        # Color nodes by type
        node_colors = []
        for node in subgraph.nodes():
            node_type = subgraph.nodes[node]['node_type']
            is_anomaly = subgraph.nodes[node].get('is_anomaly', False)
            
            if is_anomaly:
                node_colors.append('red')
            elif node_type == 'log':
                node_colors.append('lightblue')
            else:  # metric
                node_colors.append('lightgreen')
        
        plt.figure(figsize=(15, 10))
        pos = nx.spring_layout(subgraph, k=0.5, iterations=50)
        
        nx.draw(
            subgraph,
            pos,
            node_color=node_colors,
            with_labels=False,
            node_size=100,
            alpha=0.7,
            edge_color='gray',
            width=0.5
        )
        
        plt.title(f"Temporal-Causal Graph ({len(subgraph.nodes)} nodes, {len(subgraph.edges)} edges)")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Visualization saved to {output_path}")
    
    def get_statistics(self) -> Dict:
        """Get graph statistics."""
        stats = {
            'num_nodes': len(self.graph.nodes),
            'num_edges': len(self.graph.edges),
            'num_log_nodes': len(self.log_nodes),
            'num_metric_nodes': len(self.metric_nodes),
            'avg_degree': np.mean([d for _, d in self.graph.degree()]) if self.graph.nodes else 0,
            'num_anomaly_nodes': sum(1 for n in self.graph.nodes 
                                     if self.graph.nodes[n].get('is_anomaly', False))
        }
        
        # Edge type breakdown
        edge_types = defaultdict(int)
        for _, _, data in self.graph.edges(data=True):
            edge_types[data.get('edge_type', 'unknown')] += 1
        
        stats['edge_types'] = dict(edge_types)
        
        return stats


# Example usage
if __name__ == "__main__":
    # Example: Build a simple graph
    print("Testing TemporalCausalGraph...")
    
    graph_builder = TemporalCausalGraph(temporal_window=60)
    
    # Add some sample nodes
    base_time = datetime.now()
    
    # Add logs
    graph_builder.add_log_node(
        log_id="1",
        timestamp=base_time,
        template="Error in service X",
        features=np.random.randn(64),
        is_anomaly=True
    )
    
    graph_builder.add_log_node(
        log_id="2",
        timestamp=base_time + timedelta(seconds=30),
        template="Warning: High latency",
        features=np.random.randn(64),
        is_anomaly=False
    )
    
    # Add metrics
    graph_builder.add_metric_node(
        metric_id="1",
        timestamp=base_time + timedelta(seconds=15),
        metric_name="cpu_usage",
        value=0.85,
        features=np.random.randn(64),
        is_anomaly=True
    )
    
    graph_builder.add_metric_node(
        metric_id="2",
        timestamp=base_time + timedelta(seconds=45),
        metric_name="memory_usage",
        value=0.65,
        features=np.random.randn(64),
        is_anomaly=False
    )
    
    # Build edges
    graph_builder.build_temporal_edges()
    graph_builder.build_semantic_edges()
    
    # Get statistics
    stats = graph_builder.get_statistics()
    print("\nGraph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print("\n✅ Graph builder test complete!")

