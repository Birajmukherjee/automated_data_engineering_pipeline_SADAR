"""
Complete FFAD Model (Fine-grained Multi-modal Anomaly Detection)
================================================================

This module implements the complete FFAD architecture by integrating:
1. Temporal-Causal Graph Construction
2. Graph Neural Network (GNN) for Multi-Modal Fusion
3. Frequency Domain Analysis

The unified model provides end-to-end anomaly detection with multi-modal
data (logs + metrics) and graph-based reasoning.

Author: Biraj Mukherjee
Date: November 2025
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
Based on: FFAD - Yang et al., "Enhancing web service anomaly detection via 
          fine-grained multi-modal association and frequency domain analysis", 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd  # type: ignore[reportMissingImports]  # pandas is installed in venv
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from .graph_builder import TemporalCausalGraph
from .multimodal_fusion import MultiModalFusionModel, networkx_to_pyg
from .frequency_filter import FrequencyDomainAnalyzer, FrequencyAnomalyDetector


class FFADModel(nn.Module):
    """
    Complete FFAD Model integrating all components.
    
    Architecture:
    1. Graph Construction: Temporal-Causal Graph from logs + metrics
    2. GNN Fusion: Multi-modal feature learning via graph attention
    3. Frequency Analysis: FFT-based spectral anomaly detection
    4. Final Fusion: Combine graph and frequency features for prediction
    """
    
    def __init__(
        self,
        # Graph parameters
        temporal_window: int = 30,
        max_nodes: int = 10000,
        
        # GNN parameters
        log_feature_dim: int = 64,
        metric_feature_dim: int = 64,
        gnn_hidden_dim: int = 128,
        gnn_output_dim: int = 64,
        num_gnn_layers: int = 3,
        num_heads: int = 4,
        
        # Frequency parameters
        freq_feature_dim: int = 32,
        
        # Fusion parameters
        fusion_hidden_dim: int = 128,
        dropout: float = 0.2
    ):
        """
        Initialize Complete FFAD Model.
        
        Args:
            temporal_window: Time window for temporal edges (seconds)
            max_nodes: Maximum nodes in graph
            log_feature_dim: Dimension of log features
            metric_feature_dim: Dimension of metric features
            gnn_hidden_dim: GNN hidden dimension
            gnn_output_dim: GNN output embedding dimension
            num_gnn_layers: Number of GNN layers
            num_heads: Number of attention heads
            freq_feature_dim: Frequency feature dimension
            fusion_hidden_dim: Final fusion layer dimension
            dropout: Dropout probability
        """
        super(FFADModel, self).__init__()
        
        # Store parameters
        self.temporal_window = temporal_window
        self.max_nodes = max_nodes
        
        # Multi-modal GNN for graph-based fusion
        self.gnn_fusion = MultiModalFusionModel(
            log_feature_dim=log_feature_dim,
            metric_feature_dim=metric_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_gnn_layers=num_gnn_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Frequency domain analyzer (not trainable, used for feature extraction)
        self.freq_analyzer = FrequencyDomainAnalyzer()
        
        # Frequency feature encoder
        self.freq_encoder = nn.Sequential(
            nn.Linear(freq_feature_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, fusion_hidden_dim // 2)
        )
        
        # Final fusion layer (GNN embeddings + Frequency features)
        self.final_fusion = nn.Sequential(
            nn.Linear(gnn_output_dim + fusion_hidden_dim // 2, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Anomaly classifier
        self.anomaly_classifier = nn.Sequential(
            nn.Linear(fusion_hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        # GNN inputs
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        node_type: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
        
        # Frequency inputs
        freq_features: Optional[torch.Tensor] = None,
        
        # Optional batch assignment
        batch: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through complete FFAD model.
        
        Args:
            node_features: Node features [num_nodes, feature_dim]
            edge_index: Edge indices [2, num_edges]
            node_type: Node types [num_nodes] (0=log, 1=metric)
            edge_type: Edge types [num_edges] (0=temporal, 1=semantic, 2=causal)
            freq_features: Frequency domain features [num_nodes, freq_dim]
            batch: Batch assignment [num_nodes] (for batched graphs)
        
        Returns:
            gnn_embeddings: GNN node embeddings [num_nodes, gnn_output_dim]
            gnn_anomaly_scores: GNN anomaly scores [num_nodes, 1]
            final_anomaly_scores: Final fused anomaly scores [num_nodes, 1]
        """
        # 1. GNN-based multi-modal fusion
        gnn_embeddings, gnn_anomaly_scores = self.gnn_fusion(
            node_features,
            edge_index,
            node_type,
            edge_type,
            batch
        )
        
        # 2. Frequency domain features
        if freq_features is not None:
            freq_embeddings = self.freq_encoder(freq_features)
        else:
            # If no frequency features provided, use zeros
            freq_embeddings = torch.zeros(
                gnn_embeddings.shape[0],
                self.freq_encoder[-1].out_features
            ).to(gnn_embeddings.device)
        
        # 3. Final fusion
        combined = torch.cat([gnn_embeddings, freq_embeddings], dim=-1)
        fused_features = self.final_fusion(combined)
        
        # 4. Final anomaly prediction
        final_anomaly_scores = self.anomaly_classifier(fused_features)
        
        return gnn_embeddings, gnn_anomaly_scores, final_anomaly_scores


class FFADPipeline:
    """
    End-to-end FFAD pipeline for anomaly detection.
    
    Handles the complete workflow:
    1. Data loading and preprocessing
    2. Graph construction
    3. Frequency feature extraction
    4. Model training/inference
    5. Results visualization
    """
    
    def __init__(
        self,
        temporal_window: int = 30,
        max_nodes: int = 10000,
        device: str = 'cpu'
    ):
        """
        Initialize FFAD Pipeline.
        
        Args:
            temporal_window: Time window for temporal edges
            max_nodes: Maximum nodes in graph
            device: Device to run on ('cpu' or 'cuda')
        """
        self.temporal_window = temporal_window
        self.max_nodes = max_nodes
        self.device = device
        
        # Graph builder
        self.graph_builder = TemporalCausalGraph(
            temporal_window=temporal_window,
            max_nodes=max_nodes
        )
        
        # Frequency analyzer
        self.freq_analyzer = FrequencyDomainAnalyzer()
        
        # Model (initialized during training)
        self.model = None
        
    def build_graph_from_data(
        self,
        metrics_df: pd.DataFrame,
        logs_df: pd.DataFrame
    ) -> Dict:
        """
        Build temporal-causal graph from logs and metrics.
        
        Args:
            metrics_df: DataFrame with metrics
            logs_df: DataFrame with logs
        
        Returns:
            graph_data: Dictionary with graph components
        """
        print("🕸️  Building Temporal-Causal Graph...")
        
        # Build graph
        self.graph_builder.build_graph_from_dataframe(
            pd.merge(
                metrics_df,
                logs_df,
                on='timestamp',
                how='outer',
                suffixes=('_metric', '_log')
            )
        )
        
        print(f"   ✓ Graph: {len(self.graph_builder.graph.nodes)} nodes, "
              f"{len(self.graph_builder.graph.edges)} edges")
        
        # Extract node features and types
        node_features_dict = self.graph_builder.node_features
        node_type_dict = {}
        
        for node_id in self.graph_builder.graph.nodes():
            node_data = self.graph_builder.graph.nodes[node_id]
            node_type = node_data.get('node_type', 'log')
            node_type_dict[node_id] = 0 if node_type == 'log' else 1
        
        # Extract edge types
        edge_type_map = {}
        for src, dst, edge_data in self.graph_builder.graph.edges(data=True):
            edge_type_name = edge_data.get('edge_type', 'temporal')
            if edge_type_name == 'temporal':
                edge_type_map[(src, dst)] = 0
            elif edge_type_name == 'semantic':
                edge_type_map[(src, dst)] = 1
            elif edge_type_name == 'causal':
                edge_type_map[(src, dst)] = 2
            else:
                edge_type_map[(src, dst)] = 0
        
        # Convert to PyG format
        pyg_data = networkx_to_pyg(
            self.graph_builder.graph,
            node_features_dict,
            node_type_dict,
            edge_type_map
        )
        
        return {
            'pyg_data': pyg_data,
            'node_mapping': {node: i for i, node in enumerate(self.graph_builder.graph.nodes())},
            'graph': self.graph_builder.graph
        }
    
    def extract_frequency_features(
        self,
        metrics_df: pd.DataFrame,
        metric_cols: List[str] = ['cpu_norm', 'mem_norm']
    ) -> torch.Tensor:
        """
        Extract frequency domain features from metrics.
        
        Args:
            metrics_df: DataFrame with metrics
            metric_cols: List of metric columns to analyze
        
        Returns:
            freq_features: Frequency features tensor [num_samples, freq_dim]
        """
        print("🔊 Extracting Frequency Features...")
        
        freq_features_list = []
        
        for col in metric_cols:
            if col not in metrics_df.columns:
                continue
            
            signal = metrics_df[col].values
            
            # Compute FFT
            frequencies, magnitudes = self.freq_analyzer.compute_fft(signal)
            
            # Spectral anomaly scores
            anomaly_scores = self.freq_analyzer.detect_spectral_anomalies(signal)
            
            # Aggregate features per sample
            mean_mag = magnitudes.mean()
            std_mag = magnitudes.std()
            max_mag = magnitudes.max()
            mean_anomaly = anomaly_scores.mean()
            
            freq_features_list.append([mean_mag, std_mag, max_mag, mean_anomaly])
        
        # Stack features
        freq_features = np.array(freq_features_list).T  # [num_samples, num_metrics * 4]
        
        # Expand to match graph nodes (simple broadcast for now)
        # In production, would have per-node frequency features
        freq_features_broadcast = np.tile(
            freq_features.mean(axis=0),
            (metrics_df.shape[0], 1)
        )
        
        print(f"   ✓ Frequency features shape: {freq_features_broadcast.shape}")
        
        return torch.tensor(freq_features_broadcast, dtype=torch.float32)
    
    def train(
        self,
        pyg_data,
        freq_features: torch.Tensor,
        labels: torch.Tensor,
        num_epochs: int = 50,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        pos_weight: float = None
    ) -> Dict[str, List[float]]:
        """
        Train FFAD model.
        
        Args:
            pyg_data: PyG graph data
            freq_features: Frequency features [num_nodes, freq_dim]
            labels: Anomaly labels [num_nodes]
            num_epochs: Number of epochs
            learning_rate: Learning rate
            batch_size: Batch size
            pos_weight: Weight for positive class (for imbalanced data)
        
        Returns:
            history: Training history
        """
        print("🤖 Training FFAD Model...")
        
        # Initialize model
        self.model = FFADModel(
            temporal_window=self.temporal_window,
            max_nodes=self.max_nodes,
            log_feature_dim=pyg_data.x.shape[1],
            metric_feature_dim=pyg_data.x.shape[1],
            freq_feature_dim=freq_features.shape[1]
        ).to(self.device)
        
        print(f"   • Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Move data to device
        pyg_data = pyg_data.to(self.device)
        freq_features = freq_features.to(self.device)
        labels = labels.to(self.device)
        
        # Optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        # Use weighted loss if pos_weight provided (for imbalanced data)
        # NOTE: We need to modify model output and use BCEWithLogitsLoss for proper class weighting
        # For now, use manual weighted BCE loss
        if pos_weight is not None:
            print(f"   • Using weighted BCE loss with pos_weight={pos_weight:.2f}")
            # Create weight tensor: weight[i] = pos_weight if label[i]==1, else 1
            def weighted_bce_loss(predictions, targets, pos_weight_val):
                # Manual BCE with class weights
                loss = -(pos_weight_val * targets * torch.log(predictions + 1e-8) + 
                        (1 - targets) * torch.log(1 - predictions + 1e-8))
                return loss.mean()
            criterion = lambda pred, target: weighted_bce_loss(pred, target, pos_weight)
        else:
            criterion = nn.BCELoss()
        
        # Training history
        history = {'loss': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
        
        # Training loop (optimized: calculate metrics less frequently)
        self.model.train()
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            
            # Forward pass
            gnn_emb, gnn_scores, final_scores = self.model(
                pyg_data.x,
                pyg_data.edge_index,
                pyg_data.node_type,
                pyg_data.edge_type if hasattr(pyg_data, 'edge_type') else None,
                freq_features
            )
            
            # Loss (on final scores)
            loss = criterion(final_scores.squeeze(), labels.float())
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Store loss (always)
            history['loss'].append(loss.item())
            
            # Calculate metrics only every 5 epochs (faster training)
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == num_epochs - 1:
                with torch.no_grad():
                    preds = (final_scores.squeeze() > 0.5).float()
                    accuracy = (preds == labels.float()).float().mean().item()
                    
                    tp = ((preds == 1) & (labels == 1)).sum().item()
                    fp = ((preds == 1) & (labels == 0)).sum().item()
                    fn = ((preds == 0) & (labels == 1)).sum().item()
                    
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                
                history['accuracy'].append(accuracy)
                history['precision'].append(precision)
                history['recall'].append(recall)
                history['f1'].append(f1)
            else:
                # Fill with last value for continuity
                if history['accuracy']:
                    history['accuracy'].append(history['accuracy'][-1])
                    history['precision'].append(history['precision'][-1])
                    history['recall'].append(history['recall'][-1])
                    history['f1'].append(history['f1'][-1])
                else:
                    history['accuracy'].append(0.0)
                    history['precision'].append(0.0)
                    history['recall'].append(0.0)
                    history['f1'].append(0.0)
            
            # Print progress every 10 epochs (reduced verbosity)
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == num_epochs - 1:
                current_f1 = history['f1'][-1] if history['f1'] else 0.0
                print(f"   Epoch {epoch+1}/{num_epochs} | Loss: {loss.item():.4f} | "
                      f"F1: {current_f1:.4f}")
        
        return history
    
    def predict(
        self,
        pyg_data,
        freq_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run inference with trained model.
        
        Args:
            pyg_data: PyG graph data
            freq_features: Frequency features
        
        Returns:
            gnn_embeddings: GNN embeddings
            gnn_scores: GNN anomaly scores
            final_scores: Final anomaly scores
        """
        if self.model is None:
            raise ValueError("Model not trained! Call train() first.")
        
        self.model.eval()
        with torch.no_grad():
            pyg_data = pyg_data.to(self.device)
            freq_features = freq_features.to(self.device)
            
            # Ensure node_type exists (default to all metrics if missing)
            if not hasattr(pyg_data, 'node_type') or pyg_data.node_type is None:
                node_type = torch.ones(pyg_data.x.shape[0], dtype=torch.long, device=self.device)
            else:
                node_type = pyg_data.node_type
            
            # Ensure edge_type exists (default to temporal if missing)
            edge_type = pyg_data.edge_type if hasattr(pyg_data, 'edge_type') and pyg_data.edge_type is not None else None
            
            gnn_emb, gnn_scores, final_scores = self.model(
                pyg_data.x,
                pyg_data.edge_index,
                node_type,
                edge_type,
                freq_features
            )
        
        return gnn_emb, gnn_scores, final_scores
    
    def save_model(self, path: str):
        """Save trained model."""
        if self.model is None:
            raise ValueError("No model to save!")
        torch.save(self.model.state_dict(), path)
        print(f"✅ Model saved to: {path}")
    
    def load_model(self, path: str, model_config: Dict):
        """Load trained model."""
        self.model = FFADModel(**model_config).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        print(f"✅ Model loaded from: {path}")


# Example usage and testing
if __name__ == '__main__':
    print("Testing Complete FFAD Model...")
    
    # Create synthetic data
    num_samples = 100
    feature_dim = 64
    freq_dim = 8
    
    # Synthetic graph
    num_nodes = num_samples * 2  # logs + metrics
    num_edges = num_samples * 10
    
    node_features = torch.randn(num_nodes, feature_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    node_type = torch.randint(0, 2, (num_nodes,))
    edge_type = torch.randint(0, 3, (num_edges,))
    freq_features = torch.randn(num_nodes, freq_dim)
    labels = torch.randint(0, 2, (num_nodes,))
    
    # Create model
    model = FFADModel(
        log_feature_dim=feature_dim,
        metric_feature_dim=feature_dim,
        freq_feature_dim=freq_dim
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Forward pass
    gnn_emb, gnn_scores, final_scores = model(
        node_features,
        edge_index,
        node_type,
        edge_type,
        freq_features
    )
    
    print(f"GNN embeddings shape: {gnn_emb.shape}")
    print(f"GNN scores shape: {gnn_scores.shape}")
    print(f"Final scores shape: {final_scores.shape}")
    print(f"Final score range: [{final_scores.min():.4f}, {final_scores.max():.4f}]")
    
    print("\n✅ Complete FFAD Model test passed!")

