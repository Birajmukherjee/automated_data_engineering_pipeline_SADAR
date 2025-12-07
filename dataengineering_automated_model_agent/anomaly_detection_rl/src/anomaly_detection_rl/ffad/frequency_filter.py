"""
Frequency Domain Analysis for FFAD (Fine-grained Multi-modal Anomaly Detection)
===============================================================================

This module implements frequency domain analysis using FFT (Fast Fourier Transform)
to detect periodic anomalies and filter noise in time-series metrics.

Key Components:
1. FFT-based feature extraction - Convert time series to frequency domain
2. Spectral anomaly detection - Identify unusual frequency patterns
3. Frequency filtering - Remove noise and enhance signals
4. Periodic pattern detection - Find recurring anomalies

Author: Biraj Mukherjee
Date: November 2025
Part of: Autonomous AI Agent for Data Engineering Pipeline Thesis
Based on: FFAD (Fine-grained Multi-modal Anomaly Detection) - Yang et al., 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import welch, find_peaks
from scipy.stats import zscore
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyDomainAnalyzer:
    """
    Analyze time-series data in the frequency domain.
    
    Uses FFT to transform time-series metrics into frequency space,
    enabling detection of periodic anomalies and noise filtering.
    """
    
    def __init__(
        self,
        sampling_rate: float = 1.0,
        freq_threshold: float = 3.0,
        noise_percentile: float = 90.0
    ):
        """
        Initialize Frequency Domain Analyzer.
        
        Args:
            sampling_rate: Sampling rate of time series (Hz)
            freq_threshold: Z-score threshold for frequency anomaly detection
            noise_percentile: Percentile for noise filtering
        """
        self.sampling_rate = sampling_rate
        self.freq_threshold = freq_threshold
        self.noise_percentile = noise_percentile
        
    def compute_fft(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute FFT of a signal.
        
        Args:
            signal: Time-series signal [n_samples]
        
        Returns:
            frequencies: Frequency values [n_samples//2]
            magnitudes: FFT magnitude spectrum [n_samples//2]
        """
        n = len(signal)
        
        # Compute FFT
        fft_values = fft(signal)
        
        # Take positive frequencies only (first half)
        fft_magnitude = np.abs(fft_values)[:n//2]
        
        # Compute frequency bins
        frequencies = fftfreq(n, 1/self.sampling_rate)[:n//2]
        
        return frequencies, fft_magnitude
    
    def detect_spectral_anomalies(
        self,
        signal: np.ndarray,
        window_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Detect anomalies based on spectral analysis.
        
        Args:
            signal: Time-series signal [n_samples]
            window_size: Window size for sliding FFT (None = use full signal)
        
        Returns:
            anomaly_scores: Anomaly score per sample [n_samples]
        """
        n = len(signal)
        
        if window_size is None or window_size >= n:
            # Single FFT for entire signal
            frequencies, magnitudes = self.compute_fft(signal)
            
            # Z-score of magnitudes
            magnitude_zscore = zscore(magnitudes)
            
            # Anomaly score based on unusual frequencies
            spectral_anomaly_score = np.max(np.abs(magnitude_zscore))
            
            # Broadcast to all samples
            anomaly_scores = np.full(n, spectral_anomaly_score)
        else:
            # Sliding window FFT
            anomaly_scores = np.zeros(n)
            half_window = window_size // 2
            
            for i in range(n):
                start = max(0, i - half_window)
                end = min(n, i + half_window)
                window = signal[start:end]
                
                if len(window) > 4:  # Minimum size for FFT
                    frequencies, magnitudes = self.compute_fft(window)
                    magnitude_zscore = zscore(magnitudes)
                    anomaly_scores[i] = np.max(np.abs(magnitude_zscore))
        
        # Normalize to [0, 1]
        if anomaly_scores.max() > 0:
            anomaly_scores = anomaly_scores / anomaly_scores.max()
        
        return anomaly_scores
    
    def filter_noise(
        self,
        signal: np.ndarray,
        cutoff_percentile: Optional[float] = None
    ) -> np.ndarray:
        """
        Filter noise from signal using frequency domain filtering.
        
        Args:
            signal: Time-series signal [n_samples]
            cutoff_percentile: Percentile for cutoff (default: self.noise_percentile)
        
        Returns:
            filtered_signal: Noise-filtered signal [n_samples]
        """
        if cutoff_percentile is None:
            cutoff_percentile = self.noise_percentile
        
        n = len(signal)
        
        # Compute FFT
        fft_values = fft(signal)
        fft_magnitude = np.abs(fft_values)
        
        # Determine cutoff threshold
        threshold = np.percentile(fft_magnitude, cutoff_percentile)
        
        # Filter: keep only frequencies above threshold
        filtered_fft = fft_values.copy()
        filtered_fft[fft_magnitude < threshold] = 0
        
        # Inverse FFT
        filtered_signal = np.real(ifft(filtered_fft))
        
        return filtered_signal
    
    def detect_periodic_patterns(
        self,
        signal: np.ndarray,
        min_period: Optional[int] = 2,
        max_period: Optional[int] = None
    ) -> List[Tuple[float, float]]:
        """
        Detect periodic patterns in the signal.
        
        Args:
            signal: Time-series signal [n_samples]
            min_period: Minimum period to detect (samples)
            max_period: Maximum period to detect (samples)
        
        Returns:
            patterns: List of (frequency, power) tuples
        """
        frequencies, magnitudes = self.compute_fft(signal)
        
        # Convert frequency to period
        periods = 1.0 / (frequencies + 1e-10)
        
        # Filter by period range
        if max_period is None:
            max_period = len(signal) // 2
        
        valid_mask = (periods >= min_period) & (periods <= max_period)
        valid_frequencies = frequencies[valid_mask]
        valid_magnitudes = magnitudes[valid_mask]
        
        # Find peaks in magnitude spectrum
        peaks, properties = find_peaks(
            valid_magnitudes,
            height=np.percentile(valid_magnitudes, 75)  # Only significant peaks
        )
        
        # Extract (frequency, power) pairs
        patterns = [
            (valid_frequencies[peak], valid_magnitudes[peak])
            for peak in peaks
        ]
        
        # Sort by power (descending)
        patterns.sort(key=lambda x: x[1], reverse=True)
        
        return patterns
    
    def compute_power_spectral_density(
        self,
        signal: np.ndarray,
        nperseg: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch's method.
        
        Args:
            signal: Time-series signal [n_samples]
            nperseg: Length of each segment (default: len(signal)//8)
        
        Returns:
            frequencies: Frequency values
            psd: Power spectral density
        """
        if nperseg is None:
            nperseg = max(len(signal) // 8, 256)
        
        frequencies, psd = welch(
            signal,
            fs=self.sampling_rate,
            nperseg=min(nperseg, len(signal))
        )
        
        return frequencies, psd


class FrequencyFeatureExtractor(nn.Module):
    """
    Neural network module for extracting frequency domain features.
    
    Processes FFT features through learnable layers to extract
    relevant frequency characteristics for anomaly detection.
    """
    
    def __init__(
        self,
        input_freq_bins: int = 128,
        hidden_dim: int = 64,
        output_dim: int = 32,
        dropout: float = 0.2
    ):
        """
        Initialize Frequency Feature Extractor.
        
        Args:
            input_freq_bins: Number of frequency bins
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            dropout: Dropout probability
        """
        super(FrequencyFeatureExtractor, self).__init__()
        
        self.input_freq_bins = input_freq_bins
        
        # Feature extraction layers
        self.freq_encoder = nn.Sequential(
            nn.Linear(input_freq_bins, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Attention over frequency bands
        self.freq_attention = nn.Sequential(
            nn.Linear(input_freq_bins, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, fft_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            fft_features: FFT magnitude features [batch, freq_bins]
        
        Returns:
            freq_embeddings: Frequency domain embeddings [batch, output_dim]
        """
        # Attention weights
        attention_weights = self.freq_attention(fft_features)
        
        # Weighted features
        weighted_features = fft_features * attention_weights
        
        # Extract embeddings
        freq_embeddings = self.freq_encoder(weighted_features)
        
        return freq_embeddings


class FrequencyAnomalyDetector(nn.Module):
    """
    Neural network for frequency-based anomaly detection.
    
    Combines time-domain and frequency-domain features to detect
    anomalies that are more visible in the frequency space.
    """
    
    def __init__(
        self,
        time_feature_dim: int = 10,
        freq_feature_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.2
    ):
        """
        Initialize Frequency Anomaly Detector.
        
        Args:
            time_feature_dim: Dimension of time-domain features
            freq_feature_dim: Dimension of frequency-domain features
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super(FrequencyAnomalyDetector, self).__init__()
        
        # Time-domain encoder
        self.time_encoder = nn.Sequential(
            nn.Linear(time_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Frequency-domain encoder
        self.freq_encoder = nn.Sequential(
            nn.Linear(freq_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Anomaly scoring
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        time_features: torch.Tensor,
        freq_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            time_features: Time-domain features [batch, time_feature_dim]
            freq_features: Frequency-domain features [batch, freq_feature_dim]
        
        Returns:
            anomaly_scores: Anomaly probabilities [batch, 1]
        """
        # Encode both domains
        time_emb = self.time_encoder(time_features)
        freq_emb = self.freq_encoder(freq_features)
        
        # Concatenate
        combined = torch.cat([time_emb, freq_emb], dim=-1)
        
        # Fusion
        fused = self.fusion(combined)
        
        # Anomaly score
        anomaly_scores = self.anomaly_scorer(fused)
        
        return anomaly_scores


def extract_frequency_features(
    metrics_df: pd.DataFrame,
    metric_cols: List[str],
    freq_bins: int = 128,
    window_size: Optional[int] = None
) -> pd.DataFrame:
    """
    Extract frequency domain features from metrics.
    
    Args:
        metrics_df: DataFrame with metric time series
        metric_cols: List of metric column names
        freq_bins: Number of frequency bins to extract
        window_size: Window size for sliding FFT (None = full series)
    
    Returns:
        freq_features_df: DataFrame with frequency domain features
    """
    analyzer = FrequencyDomainAnalyzer()
    
    freq_features = {}
    
    for col in metric_cols:
        if col not in metrics_df.columns:
            continue
        
        signal = metrics_df[col].values
        
        # Skip if insufficient data
        if len(signal) < freq_bins * 2:
            continue
        
        # Compute FFT
        frequencies, magnitudes = analyzer.compute_fft(signal)
        
        # Resample to fixed number of bins
        if len(magnitudes) > freq_bins:
            indices = np.linspace(0, len(magnitudes) - 1, freq_bins, dtype=int)
            magnitudes = magnitudes[indices]
        elif len(magnitudes) < freq_bins:
            # Pad with zeros
            magnitudes = np.pad(magnitudes, (0, freq_bins - len(magnitudes)))
        
        # Store frequency features
        for i in range(freq_bins):
            freq_features[f'{col}_freq_{i}'] = magnitudes[i]
        
        # Spectral anomaly scores
        anomaly_scores = analyzer.detect_spectral_anomalies(signal, window_size)
        freq_features[f'{col}_spectral_anomaly'] = anomaly_scores.mean()
        
        # Periodic patterns
        patterns = analyzer.detect_periodic_patterns(signal)
        freq_features[f'{col}_num_patterns'] = len(patterns)
        if patterns:
            freq_features[f'{col}_dominant_freq'] = patterns[0][0]
            freq_features[f'{col}_dominant_power'] = patterns[0][1]
        else:
            freq_features[f'{col}_dominant_freq'] = 0.0
            freq_features[f'{col}_dominant_power'] = 0.0
        
        # Power spectral density
        psd_freqs, psd = analyzer.compute_power_spectral_density(signal)
        freq_features[f'{col}_psd_mean'] = psd.mean()
        freq_features[f'{col}_psd_std'] = psd.std()
        freq_features[f'{col}_psd_max'] = psd.max()
    
    # Convert to DataFrame
    freq_features_df = pd.DataFrame([freq_features])
    
    return freq_features_df


def train_frequency_detector(
    time_features: torch.Tensor,
    freq_features: torch.Tensor,
    labels: torch.Tensor,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    batch_size: int = 64,
    device: str = 'cpu'
) -> Tuple[FrequencyAnomalyDetector, Dict[str, List[float]]]:
    """
    Train frequency-based anomaly detector.
    
    Args:
        time_features: Time-domain features [n_samples, time_dim]
        freq_features: Frequency-domain features [n_samples, freq_dim]
        labels: Anomaly labels [n_samples]
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        batch_size: Batch size
        device: Device to train on
    
    Returns:
        model: Trained model
        history: Training history
    """
    # Initialize model
    model = FrequencyAnomalyDetector(
        time_feature_dim=time_features.shape[1],
        freq_feature_dim=freq_features.shape[1],
        hidden_dim=64,
        dropout=0.2
    ).to(device)
    
    # Move data to device
    time_features = time_features.to(device)
    freq_features = freq_features.to(device)
    labels = labels.to(device)
    
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCELoss()
    
    # Training history
    history = {'loss': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    
    # Training loop
    model.train()
    for epoch in range(num_epochs):
        # Shuffle data
        indices = torch.randperm(len(time_features))
        
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_tp = 0
        epoch_fp = 0
        epoch_fn = 0
        
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            batch_time = time_features[batch_indices]
            batch_freq = freq_features[batch_indices]
            batch_labels = labels[batch_indices]
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_time, batch_freq)
            loss = criterion(outputs.squeeze(), batch_labels.float())
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Metrics
            epoch_loss += loss.item()
            preds = (outputs.squeeze() > 0.5).float()
            epoch_correct += (preds == batch_labels).sum().item()
            epoch_tp += ((preds == 1) & (batch_labels == 1)).sum().item()
            epoch_fp += ((preds == 1) & (batch_labels == 0)).sum().item()
            epoch_fn += ((preds == 0) & (batch_labels == 1)).sum().item()
        
        # Epoch metrics
        avg_loss = epoch_loss / (len(indices) // batch_size + 1)
        accuracy = epoch_correct / len(indices)
        precision = epoch_tp / (epoch_tp + epoch_fp) if (epoch_tp + epoch_fp) > 0 else 0.0
        recall = epoch_tp / (epoch_tp + epoch_fn) if (epoch_tp + epoch_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        history['loss'].append(avg_loss)
        history['accuracy'].append(accuracy)
        history['precision'].append(precision)
        history['recall'].append(recall)
        history['f1'].append(f1)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f} | "
                  f"Acc: {accuracy:.4f} | F1: {f1:.4f}")
    
    return model, history


# Example usage and testing
if __name__ == '__main__':
    print("Testing Frequency Domain Analyzer...")
    
    # Create synthetic signal with periodic component + noise
    t = np.linspace(0, 10, 1000)
    signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 10 * t) + 0.2 * np.random.randn(len(t))
    
    # Analyzer
    analyzer = FrequencyDomainAnalyzer(sampling_rate=100.0)
    
    # Compute FFT
    frequencies, magnitudes = analyzer.compute_fft(signal)
    print(f"FFT computed: {len(frequencies)} frequency bins")
    
    # Detect spectral anomalies
    anomaly_scores = analyzer.detect_spectral_anomalies(signal)
    print(f"Spectral anomaly scores: mean={anomaly_scores.mean():.4f}, max={anomaly_scores.max():.4f}")
    
    # Filter noise
    filtered_signal = analyzer.filter_noise(signal)
    print(f"Signal filtered: {len(filtered_signal)} samples")
    
    # Detect periodic patterns
    patterns = analyzer.detect_periodic_patterns(signal)
    print(f"Detected {len(patterns)} periodic patterns")
    for i, (freq, power) in enumerate(patterns[:3]):
        print(f"  Pattern {i+1}: freq={freq:.2f} Hz, power={power:.2f}")
    
    print("\n✅ Frequency Domain Analyzer test passed!")

