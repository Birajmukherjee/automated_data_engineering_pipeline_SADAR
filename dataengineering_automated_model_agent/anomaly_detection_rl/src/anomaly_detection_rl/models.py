import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import networkx as nx
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

class FFADAutoencoder(nn.Module):
    def __init__(self, input_dim=5):  # cpu_norm, mem_norm, log_anomaly, fft_cpu, fft_mem
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8), nn.ReLU(),
            nn.Linear(8, 4)  # Latent
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(),
            nn.Linear(8, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def build_temporal_graph(data):
    """Graph alignment for modalities."""
    G = nx.Graph()
    for i, row in data.iterrows():
        node_id = i
        G.add_node(node_id, type='metric', ts=row['timestamp'], cpu=row['cpu_norm'], mem=row['mem_norm'])
        if row['template_id'] != -1:
            log_node = f"log_{i}"
            G.add_node(log_node, type='log', ts=row['timestamp'], template=row['template_id'])
            G.add_edge(node_id, log_node, weight=1.0)  # Temporal link
    return G

def train_detect_model(train_data, save_path=None):
    X = train_data[['cpu_norm', 'mem_norm', 'log_anomaly', 'fft_cpu', 'fft_mem']].values
    y = train_data['true_anomaly'].values
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2)
    
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    model = FFADAutoencoder()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    dataset = TensorDataset(X_tensor, X_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    for epoch in range(50):
        for batch_x, _ in loader:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
    
    # Save model if path is provided
    if save_path:
        torch.save({
            'model_state_dict': model.state_dict(),
            'input_dim': 5,
            'epoch': 50
        }, save_path)
        print(f"Model saved to {save_path}")
    
    return model

def load_detect_model(load_path):
    """Load a saved detection model."""
    checkpoint = torch.load(load_path)
    model = FFADAutoencoder(input_dim=checkpoint['input_dim'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded from {load_path}")
    return model

def rca_granger(data, maxlag=5):
    """Granger causality test."""
    gc_cpu_mem = grangercausalitytests(data[['cpu_norm', 'mem_norm']], maxlag=maxlag, verbose=False)
    causes = {}
    if gc_cpu_mem[maxlag][0]['ssr_ftest'][1] < 0.05:
        causes['cpu -> mem'] = True
    gc_mem_cpu = grangercausalitytests(data[['mem_norm', 'cpu_norm']], maxlag=maxlag, verbose=False)
    if gc_mem_cpu[maxlag][0]['ssr_ftest'][1] < 0.05:
        causes['mem -> cpu'] = True
    return causes

def rca_pc_graph(anomaly_indices, graph):
    """Simple PC: subgraph for anomalies."""
    subgraph = graph.subgraph(anomaly_indices)
    return list(nx.connected_components(subgraph))  # Root cause clusters

class SafePPO(nn.Module):
    def __init__(self, state_dim=3, action_dim=3):  # State: anomaly score, cpu, mem; Actions: [do_nothing, restart, scale]
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, action_dim), nn.Softmax(dim=-1))
        self.critic = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 1))
    
    def forward(self, state):
        probs = self.actor(state)
        value = self.critic(state)
        return probs, value
    
    def sample_action(self, state, uncertainty_threshold=0.8):
        probs, _ = self(state)
        # Sample action from probability distribution
        action = torch.multinomial(probs, 1).item()
        # Calculate uncertainty as entropy of the distribution
        entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
        max_entropy = -torch.log(torch.tensor(1.0 / probs.shape[-1])).item()
        normalized_uncertainty = entropy / max_entropy if max_entropy > 0 else 0
        if normalized_uncertainty > uncertainty_threshold:
            action = 0  # Safe: do nothing when uncertain
        return action