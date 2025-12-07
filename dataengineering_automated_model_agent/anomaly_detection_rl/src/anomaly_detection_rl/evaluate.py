import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

def evaluate_detection(model, test_data):
    X_test = test_data[['cpu_norm', 'mem_norm', 'log_anomaly', 'fft_cpu', 'fft_mem']].values
    y_test = test_data['true_anomaly'].values
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    
    with torch.no_grad():
        recon = model(X_test_tensor)
        mse = torch.mean((X_test_tensor - recon)**2, dim=1).numpy()
    
    threshold = np.quantile(mse, 0.95)
    preds = (mse > threshold).astype(int)
    return {
        'precision': precision_score(y_test, preds),
        'recall': recall_score(y_test, preds),
        'f1': f1_score(y_test, preds),
        'auroc': roc_auc_score(y_test, mse)
    }

def simulate_remediation(model, test_data, policy, n_steps=1000):
    """Simulate closed-loop: detect -> RCA -> remediate; track MTTR."""
    n_steps = min(n_steps, len(test_data))
    states = test_data[['cpu_norm', 'mem_norm', 'log_anomaly']].values[:n_steps]
    anomalies_detected = []
    recoveries = []
    mttr = []
    current_time = 0
    
    for i, state in enumerate(states):
        state_tensor = torch.tensor(state.astype(np.float32), dtype=torch.float32).unsqueeze(0)
        # Detect
        input_row = test_data.iloc[i][['cpu_norm', 'mem_norm', 'log_anomaly', 'fft_cpu', 'fft_mem']]
        input_feat = torch.tensor(input_row.values.astype(np.float32), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            recon = model(input_feat)
            mse = torch.mean((input_feat - recon)**2).item()
            anomaly_score = mse > 0.1  # Threshold from training
        anomalies_detected.append(anomaly_score)
        
        if anomaly_score:
            # RCA (simplified)
            action = policy.sample_action(state_tensor)
            if action == 1:  # Restart
                recovery_time = np.random.exponential(10)  # Simulated MTTR
            elif action == 2:  # Scale
                recovery_time = np.random.exponential(5)
            else:
                recovery_time = np.random.exponential(30)  # No action
            mttr.append(recovery_time)
            recoveries.append(action)
            current_time += recovery_time
        else:
            current_time += 1  # Normal step
    
    mean_mttr = np.mean(mttr) if mttr else 0
    false_remed = sum(1 for a, d in zip(recoveries, anomalies_detected) if a != 0 and not d)
    return mean_mttr, false_remed / len(recoveries) if recoveries else 0

def plot_results(data_b, metrics):
    """Visualization."""
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(data_b['timestamp'][:1000], data_b['cpu_norm'][:1000], label='CPU Norm')
    anoms = data_b[data_b['true_anomaly'] == 1]['timestamp'][:1000]
    plt.scatter(anoms, data_b[data_b['true_anomaly'] == 1]['cpu_norm'][:1000], color='red', label='Anomalies')
    plt.title('Sample Metrics with Anomalies')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.bar(['AUROC'], [metrics['auroc']])
    plt.title('Detection Performance')
    plt.savefig('research_model_eval.png')
    plt.show()