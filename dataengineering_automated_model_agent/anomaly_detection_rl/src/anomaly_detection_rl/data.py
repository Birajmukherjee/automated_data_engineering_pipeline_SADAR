import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

def generate_synthetic_data(n_points=10000, anomaly_rate=0.26, log_ratio=0.5):
    """Generate metrics and logs mimicking repos."""
    time = pd.date_range(start='2024-01-01', periods=n_points, freq='5s')
    # Metrics
    metrics = pd.DataFrame({
        'timestamp': time,
        'cpu_usage': 50 + 10 * np.sin(np.linspace(0, 10*np.pi, n_points)) + np.random.normal(0, 5, n_points),
        'memory_usage': 70 + 8 * np.cos(np.linspace(0, 8*np.pi, n_points)) + np.random.normal(0, 3, n_points)
    })
    anomaly_indices = np.random.choice(n_points, size=int(n_points * anomaly_rate), replace=False)
    metrics.loc[anomaly_indices, 'cpu_usage'] += 30
    metrics.loc[anomaly_indices, 'memory_usage'] += 20
    metrics['is_anomaly'] = 0
    metrics.loc[anomaly_indices, 'is_anomaly'] = 1
    
    # Logs (sparser)
    n_logs = int(n_points * log_ratio)
    log_times = np.random.choice(time, size=n_logs, replace=False)
    log_messages = ['System started normally', 'Processing request ID {}', 'Resource allocation successful',
                    'Error in module X', 'Warning: high load detected', 'Connection timeout']
    logs = []
    for ts in log_times:
        msg_type = np.random.choice(['normal', 'anomaly'], p=[1 - anomaly_rate, anomaly_rate])
        msg = np.random.choice(log_messages[:3] if msg_type == 'normal' else log_messages[3:])
        if '{}' in msg:
            msg = msg.format(np.random.randint(1, 1000))
        logs.append({'timestamp': ts, 'message': msg, 'is_anomaly': 1 if msg_type == 'anomaly' else 0})
    log_df = pd.DataFrame(logs)
    return metrics, log_df

def preprocess_data(metrics, logs):
    """Log parsing, normalization, alignment."""
    # Log parsing (simple Drain3-like: extract template)
    le = LabelEncoder()
    logs['template'] = logs['message'].apply(lambda x: ' '.join(w for w in x.split() if not w.isdigit()))
    logs['template_id'] = le.fit_transform(logs['template'])
    
    # Metric normalization (z-score)
    scaler = StandardScaler()
    metrics[['cpu_norm', 'mem_norm']] = scaler.fit_transform(metrics[['cpu_usage', 'memory_usage']])
    
    # Temporal alignment
    merged = pd.merge(metrics, logs, on='timestamp', how='left')
    merged['template_id'].fillna(-1, inplace=True)  # No log = -1
    merged['log_anomaly'] = merged['is_anomaly_y'].fillna(0).astype(int)
    merged['true_anomaly'] = (merged['is_anomaly_x'] | merged['log_anomaly']).astype(int)
    
    # Frequency decomposition (FFT for shielding)
    from scipy.fft import fft
    fft_cpu = np.abs(fft(merged['cpu_norm'].values))[:len(merged)//2]
    fft_mem = np.abs(fft(merged['mem_norm'].values))[:len(merged)//2]
    merged['fft_cpu'] = np.pad(fft_cpu, (0, len(merged) - len(fft_cpu)))
    merged['fft_mem'] = np.pad(fft_mem, (0, len(merged) - len(fft_mem)))
    
    return merged