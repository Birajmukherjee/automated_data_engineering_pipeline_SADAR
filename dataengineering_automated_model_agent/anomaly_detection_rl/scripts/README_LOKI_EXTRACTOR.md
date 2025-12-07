# Grafana Loki Log Extractor

Extract logs from Grafana Loki and structure them in LogHub CSV format.

## Overview

This script extracts logs from your Grafana Loki instance and converts them into structured CSV files compatible with the LogHub format:

- **`*_templates.csv`**: Unique log event templates with placeholders
- **`*_structured.csv`**: Structured logs with timestamps, levels, components, and event IDs

## Prerequisites

```bash
pip install requests pandas
```

## Setup

### 1. Create Grafana API Token

1. Go to your Grafana instance: https://grafana.maersk.io
2. Navigate to: **Configuration** → **API Keys**
3. Click **New API Key**
4. Name it (e.g., "Log Extractor")
5. Set role to **Viewer** (read-only access)
6. Copy the generated token

### 2. Set Environment Variable

```bash
# Set your API token
export GRAFANA_API_TOKEN='your-api-token-here'
```

Or create a `.env` file:
```bash
GRAFANA_API_TOKEN=your-api-token-here
```

## Usage

### Basic Usage

```bash
python scripts/loki_log_extractor.py
```

This will:
- Connect to `https://grafana.maersk.io`
- Query logs from `k8s_cluster="hybrid-cloud-prod-aks1-emea", namespace="apmt-cdh"`
- Extract last 7 days of logs
- Create `apmt_cdh_logs_templates.csv` and `apmt_cdh_logs_structured.csv`

### Custom Usage in Python

```python
from loki_log_extractor import extract_from_grafana_url

# Extract logs with custom parameters
extract_from_grafana_url(
    grafana_url="https://grafana.maersk.io",
    query='{k8s_cluster="hybrid-cloud-prod-aks1-emea", namespace="apmt-cdh"}',
    days=7,
    output_prefix="my_logs",
    api_token="your-token-here"
)
```

### Advanced Usage

```python
from loki_log_extractor import LokiLogExtractor
from datetime import datetime, timedelta

# Initialize extractor
extractor = LokiLogExtractor(
    grafana_url="https://grafana.maersk.io",
    api_token="your-token-here"
)

# Custom time range
end_time = datetime.now()
start_time = end_time - timedelta(hours=12)

# Extract logs with custom query
query = '{k8s_cluster="hybrid-cloud-prod-aks1-emea", namespace="apmt-cdh", level="error"}'
logs = extractor.extract_logs(query, start_time, end_time, limit=10000)

# Structure logs
templates_df, structured_df = extractor.structure_logs(logs)

# Save
templates_df.to_csv('error_logs_templates.csv', index=False)
structured_df.to_csv('error_logs_structured.csv', index=False)
```

## Output Format

### Templates CSV (`*_templates.csv`)

```csv
EventId,EventTemplate
E1,attempt_<*>: Committed
E2,Block <*> stored as bytes in memory (estimated size <*>, free <*>)
E3,Connecting to driver: spark://<*>
...
```

### Structured CSV (`*_structured.csv`)

```csv
LineId,Date,Time,Level,Component,Content,EventId,EventTemplate
1,23/11/02,10:30:45,INFO,executor,Successfully started service on port 8080,E1,Successfully started service on port <*>
2,23/11/02,10:30:46,ERROR,storage,Failed to connect to database,E2,Failed to connect to <*>
...
```

## LogQL Query Examples

### Basic Queries

```python
# All logs from namespace
query = '{namespace="apmt-cdh"}'

# Logs from specific cluster and namespace
query = '{k8s_cluster="hybrid-cloud-prod-aks1-emea", namespace="apmt-cdh"}'

# Filter by level
query = '{namespace="apmt-cdh"} |= "ERROR"'

# Filter by pod
query = '{namespace="apmt-cdh", pod=~"app-.*"}'
```

### Advanced Queries

```python
# Multiple conditions
query = '{namespace="apmt-cdh"} |= "error" |= "failed"'

# Regex filter
query = '{namespace="apmt-cdh"} |~ "error|failed|exception"'

# Exclude patterns
query = '{namespace="apmt-cdh"} != "debug"'

# Parse JSON logs
query = '{namespace="apmt-cdh"} | json | level="error"'
```

## Troubleshooting

### Issue: "No logs extracted"

**Solutions:**
1. Check your API token is valid
2. Verify you have access to the namespace
3. Try a broader time range
4. Test the query in Grafana UI first

### Issue: "Authentication failed"

**Solutions:**
1. Recreate API token with Viewer role
2. Check token is set correctly: `echo $GRAFANA_API_TOKEN`
3. Ensure VPN is connected if required

### Issue: "Connection timeout"

**Solutions:**
1. Check network connectivity
2. Verify Grafana URL is correct
3. Increase timeout in the code
4. Try during off-peak hours

### Issue: "Too many logs, script slow"

**Solutions:**
1. Reduce time range (use `days=1` instead of `days=7`)
2. Add filters to your query (e.g., specific pod or level)
3. Process logs in batches
4. Increase limit parameter

## Integration with Anomaly Detection

Once you have structured logs, use them to train anomaly detection models:

```python
from anomaly_detection_rl import (
    load_real_log_data,
    load_multiple_metric_files,
    preprocess_real_data,
    train_detect_model
)

# Load your extracted logs
logs = pd.read_csv('apmt_cdh_logs_structured.csv')

# Convert to format expected by anomaly detection
# (add preprocessing as needed)

# Train model
model = train_detect_model(data, save_path='saved_models/apmt_cdh_model.pth')
```

## Alternative: Manual Export

If API access is restricted, you can manually export logs:

1. Go to your Grafana Loki explore page
2. Run your query
3. Click **Inspector** → **Data** → **Download CSV**
4. Use the downloaded CSV with the structuring functions:

```python
from loki_log_extractor import LokiLogExtractor
import pandas as pd

# Load manually exported logs
df = pd.read_csv('grafana_export.csv')

# Convert to log format
logs = [{'timestamp': row['timestamp'], 'log_line': row['line']} 
        for _, row in df.iterrows()]

# Structure logs
extractor = LokiLogExtractor('', '')
templates_df, structured_df = extractor.structure_logs(logs)
```

## Best Practices

1. **Start Small**: Test with 1 day before extracting 7 days
2. **Use Filters**: Narrow down to specific pods/levels to reduce noise
3. **Check Templates**: Review generated templates for quality
4. **Iterate**: Adjust template generation patterns for your log format
5. **Schedule**: Run regularly to keep training data fresh

## References

- [Grafana Loki Documentation](https://grafana.com/docs/loki/latest/)
- [LogQL Query Language](https://grafana.com/docs/loki/latest/logql/)
- [LogHub Project](https://github.com/logpai/loghub)

## Support

For issues or questions:
1. Check Grafana Loki documentation
2. Review your Grafana instance permissions
3. Contact your platform team for API access

