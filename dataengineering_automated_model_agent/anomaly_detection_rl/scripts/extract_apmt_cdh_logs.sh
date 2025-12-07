#!/bin/bash
# Quick script to extract logs from APMT-CDH namespace
# 
# Usage:
#   1. Set your Grafana API token:
#      export GRAFANA_API_TOKEN='your-token-here'
#   
#   2. Run this script:
#      ./extract_apmt_cdh_logs.sh
#
#   3. Output files will be created in current directory:
#      - apmt_cdh_logs_templates.csv
#      - apmt_cdh_logs_structured.csv

set -e

echo "=================================================="
echo "  APMT-CDH Log Extraction from Grafana Loki"
echo "=================================================="
echo ""

# Check if API token is set
if [ -z "$GRAFANA_API_TOKEN" ]; then
    echo "⚠️  WARNING: GRAFANA_API_TOKEN not set!"
    echo ""
    echo "To create an API token:"
    echo "  1. Go to https://grafana.maersk.io"
    echo "  2. Configuration → API Keys → New API Key"
    echo "  3. Copy the token and run:"
    echo "     export GRAFANA_API_TOKEN='your-token-here'"
    echo ""
    read -p "Do you want to continue without token? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if Python script exists
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/loki_log_extractor.py"

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "❌ Error: loki_log_extractor.py not found!"
    echo "   Expected location: $PYTHON_SCRIPT"
    exit 1
fi

# Check dependencies
echo "Checking dependencies..."
python3 -c "import requests, pandas" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Missing dependencies. Installing..."
    pip3 install requests pandas
fi

echo "✓ Dependencies OK"
echo ""

# Run extraction
echo "Extracting logs from:"
echo "  • Cluster: hybrid-cloud-prod-aks1-emea"
echo "  • Namespace: apmt-cdh"
echo "  • Time range: Last 7 days"
echo ""

python3 "$PYTHON_SCRIPT"

echo ""
echo "=================================================="
echo "  ✅ Extraction Complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "  1. Review the generated CSV files"
echo "  2. Use them for anomaly detection training"
echo "  3. Run: python examples/train_with_real_data_enhanced.py"
echo ""

