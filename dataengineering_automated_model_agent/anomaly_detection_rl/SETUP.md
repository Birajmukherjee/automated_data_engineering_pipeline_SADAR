# Setup Guide

## Quick Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd automated_data_engineering_pipeline_SADAR/dataengineering_automated_model_agent/anomaly_detection_rl
```

### 2. Create Virtual Environment

```bash
# Create virtual environment with Python 3.10+
python3.10 -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### 4. Verify Installation

```bash
python -c "import anomaly_detection_rl; print('✅ Installation successful!')"
```

## Run Examples

### Train and Save Model

```bash
python examples/run_demo.py
```

**Output**: 
- Trained model in `saved_models/`
- Visualization: `research_model_eval.png`

### Perform Root Cause Analysis

```bash
python examples/root_cause_analysis.py
```

**Output**:
- Comprehensive RCA report (console)
- Visualization: `root_cause_analysis.png`

### Load and Use Saved Model

```bash
python examples/load_and_use_model.py
```

## Dataset Setup (Optional)

The project works with **synthetic data** by default. No dataset download needed!

If you want to use real HDFS data, see [DATASET_README.md](DATASET_README.md) for instructions.

## Troubleshooting

### Python Version Error

Ensure Python 3.10 or higher:

```bash
python --version  # Should be 3.10+
python3.10 -m venv venv
```

### NumPy Compatibility

If you see NumPy errors:

```bash
pip install "numpy<2.0"
```

### Module Not Found

Reinstall in development mode:

```bash
pip install -e .
```

## Project Structure

```
anomaly_detection_rl/
├── .gitignore              # Git ignore patterns
├── SETUP.md               # This file
├── DATASET_README.md      # Dataset information
├── README.md              # Project documentation
├── requirements.txt       # Python dependencies
├── setup.py              # Package configuration
├── examples/             # Example scripts
│   ├── run_demo.py
│   ├── root_cause_analysis.py
│   └── load_and_use_model.py
├── src/                  # Source code
│   └── anomaly_detection_rl/
│       ├── __init__.py
│       ├── data.py
│       ├── models.py
│       └── evaluate.py
├── saved_models/         # Trained models (git-ignored)
├── docs/                 # Documentation
└── scripts/              # Utility scripts
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ examples/
```

### Linting

```bash
flake8 src/ examples/
```

## System Requirements

- **Python**: 3.10 or higher
- **RAM**: Minimum 4GB, recommended 8GB
- **Disk**: ~500MB (after installing dependencies)
- **OS**: Linux, macOS, Windows

## Dependencies

Main dependencies (auto-installed):
- PyTorch 2.0+
- NumPy 1.x
- Pandas 2.0+
- Scikit-learn 1.3+
- Matplotlib 3.7+
- Statsmodels 0.14+
- NetworkX 3.1+
- SciPy 1.10+

## Quick Commands Reference

```bash
# Setup
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Run examples
python examples/run_demo.py
python examples/root_cause_analysis.py

# Check installation
python -c "import anomaly_detection_rl; print(anomaly_detection_rl.__version__)"
```

## Support

For issues or questions:
1. Check this setup guide
2. Review [README.md](README.md)
3. Check [DATASET_README.md](DATASET_README.md) for data issues
4. Open an issue on GitHub

## License

See LICENSE file for details.

