from setuptools import setup, find_packages

setup(
    name="anomaly_detection_rl",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A reinforcement learning-based system for anomaly detection and automated remediation using logs and metrics.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/birajmukherjee/anomaly_detection_rl",  # Optional: Replace with your repo
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "torch>=2.0.0",
        "scikit-learn>=1.3.0",
        "statsmodels>=0.14.0",
        "networkx>=3.1",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "black>=23.0"],  # Optional dev tools
    },
)