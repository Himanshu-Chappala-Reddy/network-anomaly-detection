
# Network Anomaly Detection System

A machine learning-based network anomaly detection system that
identifies unusual network traffic patterns using Isolation Forest.

This project demonstrates the application of machine learning
techniques to cybersecurity, including network traffic analysis,
data preprocessing, anomaly detection, model evaluation, and
interactive visualization.

## Project Overview

The system analyses network traffic characteristics and identifies
connections that deviate from learned normal traffic patterns.

It includes a reproducible synthetic dataset, a machine learning
pipeline, an evaluation module, and an interactive Streamlit dashboard.

**Note:** This is an educational research prototype using simulated
network traffic. It is not a production intrusion detection system.

## Features

- Synthetic network traffic dataset generation
- Data preprocessing and feature scaling
- Unsupervised anomaly detection using Isolation Forest
- Normal and anomalous traffic classification
- Model evaluation using standard classification metrics
- Interactive network traffic dashboard
- Individual network connection prediction
- Automated preprocessing tests

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Isolation Forest
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib
- Pytest

## Project Structure

network-anomaly-detection/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- src/
|   |-- __init__.py
|   |-- data_generator.py
|   |-- preprocessing.py
|   |-- train.py
|   |-- predict.py
|   |-- evaluation.py
|
|-- models/
|   |-- anomaly_detector.joblib
|
|-- app/
|   |-- dashboard.py
|
|-- tests/
|   |-- test_preprocessing.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- LICENSE

## Dataset

The project generates 6,000 simulated network traffic records:

- 5,000 normal connections
- 1,000 anomalous connections

The dataset includes the following features:

- Connection duration
- Source bytes
- Destination bytes
- Packet count
- Failed login attempts
- Connection count
- Unique destination ports
- Network protocol indicators

The dataset is generated locally using a fixed random seed
for reproducibility.

## Machine Learning Approach

The project uses Isolation Forest, an unsupervised machine
learning algorithm designed to identify unusual observations.

The model is trained exclusively on normal training connections.

The evaluation dataset contains both normal and anomalous
connections.

StandardScaler is used to standardize numerical features.

## Model Evaluation

Initial results on the simulated test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 88.13% |
| Precision | 58.41% |
| Recall | 100.00% |
| F1-score | 73.75% |

These are initial development results from the simulated dataset,
not real-world cybersecurity benchmark results.

The recall indicates that all simulated anomalies in this
particular test split were detected.

The lower precision indicates that some normal connections
were incorrectly classified as anomalies.

Further work is needed to improve the precision-recall trade-off
and validate the model using real network traffic datasets.

## Installation

Clone the repository:

    git clone https://github.com/Himanshu-Chappala-Reddy/network-anomaly-detection.git

Navigate into the project:

    cd network-anomaly-detection

Create a virtual environment:

    python -m venv .venv

Activate on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## Usage

### 1. Generate the dataset

    python -m src.data_generator

### 2. Train the model

    python -m src.train

### 3. Run an individual prediction

    python -m src.predict

### 4. Launch the dashboard

    python -m streamlit run app/dashboard.py

### 5. Run automated tests

    python -m pytest tests/ -v

## Future Improvements

- Evaluate on real network intrusion datasets.
- Compare Isolation Forest with alternative anomaly detection algorithms.
- Improve false-positive handling.
- Add ROC and precision-recall analysis.
- Introduce additional network traffic features.
- Explore real-time network traffic monitoring.
- Improve model interpretability.

## Limitations

The current dataset is synthetic and deliberately simulates
different normal and anomalous traffic patterns.

Performance on this dataset should not be interpreted as
performance on real network environments.

The dashboard is an educational demonstration and does not
replace professional network security monitoring tools.

## Author

Developed as an undergraduate cybersecurity and machine learning
portfolio project.

## License

This project is licensed under the MIT License.

## Dashboard Preview

![Network Anomaly Detection Dashboard](screenshots/network-anomaly-dashboard.png)
