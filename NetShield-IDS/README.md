NetShield: Behavioral IDS Generalization Auditor
NetShield IDS is a research-focused project designed to evaluate how well Machine Learning models generalize across different network environments.

The core problem in modern IDS is "Network Overfitting"—where models learn specific IP addresses rather than actual attack behaviors. NetShield demonstrates this by comparing a Biased Model (using network identifiers) against a Robust Model (using behavioral statistics).

Why NetShield?
Most IDS projects claim 99% accuracy because they are tested on the same network they were trained on. NetShield proves this is a "false security" by training on IoTNI and testing on Kitsune. It exposes the performance drop when a model is forced to deal with a new network layout.

Project Structure
app.py: Streamlit-based dashboard for running audits.

models/: Persistent storage for .pkl model artifacts (saves training time).

data/: Local directory for CSV datasets.

Key Features
Feature Filtering: Automatically separates "Biased" features (IPs, MACs, Ports) from "Robust" features (Packet size, TTL, Flags).

Environment Shifting: Simulates a new network by permuting identifiers in the test set to see if the model breaks.

Balanced Sampling: Fixes the common issue where a dataset has 90% normal traffic and 10% attacks, preventing the "Lazy Predictor" bias.

Model Persistence: Uses joblib to save and load models, demonstrating how a real-time IDS would be deployed.

Setup & Usage
Install Dependencies:

Bash
pip install -r requirements.txt
Run the Dashboard:

Bash
streamlit run app.py
Perform an Audit:

Upload your training CSV (e.g., IoTNI).

Upload your testing CSV (e.g., Kitsune).

Click Run Real-World Audit to see the performance gap.

Technical Details
Algorithm: Random Forest Classifier (100 Estimators).

Metric: Balanced Accuracy (to handle class imbalance).

Serialization: Joblib for .pkl export.

Preprocessing: Custom Python logic for handling non-numeric packet data and header mapping.