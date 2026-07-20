# TPDDL Non-Technical Loss Detection Portal

A machine learning application and interactive portal designed for Tata Power Delhi Distribution Ltd. (TPDDL) to identify Non-Technical Losses (NTL), specifically electricity theft and meter tampering. 

This system processes consumer meter signals, evaluates them through a calibrated Logistic Regression model, and provides a prioritized enforcement hit-list to optimize field crew dispatch.

![Home Dashboard Screenshot](docs/images/placeholder_home_dashboard.png)
*(Placeholder: Add a screenshot of the main Streamlit dashboard showing the KPIs and Model Card)*

---

## ⚡ Business Context

Non-Technical Losses (NTL) represent a significant financial drain for power distributors. Detecting these anomalies manually is difficult, and dispatching field crews for "dry rolls" (inspecting innocent consumers) is extremely costly (₹1,500 - ₹5,000 per visit). 

This portal provides an end-to-end intelligence pipeline:
- **Precision First**: The model is strictly threshold-calibrated to maintain a precision floor of **65%**, minimizing false positives and wasted truck rolls.
- **Label Noise Resilience**: While the model is trained on inherently noisy "recorded" labels, it is evaluated strictly against high-fidelity ground-truth field audit data.
- **Actionable Output**: Rather than binary classifications, the system outputs a probability-ranked enforcement list for field teams.

---

## 🚀 Features & Portal Navigation

The interactive web portal is built with Streamlit and divided into four primary workspaces:

### 1. Data Explorer
Visualizes the underlying 10,000-consumer dataset and raw meter signals (12 core features).
- **Distribution Analysis**: View consumption patterns across different consumer profiles.
- **Label Diagnostics**: Compare recorded theft rates (8.3%) against ground truth audit rates (3.6%) via label agreement matrices.
- **Anomaly Spotting**: Identify "Vacation Profiles" (consumers with legitimately zero/low consumption) that traditionally inflate false positive rates.

![Data Explorer Screenshot](docs/images/placeholder_data_explorer.png)
*(Placeholder: Add a screenshot of the Data Explorer tab showing the label agreement matrix and feature distributions)*

### 2. Model Intelligence
Provides deep transparency into the primary Logistic Regression (L2) model.
- **Performance Curves**: Interactive PR-AUC (0.9696) and ROC curves.
- **Threshold Calibration**: Visual tooling to determine the optimal classification threshold (currently 0.6725) to satisfy business precision constraints.
- **Feature Importance**: Direct visibility into model coefficients to understand which meter signals drive theft probability.

![Model Intelligence Screenshot](docs/images/placeholder_model_intelligence.png)
*(Placeholder: Add a screenshot of the Model Intelligence tab highlighting the PR curve and threshold slider)*

### 3. Experiment Tracker
Integrated directly with **MLflow**, this module allows data scientists to compare model iterations.
- Tracks all 15 benchmarked models (including Random Forests, Gradient Boosting, etc.).
- Compares hyperparameters, test precision, and recall side-by-side.
- Serves as the system of record for model registry (Current Active Run: `8f1ef9e5611c422da46791179ef5539f`).

![Experiment Tracker Screenshot](docs/images/placeholder_experiment_tracker.png)
*(Placeholder: Add a screenshot of the MLflow experiment tracking interface within the app)*

### 4. Live Inference
The operational wing of the portal for field managers.
- Upload weekly or monthly bulk meter data (CSV).
- The system runs the optimal registered model over the fresh data.
- Outputs a downloadable, ranked hit-list of the highest-probability theft suspects for immediate field dispatch.

![Live Inference Screenshot](docs/images/placeholder_live_inference.png)
*(Placeholder: Add a screenshot of the Live Inference tab showing a ranked list of consumer IDs and theft probabilities)*

---

## 🏗️ Architecture & Technology Stack

- **Frontend Interface:** Streamlit
- **Machine Learning Core:** scikit-learn (Logistic Regression, `lbfgs` solver, balanced class weights)
- **Experiment Tracking:** MLflow (local SQLite backend `mlflow.db`)
- **Data Processing:** pandas, NumPy, imbalanced-learn
- **Visualization:** Matplotlib, Seaborn

---

## 📈 Model Performance Metrics

Evaluated on strict audit ground-truth holdout data:
- **Test Precision:** 73.4% *(Exceeds 65% business target)*
- **Test Recall:** 97.2% *(Near-complete coverage of actual theft)*
- **PR-AUC:** 0.9696
- **Operational Threshold:** 0.6725

---

## 💻 Installation & Local Setup

### Prerequisites
- Python 3.9+
- pip (Python package manager)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-org/tpddl-ntl-detection.git
   cd tpddl-ntl-detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   
   # macOS/Linux
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Portal**
   ```bash
   cd src/streamlit
   streamlit run app.py
   ```

The application will be available locally at `http://localhost:8501`.

---

## 📁 Repository Structure

```text
├── data/                  # Raw and processed consumer meter datasets
├── models/                # Serialized models (.pkl)
├── notebooks/             # Jupyter notebooks for initial EDA and prototyping
├── reports/               # Generated performance reports and metrics
├── src/
│   ├── experimentation.py # ML training and benchmarking pipeline
│   ├── training.py        # Final model training script
│   └── streamlit/         # Web portal application
│       ├── app.py                     # Main dashboard and navigation
│       ├── pages/                     # Sub-pages for the UI
│       │   ├── 01_data_explorer.py
│       │   ├── 02_model_intelligence.py
│       │   ├── 03_experiment_tracker.py
│       │   └── 04_live_inference.py
│       └── mlflow.db                  # Local MLflow tracking database
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 🔒 Data Privacy Note
This repository processes sensitive consumer consumption data. Ensure that any raw data placed in the `data/` directory or uploaded via the Live Inference tab is properly anonymized and complies with internal data governance policies before distribution.
