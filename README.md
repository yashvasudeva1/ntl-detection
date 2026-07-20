# TPDDL Non-Technical Loss Detection Portal

> **Tata Power Delhi Distribution Ltd.** · Electricity Theft & Meter Tampering Detection  
> Production-grade ML portal that turns raw meter signals into a prioritised enforcement hit-list.

---

## Business Context

Non-Technical Losses (NTL) — electricity theft, meter tampering, and billing fraud — represent one of the largest controllable costs for power distributors. Manual inspections are expensive (₹1,500–₹5,000 per visit) and fail-prone because field crews lack data-driven targeting.

This portal addresses three core operational problems:

| Problem | Solution |
|---|---|
| Too many false-positive raids ("dry rolls") | Precision-first threshold calibration ≥ 65% |
| Noisy recorded theft labels | Model evaluated on high-fidelity physical audit ground truth |
| No ranking of suspects | Probability-ranked enforcement hit-list with three risk tiers |

---

## Key Metrics

| Metric | Value | Notes |
|---|---|---|
| **Test Precision** | 73.4% | Exceeds the 65% business floor |
| **Test Recall** | 97.2% | Near-complete coverage of real theft |
| **PR-AUC** | 0.9696 | Area under Precision-Recall curve |
| **Optimal Threshold** | 0.6725 | Calibrated on noisy train labels |
| **Dataset** | 10,000 consumers | 12 meter-signal features |
| **Recorded theft rate** | 8.3% | Noisy operational labels |
| **Audit ground truth rate** | 3.6% | Physical field verification |

---

## Portal Pages

### 1 · Data Explorer
Understand the dataset before touching the model.

```
• Feature distribution histograms — Theft vs Normal consumers side-by-side
• Theft vs Normal mean-profile comparison bar chart
• Feature correlation heatmap
• KPI strip: total consumers, recorded theft, audit truth, label noise
```

### 2 · Model Intelligence
Full diagnostic transparency into the Logistic Regression model.

```
• Signed feature coefficient bar chart  (which signals drive risk the most)
• Precision-Recall curve with operating point marker
• ROC curve
• Confusion matrix at any threshold
• Interactive threshold slider → live KPI recomputation
• Operational cost estimate (₹ wasted per false-positive raid)
```

### 3 · Experiment Tracker
Benchmarked 15 ML architectures end-to-end via MLflow.

```
• Leaderboard — all runs ranked by Test PR-AUC
• Train vs Test grouped bar charts for every metric (PR-AUC, Precision, Recall, F1)
• Overfitting diagnostic scatter — Train vs Test per model on a diagonal reference
• Generalisation gap bar — Train minus Test, colour-coded Red/Amber/Green
• Full pivot table — all models × all metrics, train & test columns side-by-side
• Per-run detail: parameters, all metrics, artifact URI
```

**Models benchmarked:**
Logistic Regression · SGD · Gaussian Naïve Bayes · KNN · SVM · MLP · Decision Tree · Random Forest · Extra Trees · AdaBoost · Gradient Boosting · HistGradientBoosting · XGBoost · LightGBM · CatBoost

### 4 · Live Inference
Operational wing for field managers.

```
• Manual entry — single consumer instant risk score
• Batch upload (CSV) — score thousands of consumers at once
• Load Demo Dataset — 200 synthetic consumers to preview the full pipeline
• Risk tier assignment: High / Medium / Low with colour-coded badges
• Downloadable ranked hit-list CSV for field dispatch
```

---

## Architecture

```
ntl_detection/
├── src/
│   ├── experimentation.py        ← Benchmarking pipeline (15 models, MLflow logging)
│   └── streamlit/
│       ├── app.py                ← Landing page & navigation hub
│       ├── _theme.py             ← Shared CSS design system, path constants, helpers
│       ├── mlflow.db             ← Active MLflow SQLite tracking database
│       └── pages/
│           ├── 01_data_explorer.py
│           ├── 02_model_intelligence.py
│           ├── 03_experiment_tracker.py
│           └── 04_live_inference.py
├── models/
│   ├── logistic_regression.skops ← Production model (skops safe format)
│   ├── feature_scaler.joblib     ← StandardScaler fitted on training data
│   └── threshold.json            ← Calibrated optimal threshold
├── data/
│   ├── raw/                      ← Source CSVs (gitignored)
│   └── processed/                ← Engineered feature sets (gitignored)
├── reports/
│   └── figures/                  ← Diagnostic plots from benchmarking
├── unused/                       ← Archived drafts & prototype artefacts (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Technology Stack

| Layer | Library / Tool |
|---|---|
| Web portal | Streamlit |
| ML core | scikit-learn (LogisticRegression, StandardScaler) |
| Model serialisation | skops (safe), joblib |
| Experiment tracking | MLflow (SQLite backend) |
| Visualisation | Plotly (interactive charts in portal) |
| Data layer | pandas, NumPy |

---

## Design Decisions

**Why Logistic Regression?**  
After benchmarking all 15 architectures, Logistic Regression produced the best balance of PR-AUC and operational precision. Tree-based ensembles showed higher train metrics but significantly wider generalisation gaps, making them unsuitable for a precision-first production threshold.

**Why two label sets?**  
Operational (`theft_found`) labels are noisy — inspectors miss real cases and occasionally flag innocent consumers. The model is *trained* on these noisy labels (they are the only labels available at scale) but *evaluated* against physical audit ground truth (`true_theft_found`) to produce honest performance estimates.

**Why threshold calibration on the training partition?**  
The threshold is selected to satisfy the 65% precision business floor on the training set's noisy labels. This prevents overfitting the threshold to the test set and simulates real deployment conditions.

---

## Installation & Local Setup

**Prerequisites:** Python 3.9+

```bash
# 1. Clone
git clone https://github.com/your-org/tpddl-ntl-detection.git
cd tpddl-ntl-detection

# 2. Create virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the portal
cd src/streamlit
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running the Benchmarking Pipeline

To re-run the full 15-model experiment and regenerate MLflow runs:

```bash
cd src
python experimentation.py
```

This will:
1. Load and merge the raw datasets
2. Train all 15 model architectures with threshold calibration
3. Log train/test metrics to `src/mlflow.db`
4. Save a diagnostic PNG to `reports/figures/`

---

## Reproducing the Production Model

The production Logistic Regression is already saved to `models/`. To retrain from scratch:

> The training logic is embedded in `src/experimentation.py` under the `"Logistic Regression"` entry. Run that script and the winning model can be serialised with skops for production use.

---

## Reports

| File | Contents |
|---|---|
| `reports/data_report.txt` | Dataset statistics and label distribution analysis |
| `reports/model_report.txt` | Production model performance summary |
| `reports/experimentation_report.txt` | Benchmarking methodology and findings |
| `reports/conclusion_report.txt` | Final recommendations and deployment notes |
| `reports/figures/comprehensive_train_vs_test_diagnostics.png` | Visual overfitting grid for all 15 models |
