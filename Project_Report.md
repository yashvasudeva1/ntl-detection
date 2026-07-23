<div align="right">
Name: Rujhaan Taneja<br>
College: IIT Roorkee
</div>

<br><br><br><br><br>

<div align="center">

# Project Report:

# Tata Power DDL
### Non-Technical Loss Detection Portal

<br><br><br><br><br>

**Internship Duration:** 3rd December – 3rd January 2025 (32 Days)  
**Organization:** Tata Power Delhi Distribution Limited

</div>

---

<div align="right">
Name: Rujhaan Taneja<br>
College: IIT Roorkee
</div>

# Table of Contents

| Sr.No | Title |
| :--- | :--- |
| 1. | Introduction |
| 2. | Objectives |
| 3. | Problem Statement |
| 4. | Methodology<br> - Data Collection<br> - Exploratory Data Analysis (EDA)<br> - Data Preprocessing<br> - Model Selection<br> - Performance Evaluation |
| 5. | Results |
| 6. | Challenges and Limitations |
| 7. | Conclusion |
| 8. | References |

---

<div align="right">
Name: Rujhaan Taneja<br>
College: IIT Roorkee
</div>

**1. Introduction**
- **Purpose:** This report documents the development of a Machine Learning based Non-Technical Loss (NTL) Detection Portal for Tata Power Delhi Distribution Ltd.
- **Scope:** The model and portal are built for the automated detection of electricity theft, meter tampering, and billing fraud. This is critical as manual inspections are expensive and fail-prone. The portal turns raw meter signals into a prioritized enforcement hit-list, which serves as the first step towards an optimized and data-driven field dispatch system.

**2. Objectives**
- Non-Technical Losses (NTL) represent one of the largest controllable costs for power distributors. Manual inspections are expensive (₹1,500–₹5,000 per visit) and fail-prone because field crews lack data-driven targeting. The objective is to develop a predictive model that can identify suspected theft cases with high precision (≥ 65%), thereby reducing dry rolls and improving operational efficiency.

**3. Problem Statement**
- **Challenge:** High rate of false-positive raids ("dry rolls") during manual inspections and noisy recorded theft labels. There is no existing probability-ranked enforcement hit-list to guide enforcement teams, leading to inefficient resource allocation.
- **Objective:** To develop a production-grade ML portal that turns raw meter signals into a prioritized enforcement hit-list with three risk tiers, evaluated on high-fidelity physical audit ground truth.

**4. Methodology**
**a) Data Collection:**
- **Sourcing:** A baseline dataset regarding the electricity consumption of Delhi was sourced, as provided by the Government of India. This real-world data served as the foundational bedrock for understanding large-scale usage behaviors and typical grid loads.

**b) Exploratory Data Analysis (EDA):**
- **Pattern Recognition:** Extensive EDA was performed on the Government of India dataset to understand standard vs. anomalous patterns of power consumption across different demographics and seasons. 
- **Dataset Creation:** Insights derived from these natural consumption trends were instrumental in structuring and curating the new, specialized dataset tailored specifically for training the theft detection model.

**c) Data Preprocessing:**
- **Data Overview:** The final curated dataset consists of 10,000 consumers with 12 meter-signal features.
- **Label Handling:** Operational (`theft_found`) labels are noisy (8.3% rate). The model is trained on these noisy labels but evaluated against physical audit ground truth (`true_theft_found`) (3.6% rate) to produce honest performance estimates.
- **Feature Scaling:** `StandardScaler` was used for scaling the input features.

**d) Model Selection:**
- Benchmarked 15 ML architectures (Logistic Regression, Random Forest, XGBoost, LightGBM, etc.) end-to-end via MLflow. 
- **Logistic Regression** was selected as it produced the best balance of PR-AUC and operational precision. Tree-based ensembles showed higher train metrics but significantly wider generalization gaps, making them unsuitable for a precision-first production threshold.

**e) Performance Evaluation:**
**Key Metrics:**
- **Precision:** 73.4% (Exceeds the 65% business floor requirement)
- **Recall:** 97.2% (Near-complete coverage of real theft)
- **PR-AUC:** 0.9696 (Area under Precision-Recall curve)
- **Optimal Threshold:** 0.6725 (Calibrated on noisy train labels)

**5. Results**
- We have successfully fine-tuned a Logistic Regression model and integrated it into a comprehensive Streamlit portal. The portal contains four main wings: Data Explorer, Model Intelligence, Experiment Tracker, and Live Inference.
- The model weights have been serialized using `skops`, and the system is ready for generating downloadable ranked hit-list CSVs for field dispatch.

**6. Challenges and Limitations**
- **Noisy Labels and Ambiguous Ground Truth:** The initial operational labels (`theft_found`) were highly noisy (8.3% recorded theft rate vs. 3.6% actual physical audit rate). Inspectors occasionally miss sophisticated theft mechanisms and sometimes incorrectly flag innocent consumers due to faulty meters or circumstantial anomalies. Training on such imperfect data required careful handling so the model did not just learn the biases of human inspectors.
- **Data Scarcity for Edge Cases:** While patterns of general electricity usage were established, acquiring verified, high-fidelity examples of novel or highly complex meter tampering methods proved difficult, potentially limiting the model's ability to catch zero-day theft techniques.
- **Strict Threshold Calibration:** Balancing the precision-recall trade-off was exceptionally challenging. The business requirement mandated a strict 65% precision floor to ensure field raids were cost-effective. Calibrating this threshold on noisy training data, while guaranteeing it generalizes to the test set without severe overfitting, required a highly rigorous validation strategy.
- **Dynamic Consumption Behaviors:** Consumer electricity usage is subject to seasonal changes, economic shifts, and new appliance adoption. Ensuring the model adapts to these non-stationary trends without flagging normal usage spikes as theft remains an ongoing consideration.

**7. Conclusion**
- **Summary:** The Logistic Regression based model used in the NTL Detection Portal has proven to be a highly effective approach, showing better generalization and precision balance compared to more complex tree-based ensembles.
- **Impact:** By automating the targeting of NTL cases, the company will significantly reduce false-positive raids, effectively cut down operational costs (₹1,500–₹5,000 per visit), and curb revenue loss from electricity theft. This leads to better resource utilization and increased revenue recovery.

**8. References**
- **Streamlit:** 
  - Web portal framework used for building the Data Explorer, Model Intelligence, and Live Inference dashboards.
- **scikit-learn:** 
  - Used for the ML core, specifically `LogisticRegression` and `StandardScaler`.
- **MLflow:** 
  - Used with an SQLite backend for experiment tracking and benchmarking 15 different models.
- **Plotly:** 
  - Used for interactive visualisations in the portal (e.g., ROC curves, PR curves, feature correlation).
