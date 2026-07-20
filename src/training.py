import pandas as pd
import joblib
import os
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    average_precision_score, confusion_matrix, classification_report
)

project_root = Path(__file__).resolve().parents[1]
models_dir = project_root / "models"

print("Loading data...")
df_main = pd.read_csv(project_root / "data" / "raw" / "ntl_detection_dataset_10k.csv")

feature_cols = [
    'units_consumed', 'connected_load_kw', 'load_factor', 'power_factor_average', 
    'zero_consumption_days', 'sudden_consumption_drop_percent',
    'magnetic_interference_events', 'reverse_current_events', 
    'meter_cover_open_events', 'neutral_disturbance_events', 
    'voltage_anomaly_events', 'communication_failure_events'
]

X = df_main[feature_cols]
y_recorded = df_main['theft_found'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y_recorded, test_size=0.2, stratify=y_recorded, random_state=42
)

# Fit and transform the training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Transform the test data using the fitted scaler (Required for test evaluation)
X_test_scaled = scaler.transform(X_test)

print("Training Logistic Regression...")
log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# Generate predictions and probabilities for metric calculations
y_train_pred = log_reg.predict(X_train_scaled)
y_test_pred = log_reg.predict(X_test_scaled)

y_train_prob = log_reg.predict_proba(X_train_scaled)[:, 1]
y_test_prob = log_reg.predict_proba(X_test_scaled)[:, 1]

print("Logging to MLflow...")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("NTL_Production_Pipeline")

with mlflow.start_run(run_name="Logistic_Regression_Local") as run:
    
    # 1. Log the model and scaler artifact
    mlflow.sklearn.log_model(log_reg, "logistic_regression_model")
    
    scaler_filename = models_dir / "tpddl_feature_scaler.joblib"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_filename)
    mlflow.log_artifact(scaler_filename, artifact_path="preprocessing_pipeline")
    
    # 2. Calculate Train vs. Test Metrics
    metrics = {
        "train_accuracy": log_reg.score(X_train_scaled, y_train),
        "test_accuracy": log_reg.score(X_test_scaled, y_test),
        
        "train_precision": precision_score(y_train, y_train_pred, zero_division=0),
        "test_precision": precision_score(y_test, y_test_pred, zero_division=0),
        
        "train_recall": recall_score(y_train, y_train_pred, zero_division=0),
        "test_recall": recall_score(y_test, y_test_pred, zero_division=0),
        
        "train_f1": f1_score(y_train, y_train_pred, zero_division=0),
        "test_f1": f1_score(y_test, y_test_pred, zero_division=0),
        
        "train_pr_auc": average_precision_score(y_train, y_train_prob),
        "test_pr_auc": average_precision_score(y_test, y_test_prob)
    }
    
    # Log all calculated performance metrics to MLflow
    mlflow.log_metrics(metrics)
    
    # 3. Calculate and Log the Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = cm.ravel()
    
    mlflow.log_metrics({
        "test_true_negatives": tn,
        "test_false_positives": fp,
        "test_false_negatives": fn,
        "test_true_positives": tp
    })
    
    # 4. Output results to the console
    print("\n--- Model Performance Metrics ---")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
        
    print("\n--- Test Set Confusion Matrix ---")
    print(f"True Negatives: {tn} | False Positives (Wasted Raids): {fp}")
    print(f"False Negatives (Missed Theft): {fn} | True Positives (Caught): {tp}")
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_test_pred))
    
    print(f"\nSUCCESS: Pipeline and metrics logged to local MLflow.")
    print(f"Run ID: {run.info.run_id}")