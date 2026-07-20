import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import mlflow
import mlflow.sklearn
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve

# Import All Major Algorithmic Families
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
project_root = Path(__file__).resolve().parents[1]
reports_dir = project_root / "reports"
figures_dir = reports_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 0. MLflow Setup
# ---------------------------------------------------------
# Set the tracking URI if you have a remote server, otherwise it defaults to local ./mlruns
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("NTL_Detection_Benchmarking")

# ---------------------------------------------------------
# 1. Data Loading & Preprocessing
# ---------------------------------------------------------
print("Loading datasets and establishing feature space...")
# Changed path for local VS Code execution
df_main = pd.read_csv(project_root / "data" / "raw" / "ntl_detection_dataset_10k.csv")
df_audit = pd.read_csv(project_root / "data" / "raw" / "ntl_label_audit_trail_10k.csv")

df_merged = pd.merge(df_main, df_audit[['consumer_id', 'true_theft_found']], on='consumer_id')

feature_cols = [
    'units_consumed', 'connected_load_kw', 'load_factor', 'power_factor_average',
    'zero_consumption_days', 'sudden_consumption_drop_percent',
    'magnetic_interference_events', 'reverse_current_events',
    'meter_cover_open_events', 'neutral_disturbance_events',
    'voltage_anomaly_events', 'communication_failure_events'
]

X = df_merged[feature_cols]
y_recorded = df_merged['theft_found'].values       # Noisy training labels
y_true = df_merged['true_theft_found'].values      # Ground truth evaluation labels

X_train, X_test, y_rec_train, y_rec_test, y_true_train, y_true_test = train_test_split(
    X, y_recorded, y_true, test_size=0.2, stratify=y_recorded, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

imbalance_ratio = len(y_rec_train[y_rec_train == 0]) / len(y_rec_train[y_rec_train == 1])

# ---------------------------------------------------------
# 2. Comprehensive Model Initialization
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "SGD (Logistic)": SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42),
    "Gaussian Naive Bayes": GaussianNB(),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, weights='distance'),
    "Support Vector Machine": SVC(probability=True, class_weight='balanced', random_state=42),
    "Multi-Layer Perceptron": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', max_depth=8, random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=150, max_depth=8, random_state=42),
    "Extra Trees": ExtraTreesClassifier(class_weight='balanced', n_estimators=150, max_depth=8, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42),
    "XGBoost": XGBClassifier(scale_pos_weight=imbalance_ratio, max_depth=4, n_estimators=150, learning_rate=0.05, eval_metric='logloss', random_state=42),
    "LightGBM": LGBMClassifier(class_weight='balanced', max_depth=4, n_estimators=150, random_state=42, verbose=-1),
    "CatBoost": CatBoostClassifier(auto_class_weights='Balanced', depth=4, iterations=150, verbose=0, random_state=42, allow_writing_files=False)
}

# ---------------------------------------------------------
# 3. Comprehensive Train vs. Test Benchmarking Loop
# ---------------------------------------------------------
results = []
target_precision = 0.65

print("\nCommencing Train vs. Test Evaluation Loop across 15 Architectures...")

# Start a parent MLflow run to group all models together
with mlflow.start_run(run_name="Comprehensive_Benchmarking_Batch") as parent_run:
    
    for name, model in models.items():
        print(f"Training and evaluating {name}...")
        
        # Start a nested run for each specific model
        with mlflow.start_run(run_name=name, nested=True):
            try:
                # Log model parameters
                mlflow.log_param("model_type", name)
                
                # Train strictly on the noisy recorded labels
                model.fit(X_train_scaled, y_rec_train)

                # --- Generate Train Probabilities & Predictions ---
                if hasattr(model, "predict_proba"):
                    y_train_prob = model.predict_proba(X_train_scaled)[:, 1]
                    y_test_prob = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    y_train_prob = model.decision_function(X_train_scaled)
                    y_train_prob = (y_train_prob - y_train_prob.min()) / (y_train_prob.max() - y_train_prob.min())

                    y_test_prob = model.decision_function(X_test_scaled)
                    y_test_prob = (y_test_prob - y_test_prob.min()) / (y_test_prob.max() - y_test_prob.min())

                # Calibrate the operational threshold using the train partition business system labels
                precisions_tr, recalls_tr, thresholds_tr = precision_recall_curve(y_rec_train, y_train_prob)
                valid_thresholds_tr = thresholds_tr[precisions_tr[:-1] >= target_precision]
                opt_thresh = valid_thresholds_tr[0] if len(valid_thresholds_tr) > 0 else thresholds_tr[np.argmax(precisions_tr[:-1])]

                # Log the chosen threshold
                mlflow.log_metric("optimal_threshold", opt_thresh)

                # Apply the calibrated operational threshold to both splits
                y_train_pred = (y_train_prob >= opt_thresh).astype(int)
                y_test_pred = (y_test_prob >= opt_thresh).astype(int)

                # --- Compute Ground Truth Metrics ---
                # Overall Quality (PR-AUC)
                train_pr_auc = average_precision_score(y_true_train, y_train_prob)
                test_pr_auc = average_precision_score(y_true_test, y_test_prob)

                # Operational Metrics
                train_precision = precision_score(y_true_train, y_train_pred, zero_division=0)
                test_precision = precision_score(y_true_test, y_test_pred, zero_division=0)

                train_recall = recall_score(y_true_train, y_train_pred, zero_division=0)
                test_recall = recall_score(y_true_test, y_test_pred, zero_division=0)

                train_f1 = f1_score(y_true_train, y_train_pred, zero_division=0)
                test_f1 = f1_score(y_true_test, y_test_pred, zero_division=0)

                # Log metrics to MLflow
                mlflow.log_metrics({
                    "train_pr_auc": train_pr_auc,
                    "test_pr_auc": test_pr_auc,
                    "train_precision": train_precision,
                    "test_precision": test_precision,
                    "train_recall": train_recall,
                    "test_recall": test_recall,
                    "train_f1": train_f1,
                    "test_f1": test_f1
                })
                
                # Optionally log the trained model to MLflow
                mlflow.sklearn.log_model(model, artifact_path="model")

                # Append rows for long-format data management
                for split, pr_auc, prec, rec, f1 in [('Train', train_pr_auc, train_precision, train_recall, train_f1),
                                                     ('Test', test_pr_auc, test_precision, test_recall, test_f1)]:
                    results.append({
                        "Model": name,
                        "Split": split,
                        "PR-AUC": round(pr_auc, 4),
                        "Precision": round(prec, 4),
                        "Recall": round(rec, 4),
                        "F1-Score": round(f1, 4)
                    })

            except Exception as e:
                print(f"Error processing {name}: {e}")

    # ---------------------------------------------------------
    # 4. Tabular Presentation
    # ---------------------------------------------------------
    df_metrics = pd.DataFrame(results)

    # Create a clean multi-index pivot table comparing splits side-by-side
    df_pivot = df_metrics.pivot(index="Model", columns="Split", values=["PR-AUC", "Precision", "Recall", "F1-Score"])
    # Rearrange multi-index columns so Train and Test sit side-by-side for each metric
    df_pivot = df_pivot.reindex(columns=['Train', 'Test'], level=1)

    print("\n--- Comprehensive Multi-Model Train vs. Test Performance Matrix ---")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_pivot)

    # ---------------------------------------------------------
    # 5. Visualization: Metric-Wise Train vs. Test Grids
    # ---------------------------------------------------------
    metrics_to_plot = ["PR-AUC", "Precision", "Recall", "F1-Score"]
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    axes = axes.flatten()

    # Extract model names order based on overall test PR-AUC performance
    model_order = df_metrics[df_metrics['Split'] == 'Test'].sort_values(by="PR-AUC", ascending=True)['Model'].values

    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]

        # Isolate data for the specific metric
        metric_df = df_metrics.pivot(index="Model", columns="Split", values=metric).loc[model_order]

        y = np.arange(len(model_order))
        height = 0.35

        # Plot Train vs Test horizontally
        ax.barh(y - height/2, metric_df['Train'], height, label='Train', color='#1f77b4', alpha=0.85)
        ax.barh(y + height/2, metric_df['Test'], height, label='Test', color='#ff7f0e', alpha=0.85)

        ax.set_title(f'Train vs. Test: {metric}', fontsize=14, fontweight='bold')
        ax.set_yticks(y)
        ax.set_yticklabels(model_order if i % 2 == 0 else [], fontsize=10) # Share labels across rows
        ax.set_xlim(0, 1.1)
        ax.set_xlabel('Score')
        ax.grid(axis='x', linestyle='--', alpha=0.5)

        if i == 0:
            ax.legend(loc='lower right', fontsize=12)

    plt.suptitle('Comprehensive Model Overfitting Diagnostic Grid (Evaluated on Physical Ground Truth)', fontsize=18, fontweight='bold', y=0.96)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # Save the plot locally
    plot_filename = figures_dir / "comprehensive_train_vs_test_diagnostics.png"
    plt.savefig(plot_filename, dpi=300)
    
    # Log the visual plot as an artifact directly to the parent MLflow run
    mlflow.log_artifact(plot_filename)
    
    # Display in VS Code window
    plt.show()

print("\nBenchmarking complete. Metrics and artifacts have been logged to MLflow.")