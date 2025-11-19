import pandas as pd
import numpy as np
import joblib
import time
import gc
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE

# ============================================================================
# CONFIGURATION - Update these paths for your environment
# ============================================================================

# Input paths
TRAINING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_training.csv"
VALIDATION_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_validation.csv"

# Output paths
OUTPUT_DIR = r"d:\Downloads\WildfireDB\KNN"
MODEL_PATH = OUTPUT_DIR + r"\knn_fire_model.joblib"
SCALER_PATH = OUTPUT_DIR + r"\knn_fire_scaler.joblib"
RESULTS_PATH = OUTPUT_DIR + r"\knn_training_results.txt"

# Training parameters
TARGET_COLUMN = "fire_spread"
RANDOM_SEED = 42
GRID_SAMPLE_SIZE = 20000  # Number of samples for grid search tuning
CV_FOLDS = 2
N_JOBS = 1

# Threshold tuning range
THRESHOLD_MIN = 0.10
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.05

# ============================================================================
# TRAINING PIPELINE
# ============================================================================

start_time = time.time()

print("=" * 80)
print("KNN MODEL TRAINING")
print("=" * 80)

# Step 1: Load datasets
print("\n" + "=" * 80)
print("STEP 1: LOADING TRAINING AND VALIDATION DATA")
print("=" * 80)

def load_safely(path):
    """Try loading with comma separator first, fall back to tab if needed."""
    try:
        df = pd.read_csv(path)
        if TARGET_COLUMN in df.columns:
            return df
    except Exception:
        pass
    return pd.read_csv(path, sep="\t", engine="python")

print(f"\nLoading training set from: {TRAINING_PATH}")
train_df = load_safely(TRAINING_PATH)
train_df.columns = [c.strip() for c in train_df.columns]
print(f"Loaded: {train_df.shape[0]:,} rows x {train_df.shape[1]} columns")

print(f"\nLoading validation set from: {VALIDATION_PATH}")
val_df = load_safely(VALIDATION_PATH)
val_df.columns = [c.strip() for c in val_df.columns]
print(f"Loaded: {val_df.shape[0]:,} rows x {val_df.shape[1]} columns")

# Verify target column exists
if TARGET_COLUMN not in train_df.columns:
    raise ValueError(f"'{TARGET_COLUMN}' not found in training file")
if TARGET_COLUMN not in val_df.columns:
    raise ValueError(f"'{TARGET_COLUMN}' not found in validation file")

# Split features and target
X_train = train_df.drop(columns=[TARGET_COLUMN])
y_train = train_df[TARGET_COLUMN]
X_val = val_df.drop(columns=[TARGET_COLUMN])
y_val = val_df[TARGET_COLUMN]

del train_df, val_df
gc.collect()

# Step 2: Standardize features
print("\n" + "=" * 80)
print("STEP 2: STANDARDIZING FEATURES")
print("=" * 80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print(f"Features standardized: {X_train_scaled.shape[1]} features")

# Save scaler for later use
joblib.dump(scaler, SCALER_PATH)
print(f"Scaler saved to: {SCALER_PATH}")

del X_train, X_val
gc.collect()

# Step 3: Apply SMOTE to balance training data
print("\n" + "=" * 80)
print("STEP 3: BALANCING TRAINING DATA WITH SMOTE")
print("=" * 80)

print(f"Original class distribution: {np.bincount(y_train)}")

smote = SMOTE(random_state=RANDOM_SEED)
X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"After SMOTE: {np.bincount(y_resampled)}")
print(f"Total resampled rows: {len(y_resampled):,}")

del X_train_scaled
gc.collect()

# Step 4: Grid search for best hyperparameters
print("\n" + "=" * 80)
print("STEP 4: GRID SEARCH FOR OPTIMAL HYPERPARAMETERS")
print("=" * 80)

param_grid = {
    "n_neighbors": [5, 7, 9],
    "weights": ["distance"],
    "metric": ["euclidean"]
}

print(f"Parameter grid: {param_grid}")
print(f"Cross-validation folds: {CV_FOLDS}")
print(f"Scoring metric: F1 macro")

grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid,
    cv=CV_FOLDS,
    scoring="f1_macro",
    n_jobs=N_JOBS
)

# Use subset for grid search to speed up tuning
sample_size = min(GRID_SAMPLE_SIZE, len(X_resampled))
print(f"\nRunning grid search on {sample_size:,} samples...")

grid_search.fit(X_resampled[:sample_size], y_resampled[:sample_size])

print(f"Best parameters found: {grid_search.best_params_}")
print(f"Best cross-validation F1 score: {grid_search.best_score_:.4f}")

# Step 5: Train final model on full resampled data
print("\n" + "=" * 80)
print("STEP 5: TRAINING FINAL MODEL ON FULL DATASET")
print("=" * 80)

best_knn = grid_search.best_estimator_
print(f"Fitting model with {len(X_resampled):,} samples...")

best_knn.fit(X_resampled, y_resampled)

# Save the trained model
joblib.dump(best_knn, MODEL_PATH)
print(f"Model saved to: {MODEL_PATH}")

del X_resampled, y_resampled
gc.collect()

# Step 6: Evaluate on validation set
print("\n" + "=" * 80)
print("STEP 6: EVALUATING ON VALIDATION SET")
print("=" * 80)

y_val_pred = best_knn.predict(X_val_scaled)
y_val_proba = best_knn.predict_proba(X_val_scaled)[:, 1]

# Calculate metrics
val_accuracy = accuracy_score(y_val, y_val_pred)
val_precision = precision_score(y_val, y_val_pred, zero_division=0)
val_recall = recall_score(y_val, y_val_pred, zero_division=0)
val_f1 = f1_score(y_val, y_val_pred, zero_division=0)
val_roc_auc = roc_auc_score(y_val, y_val_proba)

# Calculate precision-recall AUC
precision_curve, recall_curve, _ = precision_recall_curve(y_val, y_val_proba)
val_pr_auc = auc(recall_curve, precision_curve)

print(f"\nValidation Performance:")
print(f"  Accuracy:  {val_accuracy:.4f}")
print(f"  Precision: {val_precision:.4f}")
print(f"  Recall:    {val_recall:.4f}")
print(f"  F1 Score:  {val_f1:.4f}")
print(f"  ROC AUC:   {val_roc_auc:.4f}")
print(f"  PR AUC:    {val_pr_auc:.4f}")

# Step 7: Tune decision threshold
print("\n" + "=" * 80)
print("STEP 7: TUNING DECISION THRESHOLD")
print("=" * 80)

thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1e-9, THRESHOLD_STEP)
best_threshold = 0.5
best_f1_threshold = 0.0

print(f"Testing thresholds from {THRESHOLD_MIN} to {THRESHOLD_MAX} (step {THRESHOLD_STEP})")

for threshold in thresholds:
    y_pred_threshold = (y_val_proba >= threshold).astype(int)
    f1_threshold = f1_score(y_val, y_pred_threshold, zero_division=0)

    if f1_threshold > best_f1_threshold:
        best_f1_threshold = f1_threshold
        best_threshold = threshold

print(f"\nBest threshold: {best_threshold:.2f}")
print(f"F1 score at best threshold: {best_f1_threshold:.4f}")

# Get final predictions with best threshold
y_val_pred_tuned = (y_val_proba >= best_threshold).astype(int)
cm = confusion_matrix(y_val, y_val_pred_tuned)

# Step 8: Save results
print("\n" + "=" * 80)
print("STEP 8: SAVING RESULTS")
print("=" * 80)

training_time = time.time() - start_time

with open(RESULTS_PATH, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("KNN MODEL TRAINING RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Training Data: {TRAINING_PATH}\n")
    f.write(f"Validation Data: {VALIDATION_PATH}\n")
    f.write(f"Random Seed: {RANDOM_SEED}\n\n")

    f.write("=" * 80 + "\n")
    f.write("GRID SEARCH RESULTS\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Best Parameters: {grid_search.best_params_}\n")
    f.write(f"Best CV F1 Score: {grid_search.best_score_:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("VALIDATION PERFORMANCE\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Accuracy:  {val_accuracy:.4f}\n")
    f.write(f"Precision: {val_precision:.4f}\n")
    f.write(f"Recall:    {val_recall:.4f}\n")
    f.write(f"F1 Score:  {val_f1:.4f}\n")
    f.write(f"ROC AUC:   {val_roc_auc:.4f}\n")
    f.write(f"PR AUC:    {val_pr_auc:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("THRESHOLD TUNING\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Best Threshold: {best_threshold:.2f}\n")
    f.write(f"F1 at Best Threshold: {best_f1_threshold:.4f}\n\n")

    f.write("Confusion Matrix (with tuned threshold):\n")
    f.write(f"  True Negatives:  {cm[0,0]}\n")
    f.write(f"  False Positives: {cm[0,1]}\n")
    f.write(f"  False Negatives: {cm[1,0]}\n")
    f.write(f"  True Positives:  {cm[1,1]}\n\n")

    f.write("=" * 80 + "\n")
    f.write("CLASSIFICATION REPORT (with tuned threshold)\n")
    f.write("=" * 80 + "\n\n")
    f.write(classification_report(y_val, y_val_pred_tuned,
                                 target_names=['No Spread', 'Spread'],
                                 digits=4))
    f.write("\n")

    f.write("=" * 80 + "\n")
    f.write("TRAINING INFORMATION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Training Time: {training_time:.2f} seconds\n")
    f.write(f"Model Path: {MODEL_PATH}\n")
    f.write(f"Scaler Path: {SCALER_PATH}\n")

print(f"\nResults saved to: {RESULTS_PATH}")

print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)
print(f"\nTotal time: {training_time:.2f} seconds")
print(f"\nModel artifacts:")
print(f"  Model:   {MODEL_PATH}")
print(f"  Scaler:  {SCALER_PATH}")
print(f"  Results: {RESULTS_PATH}")
print(f"\nRecommended threshold for prediction: {best_threshold:.2f}")
print("=" * 80)
