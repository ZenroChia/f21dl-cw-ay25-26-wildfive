import pandas as pd
import numpy as np
import joblib
import time
import gc
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score
)

# ============================================================================
# CONFIGURATION - Update these paths for your environment
# ============================================================================

# Input paths
TESTING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_testing.csv"
MODEL_PATH = r"d:\Downloads\WildfireDB\KNN\knn_fire_model.joblib"
SCALER_PATH = r"d:\Downloads\WildfireDB\KNN\knn_fire_scaler.joblib"

# Output path
RESULTS_PATH = r"d:\Downloads\WildfireDB\KNN\prediction\knn_testing_predictions_results.txt"

# Prediction parameters
TARGET_COLUMN = "fire_spread"
DECISION_THRESHOLD = 0.35  # Recommended threshold from training (adjust if needed)
CHUNKSIZE = 100000  # Process 100k rows at a time to handle large datasets

# ============================================================================
# PREDICTION PIPELINE
# ============================================================================

start_time = time.time()

print("=" * 80)
print("KNN MODEL PREDICTION")
print("=" * 80)

# Step 1: Load model and scaler
print("\n" + "=" * 80)
print("STEP 1: LOADING MODEL AND SCALER")
print("=" * 80)

print(f"\nLoading scaler from: {SCALER_PATH}")
try:
    scaler = joblib.load(SCALER_PATH)
    print(f"Scaler loaded successfully")
except FileNotFoundError:
    print(f"\nERROR: Scaler file not found.")
    print(f"  Expected: {SCALER_PATH}")
    print(f"  Please ensure you have trained the model first.")
    exit(1)

print(f"\nLoading model from: {MODEL_PATH}")
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully")
    print(f"  Model type: {type(model).__name__}")
except FileNotFoundError:
    print(f"\nERROR: Model file not found.")
    print(f"  Expected: {MODEL_PATH}")
    print(f"  Please ensure you have trained the model first.")
    exit(1)

print(f"\nUsing decision threshold: {DECISION_THRESHOLD}")

# Step 2: Process testing data in chunks
print("\n" + "=" * 80)
print("STEP 2: PROCESSING TESTING DATA IN CHUNKS")
print("=" * 80)

print(f"\nProcessing testing set from: {TESTING_PATH}")
print(f"Chunk size: {CHUNKSIZE:,} rows")

def read_test_file(path, chunk_size):
    """Try reading with comma separator first, fall back to tab if needed."""
    try:
        test_iter = pd.read_csv(path, chunksize=chunk_size)
        first_chunk = next(test_iter)
        if len(first_chunk.columns) == 1:
            raise ValueError("Single column detected, likely tab-separated")
        print("Detected comma-separated format")
        yield first_chunk
        for chunk in test_iter:
            yield chunk
    except Exception:
        print("Retrying with tab-separated format...")
        test_iter = pd.read_csv(path, chunksize=chunk_size, sep="\t", engine="python")
        for chunk in test_iter:
            yield chunk

# Accumulators for predictions and actuals
y_true_all = []
y_pred_all = []
y_prob_all = []

total_rows = 0
chunk_num = 0
first_chunk = True

print("\nStarting chunk-based prediction...")

try:
    for chunk in read_test_file(TESTING_PATH, CHUNKSIZE):
        chunk_num += 1

        # Clean column names
        chunk.columns = [c.strip() for c in chunk.columns]

        if first_chunk:
            print(f"\nFirst chunk loaded (Chunk #{chunk_num})")
            print(f"  Rows in chunk: {len(chunk):,}")
            print(f"  Columns: {len(chunk.columns)}")
            first_chunk = False

        # Check if target column exists
        if TARGET_COLUMN not in chunk.columns:
            print(f"\nWARNING: '{TARGET_COLUMN}' column not found in chunk #{chunk_num}")
            print(f"Skipping evaluation metrics (predictions only)")
            break

        # Separate features and target
        X_chunk = chunk.drop(columns=[TARGET_COLUMN])
        y_chunk = chunk[TARGET_COLUMN]

        # Scale features
        X_scaled = scaler.transform(X_chunk)

        # Get prediction probabilities
        y_proba = model.predict_proba(X_scaled)[:, 1]

        # Apply custom threshold
        y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)

        # Accumulate results
        y_true_all.extend(y_chunk)
        y_pred_all.extend(y_pred)
        y_prob_all.extend(y_proba)

        total_rows += len(chunk)
        print(f"Processed {total_rows:,} rows (Chunk #{chunk_num})...")

        # Free up memory
        gc.collect()

except FileNotFoundError:
    print(f"\nERROR: Testing file not found!")
    print(f"  Expected: {TESTING_PATH}")
    exit(1)

# Convert to numpy arrays
y_test = np.array(y_true_all)
y_test_pred = np.array(y_pred_all)
y_test_proba = np.array(y_prob_all)

print(f"\nAll chunks processed!")
print(f"  Total rows: {total_rows:,}")

# Show class distribution
if len(y_test) > 0:
    print(f"  Distribution: {(y_test == 0).sum():,} no-spread ({(y_test == 0).sum()/len(y_test)*100:.2f}%), "
          f"{(y_test == 1).sum():,} spread ({(y_test == 1).sum()/len(y_test)*100:.2f}%)")

    pred_dist = pd.Series(y_test_pred).value_counts().sort_index()
    print(f"\nPrediction distribution:")
    print(f"  Predicted no-spread: {pred_dist.get(0, 0):,} ({pred_dist.get(0, 0)/len(y_test_pred)*100:.2f}%)")
    print(f"  Predicted spread:    {pred_dist.get(1, 0):,} ({pred_dist.get(1, 0)/len(y_test_pred)*100:.2f}%)")

# Step 3: Evaluate performance
print("\n" + "=" * 80)
print("STEP 3: EVALUATING PERFORMANCE")
print("=" * 80)

prediction_time = time.time() - start_time

print(f"\nPredictions complete in {prediction_time:.2f} seconds")
print(f"Prediction rate: {len(y_test_pred)/prediction_time:,.0f} samples/second")

# Calculate metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, zero_division=0)
test_recall = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
test_auc = roc_auc_score(y_test, y_test_proba)
test_pr_auc = average_precision_score(y_test, y_test_proba)

print("\nTesting Set Performance:")
print("-" * 80)
print(f"  Accuracy:  {test_acc:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall:    {test_recall:.4f}")
print(f"  F1 Score:  {test_f1:.4f}")
print(f"  AUC-ROC:   {test_auc:.4f}")
print(f"  PR-AUC:    {test_pr_auc:.4f}")
print("-" * 80)

# Confusion Matrix
print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

cm = confusion_matrix(y_test, y_test_pred)

print(f"\n                 Predicted")
print(f"               No Spread  Spread")
print(f"Actual No      {cm[0,0]:<10,} {cm[0,1]:<10,}")
print(f"Actual Spread  {cm[1,0]:<10,} {cm[1,1]:<10,}")

print(f"\nBreakdown:")
print(f"  True Negatives  (TN): {cm[0,0]:,}")
print(f"  False Positives (FP): {cm[0,1]:,}")
print(f"  False Negatives (FN): {cm[1,0]:,}")
print(f"  True Positives  (TP): {cm[1,1]:,}")

# Error rates
fpr = cm[0,1] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
fnr = cm[1,0] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0

print(f"\nError Rates:")
print(f"  False Positive Rate: {fpr:.4f} ({fpr*100:.2f}%)")
print(f"  False Negative Rate: {fnr:.4f} ({fnr*100:.2f}%)")

# Classification Report
print("\n" + "=" * 80)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 80)

print("\n" + classification_report(y_test, y_test_pred,
                                   target_names=['No Spread', 'Spread'],
                                   digits=4))

# Step 4: Save results
print("\n" + "=" * 80)
print("STEP 4: SAVING RESULTS REPORT")
print("=" * 80)

print(f"\nGenerating comprehensive report...")

with open(RESULTS_PATH, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("KNN MODEL - TESTING SET EVALUATION RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Testing Data: {TESTING_PATH}\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Scaler: {SCALER_PATH}\n")
    f.write(f"Decision Threshold: {DECISION_THRESHOLD}\n\n")

    f.write("=" * 80 + "\n")
    f.write("DATASET INFORMATION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Testing Samples: {total_rows:,}\n\n")

    f.write("Actual Distribution:\n")
    f.write(f"  No Spread (0): {(y_test == 0).sum():,} ({(y_test == 0).sum()/len(y_test)*100:.2f}%)\n")
    f.write(f"  Spread (1):    {(y_test == 1).sum():,} ({(y_test == 1).sum()/len(y_test)*100:.2f}%)\n\n")

    f.write("Predicted Distribution:\n")
    f.write(f"  No Spread (0): {pred_dist.get(0, 0):,} ({pred_dist.get(0, 0)/len(y_test_pred)*100:.2f}%)\n")
    f.write(f"  Spread (1):    {pred_dist.get(1, 0):,} ({pred_dist.get(1, 0)/len(y_test_pred)*100:.2f}%)\n\n")

    f.write("=" * 80 + "\n")
    f.write("PERFORMANCE METRICS\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)\n")
    f.write(f"Precision: {test_precision:.4f} ({test_precision*100:.2f}%)\n")
    f.write(f"Recall:    {test_recall:.4f} ({test_recall*100:.2f}%)\n")
    f.write(f"F1 Score:  {test_f1:.4f}\n")
    f.write(f"AUC-ROC:   {test_auc:.4f}\n")
    f.write(f"PR-AUC:    {test_pr_auc:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("CONFUSION MATRIX\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"                 Predicted\n")
    f.write(f"               No Spread  Spread\n")
    f.write(f"Actual No      {cm[0,0]:<10,} {cm[0,1]:<10,}\n")
    f.write(f"Actual Spread  {cm[1,0]:<10,} {cm[1,1]:<10,}\n\n")

    f.write(f"True Negatives  (TN): {cm[0,0]:,}\n")
    f.write(f"False Positives (FP): {cm[0,1]:,}\n")
    f.write(f"False Negatives (FN): {cm[1,0]:,}\n")
    f.write(f"True Positives  (TP): {cm[1,1]:,}\n\n")

    f.write(f"False Positive Rate: {fpr:.4f} ({fpr*100:.2f}%)\n")
    f.write(f"False Negative Rate: {fnr:.4f} ({fnr*100:.2f}%)\n\n")

    f.write("=" * 80 + "\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(classification_report(y_test, y_test_pred,
                                 target_names=['No Spread', 'Spread'],
                                 digits=4))
    f.write("\n")

    f.write("=" * 80 + "\n")
    f.write("PROCESSING INFORMATION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Prediction Time: {prediction_time:.2f} seconds\n")
    f.write(f"Prediction Rate: {len(y_test_pred)/prediction_time:,.0f} samples/second\n")
    f.write(f"Total Execution Time: {time.time() - start_time:.2f} seconds\n\n")

print(f"Results report saved to: {RESULTS_PATH}")

print("\n" + "=" * 80)
print("PREDICTION COMPLETE")
print("=" * 80)
print(f"\nFinal Summary:")
print(f"  Samples processed: {total_rows:,}")
print(f"  Overall accuracy:  {test_acc:.4f}")
print(f"  Results saved to:  {RESULTS_PATH}")
print("=" * 80)
