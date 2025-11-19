import pandas as pd
import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, auc, roc_curve, precision_recall_curve, confusion_matrix

# ============================================================================
# CONFIGURATION - Update these paths for your environment
# ============================================================================

# Input paths
TESTING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_testing.csv"
MODEL_PATH = r"d:\Downloads\WildfireDB\Random Forest\rf_model.joblib"
IMPUTER_PATH = r"d:\Downloads\WildfireDB\Random Forest\imputer.joblib"
SELECTOR_PATH = r"d:\Downloads\WildfireDB\Random Forest\selector.joblib"
COLUMNS_PATH = r"d:\Downloads\WildfireDB\Random Forest\columns.joblib"

# Output paths
OUTPUT_DIR = r"d:\Downloads\WildfireDB\Random Forest\predictions"
RESULTS_PATH = os.path.join(OUTPUT_DIR, "test_performance_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
ROC_CURVE_PATH = os.path.join(OUTPUT_DIR, "roc_curve.png")
PR_CURVE_PATH = os.path.join(OUTPUT_DIR, "pr_curve.png")

# Prediction parameters
TARGET_COLUMN = "fire_spread"
PROBABILITY_THRESHOLD = 0.5  # Threshold for converting probabilities to predictions
CHUNK_SIZE = 70_000  # Process 70k rows at a time
SEP = "\t"  # Tab-separated CSV files

# ============================================================================
# PREDICTION PIPELINE
# ============================================================================

start_time = time.time()

print("=" * 80)
print("RANDOM FOREST MODEL PREDICTION")
print("=" * 80)

# Step 1: Load model and preprocessing artifacts
print("\n" + "=" * 80)
print("STEP 1: LOADING MODEL AND PREPROCESSING ARTIFACTS")
print("=" * 80)

print(f"\nLoading model from: {MODEL_PATH}")
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully")
except FileNotFoundError:
    print(f"\nERROR: Model file not found: {MODEL_PATH}")
    print("Please ensure you have trained the model first.")
    exit(1)

print(f"\nLoading imputer from: {IMPUTER_PATH}")
try:
    imputer = joblib.load(IMPUTER_PATH)
    print("Imputer loaded successfully")
except FileNotFoundError:
    print(f"\nERROR: Imputer file not found: {IMPUTER_PATH}")
    exit(1)

print(f"\nLoading feature selector from: {SELECTOR_PATH}")
try:
    selector = joblib.load(SELECTOR_PATH)
    print("Selector loaded successfully")
except FileNotFoundError:
    print(f"\nERROR: Selector file not found: {SELECTOR_PATH}")
    exit(1)

print(f"\nLoading column metadata from: {COLUMNS_PATH}")
try:
    train_columns = joblib.load(COLUMNS_PATH)
    print(f"Column metadata loaded successfully ({len(train_columns)} columns)")
except FileNotFoundError:
    print(f"\nERROR: Columns file not found: {COLUMNS_PATH}")
    exit(1)

print(f"\nUsing probability threshold: {PROBABILITY_THRESHOLD}")

# Step 2: Process testing data in chunks
print("\n" + "=" * 80)
print("STEP 2: PROCESSING TESTING DATA IN CHUNKS")
print("=" * 80)

print(f"\nProcessing testing set from: {TESTING_PATH}")
print(f"Chunk size: {CHUNK_SIZE:,} rows")

# Initialize accumulators for predictions and actuals
all_y_true = []
all_y_pred = []
all_scores = []

# Initialize confusion matrix components
total_TN = total_FP = total_FN = total_TP = 0
total_rows = 0

print("\nStarting chunk-based prediction...")

try:
    for chunk_idx, df_chunk in enumerate(pd.read_csv(TESTING_PATH, sep=SEP, chunksize=CHUNK_SIZE)):
        print(f"Processing chunk {chunk_idx + 1}...")

        # Split into features and target
        if TARGET_COLUMN in df_chunk.columns:
            X_chunk = df_chunk.drop(TARGET_COLUMN, axis=1)
            y_chunk = df_chunk[TARGET_COLUMN].values
        else:
            # Assume last column is target if 'fire_spread' not found
            X_chunk = df_chunk.iloc[:, :-1]
            y_chunk = df_chunk.iloc[:, -1].values

        # Ensure all columns match training columns (same order, missing filled with NaN)
        X_chunk = X_chunk.reindex(columns=train_columns, fill_value=np.nan)

        # Apply same preprocessing as training script
        X_chunk_imp = imputer.transform(X_chunk)
        X_chunk_sel = selector.transform(X_chunk_imp)

        # Make predictions for this chunk
        if hasattr(model, "predict_proba"):
            scores_chunk = model.predict_proba(X_chunk_sel)[:, 1]
            y_pred_chunk = (scores_chunk >= PROBABILITY_THRESHOLD).astype(int)
        else:
            y_pred_chunk = model.predict(X_chunk_sel)
            scores_chunk = y_pred_chunk.astype(float)

        # Update total rows processed
        total_rows += len(y_chunk)

        # Update confusion matrix components
        cm_chunk = confusion_matrix(y_chunk, y_pred_chunk, labels=[0, 1])
        tn_chunk, fp_chunk, fn_chunk, tp_chunk = cm_chunk.ravel()
        total_TN += tn_chunk
        total_FP += fp_chunk
        total_FN += fn_chunk
        total_TP += tp_chunk

        # Store for overall metrics
        all_y_true.append(y_chunk)
        all_y_pred.append(y_pred_chunk)
        all_scores.append(scores_chunk)

except FileNotFoundError:
    print(f"\nERROR: Testing file not found: {TESTING_PATH}")
    exit(1)

print(f"\nAll chunks processed!")
print(f"  Total testing samples: {total_rows:,}")

# Merge all chunks into single arrays
y_test = np.concatenate(all_y_true)
y_pred = np.concatenate(all_y_pred)
scores = np.concatenate(all_scores)

# Final confusion matrix from accumulated counts
cm = np.array([[total_TN, total_FP],
               [total_FN, total_TP]])

# Step 3: Evaluate performance metrics
print("\n" + "=" * 80)
print("STEP 3: EVALUATING PERFORMANCE METRICS")
print("=" * 80)

# Calculate ROC-AUC
roc_auc = roc_auc_score(y_test, scores)

# Calculate PR-AUC
precision_curve, recall_curve, _ = precision_recall_curve(y_test, scores)
pr_auc = auc(recall_curve, precision_curve)

print("\nPerformance Metrics:")
print(f"  ROC-AUC: {roc_auc:.4f}")
print(f"  PR-AUC:  {pr_auc:.4f}")

# Display confusion matrix
print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

print(f"\n                 Predicted")
print(f"               No Spread  Spread")
print(f"Actual No      {total_TN:>10,}  {total_FP:>10,}")
print(f"Actual Spread  {total_FN:>10,}  {total_TP:>10,}")

print(f"\nBreakdown:")
print(f"  True Negatives  (TN): {total_TN:,} - Correctly predicted no spread")
print(f"  False Positives (FP): {total_FP:,} - Incorrectly predicted spread (false alarm)")
print(f"  False Negatives (FN): {total_FN:,} - Missed actual spread (dangerous!)")
print(f"  True Positives  (TP): {total_TP:,} - Correctly predicted spread")

# Step 4: Generate and save visualizations
print("\n" + "=" * 80)
print("STEP 4: GENERATING VISUALIZATIONS")
print("=" * 80)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Confusion Matrix visualization
fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
image = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

ax_cm.set_title("Confusion Matrix")
plt.colorbar(image, ax=ax_cm)

ax_cm.set_xticks([0, 1])
ax_cm.set_xticklabels(["No Spread", "Spread"])
ax_cm.set_yticks([0, 1])
ax_cm.set_yticklabels(["No Spread", "Spread"])

# Display raw numbers inside each cell
threshold = cm.max() / 2.0
for row in range(cm.shape[0]):
    for col in range(cm.shape[1]):
        value = cm[row, col]
        ax_cm.text(
            col,
            row,
            f"{value:,}",
            ha="center",
            va="center",
            color="white" if value > threshold else "black",
        )

ax_cm.set_ylabel("Actual")
ax_cm.set_xlabel("Predicted")

plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
plt.close(fig_cm)
print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")

# ROC Curve visualization
fpr, tpr, _ = roc_curve(y_test, scores)
fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
ax_roc.plot(
    fpr,
    tpr,
    color="darkorange",
    lw=2,
    label=f"ROC curve (AUC = {roc_auc:.3f})",
)
ax_roc.plot(
    [0, 1],
    [0, 1],
    color="navy",
    lw=1,
    linestyle="--",
    label="Random guess",
)

ax_roc.set_xlim([0.0, 1.0])
ax_roc.set_ylim([0.0, 1.05])
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("Receiver Operating Characteristic (ROC)")
ax_roc.legend(loc="lower right")

plt.tight_layout()
plt.savefig(ROC_CURVE_PATH, dpi=150)
plt.close(fig_roc)
print(f"ROC curve saved to: {ROC_CURVE_PATH}")

# Precision-Recall Curve visualization
fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
ax_pr.plot(
    recall_curve,
    precision_curve,
    color="green",
    lw=2,
    label=f"PR curve (AUC = {pr_auc:.3f})",
)

ax_pr.set_xlim([0.0, 1.0])
ax_pr.set_ylim([0.0, 1.05])
ax_pr.set_xlabel("Recall")
ax_pr.set_ylabel("Precision")
ax_pr.set_title("Precision - Recall Curve")
ax_pr.legend(loc="lower left")

plt.tight_layout()
plt.savefig(PR_CURVE_PATH, dpi=150)
plt.close(fig_pr)
print(f"PR curve saved to: {PR_CURVE_PATH}")

# Step 5: Save results report
print("\n" + "=" * 80)
print("STEP 5: SAVING RESULTS REPORT")
print("=" * 80)

prediction_time = time.time() - start_time

with open(RESULTS_PATH, "w") as f:
    f.write("=" * 80 + "\n")
    f.write("RANDOM FOREST MODEL - TESTING SET EVALUATION RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Testing Data: {TESTING_PATH}\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Probability Threshold: {PROBABILITY_THRESHOLD}\n\n")

    f.write("=" * 80 + "\n")
    f.write("PERFORMANCE METRICS\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"ROC-AUC: {roc_auc:.4f}\n")
    f.write(f"PR-AUC:  {pr_auc:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("CONFUSION MATRIX\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"                 Predicted\n")
    f.write(f"               No Spread  Spread\n")
    f.write(f"Actual No      {total_TN:>10,}  {total_FP:>10,}\n")
    f.write(f"Actual Spread  {total_FN:>10,}  {total_TP:>10,}\n\n")

    f.write("Breakdown:\n")
    f.write(f"  True Negatives  (TN): {total_TN:,} - Correctly predicted no spread\n")
    f.write(f"  False Positives (FP): {total_FP:,} - Incorrectly predicted spread (false alarm)\n")
    f.write(f"  False Negatives (FN): {total_FN:,} - Missed actual spread (dangerous!)\n")
    f.write(f"  True Positives  (TP): {total_TP:,} - Correctly predicted spread\n\n")

    f.write("=" * 80 + "\n")
    f.write("PROCESSING INFORMATION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Total testing samples: {total_rows:,}\n")
    f.write(f"Prediction time: {prediction_time:.2f} seconds\n")

print(f"Results report saved to: {RESULTS_PATH}")

print("\n" + "=" * 80)
print("PREDICTION COMPLETE")
print("=" * 80)
print(f"\nFinal Summary:")
print(f"  Samples processed: {total_rows:,}")
print(f"  ROC-AUC: {roc_auc:.4f}")
print(f"  PR-AUC:  {pr_auc:.4f}")
print(f"  Results saved to: {OUTPUT_DIR}")
print("=" * 80)
