import pandas as pd
import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, auc, roc_curve, precision_recall_curve, confusion_matrix

# --- CONFIGURATION SECTION ---
MODEL_PATH = "trained RF models/Training/rf_model.joblib"
IMPUTER_PATH = "trained RF models/Training/imputer.joblib"
SELECTOR_PATH = "trained RF models/Training/selector.joblib"
COLUMNS_PATH = "trained RF models/Training/columns.joblib"
#Insert the "Testing File" here
TEST_FILE = "features_array_2016-2017_test-001.csv"
OUTPUT_DIR = "trained RF models/Final Testing"
SEP = "\t"

# --- Probability Threshold for Spread ---
PROBABILITY_THRESHOLD = 0.5

# --- Chunk size for Dataset processing ---
CHUNK_SIZE = 70_000 

#This function is used to load a CSV file
#identify the target column
#split into feature matrix X and target vector y
def load_and_split(file_path, sep=SEP):
    print(f"  - Loading data from: {file_path}")
    df = pd.read_csv(file_path, sep=sep)

    #pick the column that specifically has named as "fire_spread" as the target
    if "fire_spread" in df.columns:
        X = df.drop("fire_spread", axis=1)
        y = df["fire_spread"]
    #else If there is no 'fire_spread' column, assume the last column is the label.
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
    return X, y


# -- Testing Script ---
def test_model():
    start_time = time.time()

    print("\n" + "=" * 80)
    print("MODEL TESTING")
    print("=" * 80)

    # --- Load model and preprocessing artifacts ---
    print(f"- Loading model and artifacts from: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    selector = joblib.load(SELECTOR_PATH)
    train_columns = joblib.load(COLUMNS_PATH)
    print("Model, imputer, and selector loaded successfully.")

    # --- Load and process Testing Data in chunks ---
    print("\n [STEP 1] Loading and Processing Test File in Chunks:")
    total_rows = 0

    #collect all true labels, predictions, and scores for global metrics
    all_y_true = []
    all_y_pred = []
    all_scores = []

    #Initialize confusion matrix components
    total_TN = total_FP = total_FN = total_TP = 0

    #read the test CSV in chunks
    for chunk_idx, df_chunk in enumerate(
        pd.read_csv(TEST_FILE, sep=SEP, chunksize=CHUNK_SIZE)
    ):
        print(f"- Processing chunk {chunk_idx + 1}...")

        #split into (X) features and (y) labels
        if "fire_spread" in df_chunk.columns:
            X_chunk = df_chunk.drop("fire_spread", axis=1)
            y_chunk = df_chunk["fire_spread"].values
        else:
            X_chunk = df_chunk.iloc[:, :-1]
            y_chunk = df_chunk.iloc[:, -1].values

        #make sure all columns match training columns (same order, missing filled with NaN)
        X_chunk = X_chunk.reindex(columns=train_columns, fill_value=np.nan)

        # --- Apply same Preprocessing as Training Script ---
        X_chunk_imp = imputer.transform(X_chunk)
        X_chunk_sel = selector.transform(X_chunk_imp)

        # --- Make predictions for this chunk ---
        if hasattr(model, "predict_proba"):
            scores_chunk = model.predict_proba(X_chunk_sel)[:, 1]
            y_pred_chunk = (scores_chunk >= PROBABILITY_THRESHOLD).astype(int)
        else:
            y_pred_chunk = model.predict(X_chunk_sel)
            #If there is no "predict_proba", fall back
            scores_chunk = y_pred_chunk.astype(float)

        #update total rows processed
        total_rows += len(y_chunk)

        #update confusion matrix using the chunks
        cm_chunk = confusion_matrix(y_chunk, y_pred_chunk, labels=[0, 1])
        tn_chunk, fp_chunk, fn_chunk, tp_chunk = cm_chunk.ravel()
        total_TN += tn_chunk
        total_FP += fp_chunk
        total_FN += fn_chunk
        total_TP += tp_chunk

        #store overall for later metrics
        all_y_true.append(y_chunk)
        all_y_pred.append(y_pred_chunk)
        all_scores.append(scores_chunk)

    print(f" The total testing samples processed: {total_rows}")

    #Merge all chunks into single array
    y_test = np.concatenate(all_y_true)
    y_pred = np.concatenate(all_y_pred)
    scores = np.concatenate(all_scores)

    #Final confusion matrix from the accumulated counts
    cm = np.array([[total_TN, total_FP],
                   [total_FN, total_TP]])

    # --- Evaluate performance metric ---
    print("\n" + "=" * 80)
    print(" [STEP 4] Final Performance Results")
    print("=" * 80)

    #calculate ROC-AUC
    roc_auc = roc_auc_score(y_test, scores)

    #calculate PR-AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, scores)
    pr_auc = auc(recall_curve, precision_curve)

    neg_total = total_TN + total_FP
    fpr_no_spread = (total_FP / neg_total) if neg_total > 0 else 0.0

    # --- Visualisation: Confusion Matrix ---
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    image = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

    ax_cm.set_title("Confusion Matrix")
    plt.colorbar(image, ax=ax_cm)

    ax_cm.set_xticks([0, 1])
    ax_cm.set_xticklabels(["No Spread", "Spread"])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_yticklabels(["No Spread", "Spread"])

    #display the raw numbers inside each cell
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
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig_cm)

    # --- Visualisation: ROC Curve ---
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
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig_roc)

    # --- Visualisation: Precision–Recall Curve ---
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
    plt.savefig(os.path.join(OUTPUT_DIR, "pr_curve.png"), dpi=150)
    plt.close(fig_pr)

    # --- Print Results ---
    print("\n--- Metrics ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")

    print("\n Predicted")
    print("               No Spread  Spread")
    print(f"Actual No      {total_TN:>10,}  {total_FP:>10,}")
    print(f"Actual Spread  {total_FN:>10,}  {total_TP:>10,}")

    print("\n Breakdown:")
    print(f"True Negatives  (TN): {total_TN:,} - Correctly predicted no spread")
    print(f"False Positives (FP): {total_FP:,} - Incorrectly predicted spread (false alarm)")
    print(f"False Negatives (FN): {total_FN:,} - Missed actual spread (dangerous!)")
    print(f"True Positives  (TP): {total_TP:,} - Correctly predicted spread")

    # --- Save results to file ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(OUTPUT_DIR, "test_performance_report.txt")

    with open(report_path, "w") as f:
        f.write("--- Metrics ---\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"PR-AUC: {pr_auc:.4f}\n")

        f.write("Predicted\n")
        f.write("               No Spread  Spread\n")
        f.write(f"Actual No      {total_TN:>10,}  {total_FP:>10,}\n")
        f.write(f"Actual Spread  {total_FN:>10,}  {total_TP:>10,}\n\n")

        f.write("Breakdown:\n")
        f.write(f"True Negatives  (TN): {total_TN:,} - Correctly predicted no spread\n")
        f.write(f"False Positives (FP): {total_FP:,} - Incorrectly predicted spread (false alarm)\n")
        f.write(f"False Negatives (FN): {total_FN:,} - Missed actual spread (dangerous!)\n")
        f.write(f"True Positives  (TP): {total_TP:,} - Correctly predicted spread\n")
        f.write(f"\nTotal testing time: {(time.time() - start_time):.2f} seconds\n")

    print(f"\n Report saved to: {report_path}")
    print("=" * 80)
    print(
        f"--- SCRIPT FINISHED (Total Time: {(time.time() - start_time):.2f} seconds) ---"
    )
    print("=" * 80)

if __name__ == "__main__":
    test_model()