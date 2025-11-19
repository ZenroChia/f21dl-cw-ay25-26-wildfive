import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score
)
import time

# Input paths
TESTING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_testing.csv"
SCALER_PATH = r"d:\Downloads\WildfireDB\Logistic Regression\scaler.pkl"
MODEL_PATH = r"d:\Downloads\WildfireDB\Logistic Regression\best_model.pkl"

# Output text path
RESULTS_PATH = r"d:\Downloads\WildfireDB\Logistic Regression\prediction\testing_predictions_results.txt"
# Configuration
CHUNKSIZE = 100000  # Process 100k rows at a time
DECISION_THRESHOLD = 0.5  # Custom decision threshold for classification, 0.5 by default

start_time = time.time()

# Step 1: Load the preprocessor and model
print("\n" + "="*80)
print("STEP 1: LOADING PREPROCESSOR AND MODEL")
print("="*80)

print(f"\nLoading preprocessor from: {SCALER_PATH}")
try:
    with open(SCALER_PATH, 'rb') as f:
        preprocessor = pickle.load(f)
    print(f"Preprocessor loaded successfully")
    print(f"Type: {type(preprocessor).__name__}")
except FileNotFoundError:
    print(f"\nERROR: Preprocessor file not found. ")
    print(f"  Expected: {SCALER_PATH}")
    print(f"  Please ensure you have trained the model first.")
    exit(1)

print(f"\nLoading model from: {MODEL_PATH}")
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded successfully")
    print(f"  Model type: {type(model).__name__}")
except FileNotFoundError:
    print(f"\nERROR: Model file not found.")
    print(f"  Expected: {MODEL_PATH}")
    print(f"  Please ensure you have trained the model first.")
    exit(1)

# Step 2: Process testing data in chunks
print("\n" + "="*80)
print("STEP 2: PROCESSING TESTING DATA IN CHUNKS")
print("="*80)

print(f"\nProcessing testing set from: {TESTING_PATH}")
print(f"Chunk size: {CHUNKSIZE:,} rows")
print()

# Accumulators for predictions and actuals
all_actuals = []
all_predictions = []
all_probabilities = []

total_rows = 0
chunk_num = 0
first_chunk = True
num_features = None

print("Starting chunk-based prediction...")

try:
    for chunk in pd.read_csv(TESTING_PATH, sep="\t", chunksize=CHUNKSIZE, iterator=True, index_col=False, low_memory=False):
        chunk_num += 1
        
        if first_chunk:
            print(f"First chunk loaded (Chunk #{chunk_num})")
            print(f"  Rows in chunk: {len(chunk):,}")
            print(f"  Columns:       {len(chunk.columns)}")
        
        # Check if fire_spread exists
        if 'fire_spread' not in chunk.columns:
            print(f"\nERROR: 'fire_spread' column not found in chunk #{chunk_num}!")
            print(f"Available columns: {list(chunk.columns)}")
            exit(1)
        
        # Separate features and target
        X_chunk = chunk.drop(columns=['fire_spread'])
        y_chunk = chunk['fire_spread']
        
        if first_chunk:
            num_features = X_chunk.shape[1]
            print(f"Features: {num_features}")
            
            # Show distribution for first chunk
            dist = y_chunk.value_counts().sort_index()
            print(f"\n  First chunk distribution:")
            print(f"    No-spread: {dist.get(0, 0):,} ({dist.get(0, 0)/len(y_chunk)*100:.2f}%)")
            print(f"    Spread:    {dist.get(1, 0):,} ({dist.get(1, 0)/len(y_chunk)*100:.2f}%)")
            
            print()
            first_chunk = False
        
        # Step 3: Preprocess features for this chunk
        X_chunk_scaled = preprocessor.transform(X_chunk)
        
        # Step 4: Make predictions for this chunk using CUSTOM THRESHOLD
        # Get probabilities first
        y_chunk_proba = model.predict_proba(X_chunk_scaled)[:, 1]
        
        # Apply custom threshold, default is 0.5
        y_chunk_pred = (y_chunk_proba >= DECISION_THRESHOLD).astype(int)
        
        # Accumulate results
        all_actuals.extend(y_chunk.values)
        all_predictions.extend(y_chunk_pred)
        all_probabilities.extend(y_chunk_proba)
        
        total_rows += len(chunk)
        print(f"Processed {total_rows:,} rows (Chunk #{chunk_num})...")

except FileNotFoundError:
    print(f"\nERROR: Testing file not found!")
    print(f"  Expected: {TESTING_PATH}")
    print(f"  Please ensure you have preprocessed the testing data.")
    exit(1)

# Convert to numpy arrays
y_test = np.array(all_actuals)
y_test_pred = np.array(all_predictions)
y_test_proba = np.array(all_probabilities)

print(f"\nAll chunks processed!")
print(f"  Total rows:    {total_rows:,}")
print(f"  Distribution: {(y_test == 0).sum():,} no-spread ({(y_test == 0).sum()/len(y_test)*100:.2f}%), "
      f"{(y_test == 1).sum():,} spread ({(y_test == 1).sum()/len(y_test)*100:.2f}%)")

# Show prediction distribution
pred_dist = pd.Series(y_test_pred).value_counts().sort_index()
print(f"\nPrediction distribution:")
print(f"  Predicted no-spread: {pred_dist.get(0, 0):,} ({pred_dist.get(0, 0)/len(y_test_pred)*100:.2f}%)")
print(f"  Predicted spread:    {pred_dist.get(1, 0):,} ({pred_dist.get(1, 0)/len(y_test_pred)*100:.2f}%)")

# Step 5: Evaluate performance
print("\n" + "="*80)
print("STEP 5: EVALUATING PERFORMANCE")
print("="*80)

prediction_time = time.time() - start_time

print(f"\nPredictions complete in {prediction_time:.2f} seconds")
print(f"Prediction rate: {len(y_test_pred)/prediction_time:,.0f} samples/second")

# Calculate metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_proba)
test_pr_auc = average_precision_score(y_test, y_test_proba)

print("\nTesting Set Performance:")
print("-"*80)
print(f"  Accuracy:  {test_acc:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall:    {test_recall:.4f}")
print(f"  F1 Score:  {test_f1:.4f}")
print(f"  AUC-ROC:   {test_auc:.4f}")
print(f"  PR-AUC:    {test_pr_auc:.4f}")
print("-"*80)

# Confusion Matrix
print("\n" + "="*80)
print("CONFUSION MATRIX")
print("="*80)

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
print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORT")
print("="*80)

print("\n" + classification_report(y_test, y_test_pred, 
                                   target_names=['No Spread', 'Spread'],
                                   digits=4))

# Step 6: Save detailed results
print("\n" + "="*80)
print("STEP 6: SAVING RESULTS REPORT")
print("="*80)

print(f"\nGenerating comprehensive report...")

with open(RESULTS_PATH, 'w') as f:
    f.write("="*80 + "\n")
    f.write("LOGISTIC REGRESSION - TESTING SET EVALUATION RESULTS\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Testing Data: {TESTING_PATH}\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Scaler: {SCALER_PATH}\n")
    f.write(f"Decision Threshold: {DECISION_THRESHOLD}\n\n")
    
    f.write("="*80 + "\n")
    f.write("DATASET INFORMATION\n")
    f.write("="*80 + "\n\n")
    f.write(f"Number of Features: {num_features}\n")
    f.write(f"Testing Samples: {total_rows:,}\n\n")
    
    f.write("Actual Distribution:\n")
    f.write(f"  No Spread (0): {(y_test == 0).sum():,} ({(y_test == 0).sum()/len(y_test)*100:.2f}%)\n")
    f.write(f"  Spread (1):    {(y_test == 1).sum():,} ({(y_test == 1).sum()/len(y_test)*100:.2f}%)\n\n")
    
    f.write("Predicted Distribution:\n")
    f.write(f"  No Spread (0): {pred_dist.get(0, 0):,} ({pred_dist.get(0, 0)/len(y_test_pred)*100:.2f}%)\n")
    f.write(f"  Spread (1):    {pred_dist.get(1, 0):,} ({pred_dist.get(1, 0)/len(y_test_pred)*100:.2f}%)\n\n")
    
    f.write("="*80 + "\n")
    f.write("PERFORMANCE METRICS\n")
    f.write("="*80 + "\n\n")
    f.write(f"Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)\n")
    f.write(f"Precision: {test_precision:.4f} ({test_precision*100:.2f}%)\n")
    f.write(f"Recall:    {test_recall:.4f} ({test_recall*100:.2f}%)\n")
    f.write(f"F1 Score:  {test_f1:.4f}\n")
    f.write(f"AUC-ROC:   {test_auc:.4f}\n")
    f.write(f"PR-AUC:    {test_pr_auc:.4f}\n\n")
    
    f.write("="*80 + "\n")
    f.write("CONFUSION MATRIX\n")
    f.write("="*80 + "\n\n")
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
    
    f.write("="*80 + "\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write("="*80 + "\n\n")
    f.write(classification_report(y_test, y_test_pred, 
                                 target_names=['No Spread', 'Spread'],
                                 digits=4))
    f.write("\n")
    
    f.write("="*80 + "\n")
    f.write("PROCESSING INFORMATION\n")
    f.write("="*80 + "\n\n")
    f.write(f"Prediction Time: {prediction_time:.2f} seconds\n")
    f.write(f"Prediction Rate: {len(y_test_pred)/prediction_time:,.0f} samples/second\n")
    f.write(f"Total Execution Time: {time.time() - start_time:.2f} seconds\n\n")

print(f"Results report saved to: {RESULTS_PATH}")