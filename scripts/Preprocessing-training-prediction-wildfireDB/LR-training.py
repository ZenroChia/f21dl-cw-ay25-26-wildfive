import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import time
import pickle
import os


# Input paths
TRAINING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_training.csv" 
VALIDATION_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_validation.csv"  

# Define the base output directory
base_output_dir = r"d:\Downloads\WildfireDB\Logistic Regression"


# Output paths for models and results
RESULTS_PATH = os.path.join(base_output_dir, "logistic_regression_results.txt")
MODEL_L1_PATH = os.path.join(base_output_dir, "model_l1_lasso.pkl")
MODEL_L2_PATH = os.path.join(base_output_dir, "model_l2_ridge.pkl")
MODEL_ELASTIC_PATH = os.path.join(base_output_dir, "model_elasticnet.pkl")
SCALER_PATH = os.path.join(base_output_dir, "scaler.pkl")
BEST_MODEL_PATH = os.path.join(base_output_dir, "best_model.pkl")

start_time = time.time()

# Step 1: Load data
print("\n" + "="*80)
print("STEP 1: LOADING TRAINING AND VALIDATION DATA")
print("="*80)

print(f"\nLoading training set from: {TRAINING_PATH}")
df_train = pd.read_csv(TRAINING_PATH, sep="\t", low_memory=False)
print(f"Loaded: {df_train.shape[0]:,} rows x {df_train.shape[1]} columns")

print(f"\nLoading validation set from: {VALIDATION_PATH}")
df_val = pd.read_csv(VALIDATION_PATH, sep="\t", low_memory=False)
print(f"Loaded: {df_val.shape[0]:,} rows x {df_val.shape[1]} columns")

# Separate features and target
X_train = df_train.drop(columns=['fire_spread'])
y_train = df_train['fire_spread']

X_val = df_val.drop(columns=['fire_spread'])
y_val = df_val['fire_spread']

# Step 2: Standardize features (CRITICAL for regularization!)
print("\n" + "="*80)
print("STEP 2: STANDARDIZING FEATURES")
print("="*80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print(f"\nFeatures standardized")

# Save the scaler (needed for future predictions)
print(f"\nSaving scaler to: {SCALER_PATH}")
with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved")

# Step 3: Train models with different regularization methods
print("\n" + "="*80)
print("STEP 3: TRAINING MODELS WITH CROSS-VALIDATION")
print("="*80)

results = []

# Model 1: L1 (Lasso) Regularization
print("\n" + "-"*80)
print("MODEL 1: L1 (LASSO) REGULARIZATION")
print("Training with 5-fold cross-validation to find best regularization strength...")

l1_start = time.time()

model_l1 = LogisticRegressionCV(
    Cs=10,                    # Try 10 different regularization strengths
    cv=5,                     # 5-fold cross-validation
    penalty='l1',             # L1 (Lasso) regularization
    solver='liblinear',       # Required for L1
    class_weight='balanced',  # Handle class imbalance
    scoring='roc_auc',        # ROC-AUC as the metric
    max_iter=5000,            # Increased from 1000 to ensure convergence with 148 features
    tol=1e-4,                 # Tolerance for stopping criteria
    random_state=42,
    n_jobs=-1                 # Use all CPU cores
)

model_l1.fit(X_train_scaled, y_train)
l1_time = time.time() - l1_start

# Get predictions
y_train_pred_l1 = model_l1.predict(X_train_scaled)
y_val_pred_l1 = model_l1.predict(X_val_scaled)
y_val_proba_l1 = model_l1.predict_proba(X_val_scaled)[:, 1]

# Calculate metrics
train_acc_l1 = accuracy_score(y_train, y_train_pred_l1)
val_acc_l1 = accuracy_score(y_val, y_val_pred_l1)
val_precision_l1 = precision_score(y_val, y_val_pred_l1)
val_recall_l1 = recall_score(y_val, y_val_pred_l1)
val_f1_l1 = f1_score(y_val, y_val_pred_l1)
val_auc_l1 = roc_auc_score(y_val, y_val_proba_l1)

# Count non-zero coefficients (selected features)
non_zero_coefs_l1 = np.sum(model_l1.coef_ != 0)

print(f"\nTraining complete in {l1_time:.2f} seconds")
print(f"\nBest regularization strength (C): {model_l1.C_[0]:.4f}")
print(f"Features selected (non-zero coefficients): {non_zero_coefs_l1}/{X_train.shape[1]}")
print(f"\nTraining Performance:")
print(f"  Accuracy: {train_acc_l1:.4f}")
print(f"\nValidation Performance:")
print(f"  Accuracy:  {val_acc_l1:.4f}")
print(f"  Precision: {val_precision_l1:.4f}")
print(f"  Recall:    {val_recall_l1:.4f}")
print(f"  F1 Score:  {val_f1_l1:.4f}")
print(f"  AUC-ROC:   {val_auc_l1:.4f}")

results.append({
    'Model': 'L1 (Lasso)',
    'C': model_l1.C_[0],
    'Features_Selected': non_zero_coefs_l1,
    'Train_Accuracy': train_acc_l1,
    'Val_Accuracy': val_acc_l1,
    'Val_Precision': val_precision_l1,
    'Val_Recall': val_recall_l1,
    'Val_F1': val_f1_l1,
    'Val_AUC': val_auc_l1,
    'Training_Time': l1_time
})

# Save L1 model
print(f"\nSaving L1 model to: {MODEL_L1_PATH}")
with open(MODEL_L1_PATH, 'wb') as f:
    pickle.dump(model_l1, f)
print(f"L1 model saved")

# Model 2: L2 (Ridge) Regularization
print("\n" + "-"*80)
print("MODEL 2: L2 (RIDGE) REGULARIZATION")
print("Training with 5-fold cross-validation to find best regularization strength...")

l2_start = time.time()

model_l2 = LogisticRegressionCV(
    Cs=10,
    cv=5,
    penalty='l2',             # L2 (Ridge) regularization
    solver='lbfgs',           # Good general-purpose solver
    class_weight='balanced',  # Handle class imbalance
    scoring='roc_auc',        # ROC-AUC as the metric
    max_iter=5000,            # Increased from 1000 to ensure convergence with 148 features
    tol=1e-4,                 # Tolerance for stopping criteria
    random_state=42,
    n_jobs=-1
)

model_l2.fit(X_train_scaled, y_train)
l2_time = time.time() - l2_start

# Get predictions
y_train_pred_l2 = model_l2.predict(X_train_scaled)
y_val_pred_l2 = model_l2.predict(X_val_scaled)
y_val_proba_l2 = model_l2.predict_proba(X_val_scaled)[:, 1]

# Calculate metrics
train_acc_l2 = accuracy_score(y_train, y_train_pred_l2)
val_acc_l2 = accuracy_score(y_val, y_val_pred_l2)
val_precision_l2 = precision_score(y_val, y_val_pred_l2)
val_recall_l2 = recall_score(y_val, y_val_pred_l2)
val_f1_l2 = f1_score(y_val, y_val_pred_l2)
val_auc_l2 = roc_auc_score(y_val, y_val_proba_l2)

print(f"\nTraining complete in {l2_time:.2f} seconds")
print(f"\nBest regularization strength (C): {model_l2.C_[0]:.4f}")
print(f"All {X_train.shape[1]} features retained (L2 doesn't zero out features)")
print(f"\nTraining Performance:")
print(f"  Accuracy: {train_acc_l2:.4f}")
print(f"\nValidation Performance:")
print(f"  Accuracy:  {val_acc_l2:.4f}")
print(f"  Precision: {val_precision_l2:.4f}")
print(f"  Recall:    {val_recall_l2:.4f}")
print(f"  F1 Score:  {val_f1_l2:.4f}")
print(f"  AUC-ROC:   {val_auc_l2:.4f}")

results.append({
    'Model': 'L2 (Ridge)',
    'C': model_l2.C_[0],
    'Features_Selected': X_train.shape[1],  # All features
    'Train_Accuracy': train_acc_l2,
    'Val_Accuracy': val_acc_l2,
    'Val_Precision': val_precision_l2,
    'Val_Recall': val_recall_l2,
    'Val_F1': val_f1_l2,
    'Val_AUC': val_auc_l2,
    'Training_Time': l2_time
})

# Save L2 model
print(f"\nSaving L2 model to: {MODEL_L2_PATH}")
with open(MODEL_L2_PATH, 'wb') as f:
    pickle.dump(model_l2, f)
print(f"L2 model saved")

# Model 3: ElasticNet (L1 + L2 combined)
print("\n" + "-"*80)
print("MODEL 3: ELASTICNET (L1 + L2 COMBINED)")
print("Training with 5-fold cross-validation...")

elastic_start = time.time()

model_elastic = LogisticRegressionCV(
    Cs=10,
    cv=5,
    penalty='elasticnet',     # ElasticNet = L1 + L2
    solver='saga',            # Required for elasticnet
    l1_ratios=[0.5],          # 50% L1, 50% L2 (you can try different ratios)
    class_weight='balanced',  # Handle class imbalance
    scoring='roc_auc',        # ROC-AUC as the metric
    max_iter=10000,           # Increased from 2000 to 10000 - saga solver needs more iterations
    tol=1e-4,                 # Tolerance for stopping criteria
    random_state=42,
    n_jobs=-1
)

model_elastic.fit(X_train_scaled, y_train)
elastic_time = time.time() - elastic_start

# Get predictions
y_train_pred_elastic = model_elastic.predict(X_train_scaled)
y_val_pred_elastic = model_elastic.predict(X_val_scaled)
y_val_proba_elastic = model_elastic.predict_proba(X_val_scaled)[:, 1]

# Calculate metrics
train_acc_elastic = accuracy_score(y_train, y_train_pred_elastic)
val_acc_elastic = accuracy_score(y_val, y_val_pred_elastic)
val_precision_elastic = precision_score(y_val, y_val_pred_elastic)
val_recall_elastic = recall_score(y_val, y_val_pred_elastic)
val_f1_elastic = f1_score(y_val, y_val_pred_elastic)
val_auc_elastic = roc_auc_score(y_val, y_val_proba_elastic)

non_zero_coefs_elastic = np.sum(model_elastic.coef_ != 0)

print(f"\nTraining complete in {elastic_time:.2f} seconds")
print(f"\nBest regularization strength (C): {model_elastic.C_[0]:.4f}")
print(f"Features selected (non-zero coefficients): {non_zero_coefs_elastic}/{X_train.shape[1]}")
print(f"\nTraining Performance:")
print(f"  Accuracy: {train_acc_elastic:.4f}")
print(f"\nValidation Performance:")
print(f"  Accuracy:  {val_acc_elastic:.4f}")
print(f"  Precision: {val_precision_elastic:.4f}")
print(f"  Recall:    {val_recall_elastic:.4f}")
print(f"  F1 Score:  {val_f1_elastic:.4f}")
print(f"  AUC-ROC:   {val_auc_elastic:.4f}")

results.append({
    'Model': 'ElasticNet',
    'C': model_elastic.C_[0],
    'Features_Selected': non_zero_coefs_elastic,
    'Train_Accuracy': train_acc_elastic,
    'Val_Accuracy': val_acc_elastic,
    'Val_Precision': val_precision_elastic,
    'Val_Recall': val_recall_elastic,
    'Val_F1': val_f1_elastic,
    'Val_AUC': val_auc_elastic,
    'Training_Time': elastic_time
})

# Save ElasticNet model
print(f"\nSaving ElasticNet model to: {MODEL_ELASTIC_PATH}")
with open(MODEL_ELASTIC_PATH, 'wb') as f:
    pickle.dump(model_elastic, f)
print(f"ElasticNet model saved")

# Step 4: Compare models
print("\n" + "="*80)
print("STEP 4: MODEL COMPARISON")
print("="*80)

results_df = pd.DataFrame(results)

print("\nComparison Table:")
print("="*100)
print(f"{'Model':<15} {'Val F1':<10} {'Val AUC':<10} {'Val Acc':<10} {'Features':<10} {'Train Time':<12}")
print("-"*100)
for _, row in results_df.iterrows():
    print(f"{row['Model']:<15} {row['Val_F1']:<10.4f} {row['Val_AUC']:<10.4f} "
          f"{row['Val_Accuracy']:<10.4f} {row['Features_Selected']:<10} {row['Training_Time']:<12.2f}s")
print("="*100)

# Find best model using ROC_AUC
best_idx = results_df['Val_AUC'].idxmax()
best_model = results_df.iloc[best_idx]

# Select the best model object
if best_model['Model'] == 'L1 (Lasso)':
    best_model_obj = model_l1
elif best_model['Model'] == 'L2 (Ridge)':
    best_model_obj = model_l2
else:
    best_model_obj = model_elastic

print(f"\nBEST MODEL: {best_model['Model']}")
print(f"   Validation F1 Score: {best_model['Val_F1']:.4f}")
print(f"   Validation AUC-ROC:  {best_model['Val_AUC']:.4f}")
print(f"   Features Used:       {int(best_model['Features_Selected'])}/{X_train.shape[1]}")

# Save best model separately for easy access
print(f"\nSaving best model to: {BEST_MODEL_PATH}")
with open(BEST_MODEL_PATH, 'wb') as f:
    pickle.dump(best_model_obj, f)
print(f"Best model saved (for easy loading later!)")

# Step 5: Detailed analysis of best model
print("\n" + "="*80)
print(f"STEP 5: DETAILED ANALYSIS OF BEST MODEL ({best_model['Model']})")
print("="*80)

# Get predictions for best model
if best_model['Model'] == 'L1 (Lasso)':
    y_val_pred_best = y_val_pred_l1
elif best_model['Model'] == 'L2 (Ridge)':
    y_val_pred_best = y_val_pred_l2
else:
    y_val_pred_best = y_val_pred_elastic

# Confusion Matrix
print("\nConfusion Matrix (Validation Set):")
cm = confusion_matrix(y_val, y_val_pred_best)
print(f"\n                 Predicted")
print(f"               No Spread  Spread")
print(f"Actual No      {cm[0,0]:<10} {cm[0,1]:<10}")
print(f"Actual Spread  {cm[1,0]:<10} {cm[1,1]:<10}")

# Classification Report
print("\nDetailed Classification Report:")
print(classification_report(y_val, y_val_pred_best,
                          target_names=['No Spread', 'Spread']))

# Feature Importance (for L1 and ElasticNet)
if best_model['Model'] in ['L1 (Lasso)', 'ElasticNet']:
    print(f"\nTop 10 Most Important Features (by absolute coefficient):")
    coefs = best_model_obj.coef_[0]
    feature_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Coefficient': coefs,
        'Abs_Coefficient': np.abs(coefs)
    }).sort_values('Abs_Coefficient', ascending=False)

    print("-"*80)
    print(f"{'Rank':<6} {'Feature':<40} {'Coefficient':<15}")
    print("-"*80)
    for i, row in enumerate(feature_importance.head(10).iterrows(), 1):
        feat_name = row[1]['Feature']
        coef_val = row[1]['Coefficient']
        print(f"{i:<6} {feat_name:<40} {coef_val:<15.6f}")

# Step 6: Save results
print("\n" + "="*80)
print("STEP 6: SAVING RESULTS")
print("="*80)

with open(RESULTS_PATH, 'w') as f:
    f.write("="*80 + "\n")
    f.write("LOGISTIC REGRESSION TRAINING RESULTS\n")
    f.write("="*80 + "\n\n")

    f.write(f"Training Data: {TRAINING_PATH}\n")
    f.write(f"Validation Data: {VALIDATION_PATH}\n")
    f.write(f"Number of Features: {X_train.shape[1]}\n")
    f.write(f"Training Samples: {X_train.shape[0]:,}\n")
    f.write(f"Validation Samples: {X_val.shape[0]:,}\n\n")

    f.write("="*80 + "\n")
    f.write("MODEL COMPARISON\n")
    f.write("="*80 + "\n\n")
    f.write(results_df.to_string(index=False))
    f.write("\n\n")

    f.write("="*80 + "\n")
    f.write(f"BEST MODEL: {best_model['Model']}\n")
    f.write("="*80 + "\n\n")
    f.write(f"Validation F1 Score: {best_model['Val_F1']:.4f}\n")
    f.write(f"Validation AUC-ROC:  {best_model['Val_AUC']:.4f}\n")
    f.write(f"Validation Accuracy: {best_model['Val_Accuracy']:.4f}\n")
    f.write(f"Features Used:       {int(best_model['Features_Selected'])}/{X_train.shape[1]}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(f"  True Negatives:  {cm[0,0]}\n")
    f.write(f"  False Positives: {cm[0,1]}\n")
    f.write(f"  False Negatives: {cm[1,0]}\n")
    f.write(f"  True Positives:  {cm[1,1]}\n")

print(f"\nResults saved to: {RESULTS_PATH}")