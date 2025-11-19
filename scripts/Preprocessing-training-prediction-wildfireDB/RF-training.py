import pandas as pd
import numpy as np
import os
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import joblib
from imblearn.over_sampling import SMOTE

# ============================================================================
# CONFIGURATION - Update these paths for your environment
# ============================================================================

# Input paths
TRAINING_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_training.csv"
VALIDATION_PATH = r"d:\Downloads\wildfireDB\features_array_2016-2017_validation.csv"

# Output paths
OUTPUT_DIR = r"d:\Downloads\WildfireDB\Random Forest"
MODEL_PATH = os.path.join(OUTPUT_DIR, "rf_model.joblib")
IMPUTER_PATH = os.path.join(OUTPUT_DIR, "imputer.joblib")
SELECTOR_PATH = os.path.join(OUTPUT_DIR, "selector.joblib")
COLUMNS_PATH = os.path.join(OUTPUT_DIR, "columns.joblib")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "best_params.txt")

# Training parameters
TARGET_COLUMN = "fire_spread"
RANDOM_SEED = 42
SEP = "auto"  # Auto-detect separator (comma or tab)

# Hyperparameter search parameters
N_ITER = 15  # Number of parameter combinations to try
CV_FOLDS = 3
SCORING_METRIC = "recall"
N_JOBS = -1  # Use all available CPU cores

# ============================================================================
# TRAINING PIPELINE
# ============================================================================

start_time = time.time()

print("=" * 80)
print("RANDOM FOREST MODEL TRAINING")
print("=" * 80)

# Step 1: Load training and validation data
print("\n" + "=" * 80)
print("STEP 1: LOADING TRAINING AND VALIDATION DATA")
print("=" * 80)

train_files = [TRAINING_PATH, VALIDATION_PATH]
X_list, y_list = [], []

for file_path in train_files:
    print(f"\n - Loading data from: {file_path}")
    try:
        # Try auto-detecting separator
        df = pd.read_csv(file_path, sep=None if SEP == "auto" else SEP, engine='python')
        print(f"- Loaded successfully. Shape: {df.shape}")
    except Exception as e:
        print(f" ERROR: Failed to read {file_path}: {e}")
        continue

    # Split features and target
    if TARGET_COLUMN in df.columns:
        X = df.drop(TARGET_COLUMN, axis=1)
        y = df[TARGET_COLUMN]
    else:
        # Assume last column is target if 'fire_spread' not found
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

    X_list.append(X)
    y_list.append(y)

# Combine all datasets
X_train = pd.concat(X_list, ignore_index=True)
y_train = pd.concat(y_list, ignore_index=True)
print(f"\nCombined shape: {X_train.shape}, Target: {y_train.shape}")

# Step 2: Preprocessing - Convert to numeric and impute missing values
print("\n" + "=" * 80)
print("STEP 2: CONVERTING TO NUMERIC & IMPUTING MISSING VALUES")
print("=" * 80)

# Convert all columns to numeric, coercing errors to NaN
X_train = X_train.apply(pd.to_numeric, errors='coerce')

# Drop columns that are entirely NaN (non-numeric columns)
all_nan_cols = [c for c in X_train.columns if X_train[c].isna().all()]
if all_nan_cols:
    print(f"Dropping {len(all_nan_cols)} non-numeric columns")
    X_train.drop(columns=all_nan_cols, inplace=True)

# Impute missing values using median strategy
imputer = SimpleImputer(strategy='median')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
print(f"Preprocessing complete. Final shape: {X_train.shape}")

# Step 3: Apply SMOTE for class balancing
print("\n" + "=" * 80)
print("STEP 3: APPLYING SMOTE FOR CLASS BALANCING")
print("=" * 80)

print(f"Original class distribution: {np.bincount(y_train.astype(int))}")

smote = SMOTE(random_state=RANDOM_SEED)
X_train_sm_arr, y_train_sm_arr = smote.fit_resample(X_train, y_train)
X_train_sm = pd.DataFrame(X_train_sm_arr, columns=X_train.columns)
y_train_sm = pd.Series(y_train_sm_arr)

print(f"After SMOTE: {np.bincount(y_train_sm.astype(int))}")
print(f"Balanced shape: {X_train_sm.shape}")

# Step 4: Feature selection using Mutual Information
print("\n" + "=" * 80)
print("STEP 4: FEATURE SELECTION USING MUTUAL INFORMATION")
print("=" * 80)

# Select all features (k = number of features)
k_value = X_train_sm.shape[1]
selector = SelectKBest(score_func=mutual_info_classif, k=k_value)
X_train_selected = selector.fit_transform(X_train_sm, y_train_sm)
selected_features = X_train_sm.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features out of {k_value}")

# Step 5: Train Random Forest with RandomizedSearchCV
print("\n" + "=" * 80)
print("STEP 5: TRAINING RANDOM FOREST WITH RANDOMIZEDSEARCHCV")
print("=" * 80)

# Define base Random Forest classifier
rf = RandomForestClassifier(
    random_state=RANDOM_SEED,
    bootstrap=True,
    n_jobs=N_JOBS
)

# Define hyperparameter search space
param_dist = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2', 0.2]
}

print(f"Hyperparameter search space: {param_dist}")
print(f"Search iterations: {N_ITER}")
print(f"Cross-validation folds: {CV_FOLDS}")
print(f"Scoring metric: {SCORING_METRIC}")

# Perform randomized search
search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=N_ITER,
    scoring=SCORING_METRIC,
    cv=CV_FOLDS,
    verbose=2,
    random_state=RANDOM_SEED,
    n_jobs=N_JOBS
)

print("\nStarting hyperparameter search...")
search_start = time.time()
search.fit(X_train_selected, y_train_sm)
search_time = (time.time() - search_start) / 60

print(f"\nSearch completed in {search_time:.2f} minutes")
print(f"Best parameters found: {search.best_params_}")
print(f"Best {SCORING_METRIC} score: {search.best_score_:.4f}")

best_model = search.best_estimator_

# Step 6: Save trained artifacts
print("\n" + "=" * 80)
print("STEP 6: SAVING MODEL AND PREPROCESSING ARTIFACTS")
print("=" * 80)

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Save all artifacts
joblib.dump(best_model, MODEL_PATH, compress=3)
joblib.dump(imputer, IMPUTER_PATH, compress=3)
joblib.dump(selector, SELECTOR_PATH, compress=3)
joblib.dump(X_train.columns, COLUMNS_PATH, compress=3)

print(f"\nSaved artifacts:")
print(f"  Model:    {MODEL_PATH}")
print(f"  Imputer:  {IMPUTER_PATH}")
print(f"  Selector: {SELECTOR_PATH}")
print(f"  Columns:  {COLUMNS_PATH}")

# Save best parameters and training summary
with open(RESULTS_PATH, "w") as f:
    f.write("=" * 80 + "\n")
    f.write("RANDOM FOREST MODEL TRAINING RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write("Best Parameters Found:\n")
    for k, v in search.best_params_.items():
        f.write(f"  {k}: {v}\n")

    f.write(f"\nBest {SCORING_METRIC} score: {search.best_score_:.4f}\n")
    f.write(f"Hyperparameter search time: {search_time:.2f} minutes\n")
    f.write(f"Total training time: {(time.time() - start_time)/60:.2f} minutes\n")

print(f"  Results:  {RESULTS_PATH}")

training_time = (time.time() - start_time) / 60

print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)
print(f"\nTotal training time: {training_time:.2f} minutes")
print(f"\nModel artifacts saved to: {OUTPUT_DIR}")
print("=" * 80)
