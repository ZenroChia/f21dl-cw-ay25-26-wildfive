import pandas as pd
import numpy as np
import argparse
import os
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import joblib
from imblearn.over_sampling import SMOTE

#This fucntion is used to load a CSV file,
#Identify the target column
#split into feature matrix X and target vector Y
def load_and_split(file_path, sep=None):
    print(f"\n - Loading data from: {file_path}")
    try:
        df = pd.read_csv(file_path, sep=None if sep in (None, 'auto') else sep, engine='python')
        print(f"- Loaded successfully. Shape: {df.shape}")
    except Exception as e:
        print(f" ERROR: Failed to read {file_path}: {e}")
        return None, None

    #pick the column that specifically has named as "fire_spread" as the target
    if 'fire_spread' in df.columns:
        X = df.drop('fire_spread', axis=1)
        y = df['fire_spread']
    #If there is no 'fire_spread' column, assume the last column is the label.
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
    return X, y


# -- Training Script ---
def train_model(train_files, output_dir, sep):
    start_time = time.time()
    print("="*80)
    print("TRAINING SCRIPT — Random Forest Model")
    print("="*80)

    # 1) --- Load Data ---
    X_list, y_list = [], []
    for f in train_files:
        X, y = load_and_split(f, sep)
        if X is not None:
            X_list.append(X)
            y_list.append(y)
    X_train = pd.concat(X_list, ignore_index=True)
    y_train = pd.concat(y_list, ignore_index=True)
    print(f" Combined shape: {X_train.shape}, Target: {y_train.shape}")

    # 2) --- Preprocessing ---
    print("\n[STEP 1] Converting to numeric & imputing missing values")
    X_train = X_train.apply(pd.to_numeric, errors='coerce')
    all_nan_cols = [c for c in X_train.columns if X_train[c].isna().all()]
    if all_nan_cols:
        print(f" Dropping non-numeric columns: {all_nan_cols}")
        X_train.drop(columns=all_nan_cols, inplace=True)

    imputer = SimpleImputer(strategy='median')
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)

    # 3) --- Apply SMOTE for balancing ---
    print("\n[STEP 2] Applying SMOTE for class balancing")
    smote = SMOTE(random_state=42)
    X_train_sm_arr, y_train_sm_arr = smote.fit_resample(X_train, y_train)
    X_train_sm = pd.DataFrame(X_train_sm_arr, columns=X_train.columns)
    y_train_sm = pd.Series(y_train_sm_arr)
    print(f" Original shape: {X_train.shape}, Balanced shape: {X_train_sm.shape}")

    # 4) --- Feature Selection ---
    print("\n[STEP 3] Feature selection using Mutual Information")
    k_value = X_train_sm.shape[1]  
    selector = SelectKBest(score_func=mutual_info_classif, k=k_value)
    X_train_selected = selector.fit_transform(X_train_sm, y_train_sm)
    selected_features = X_train_sm.columns[selector.get_support()]
    print(f"   Selected {len(selected_features)} features")

    # 5) --- Model Training ---
    print("\n[STEP 4] Training Random Forest with RandomizedSearchCV")
    rf = RandomForestClassifier(
        random_state=42,
        bootstrap=True,
        n_jobs=-1
    )

    # --- Hyperparameter Tuning ---
    param_dist = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, 30],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2', 0.2]
    }

    search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=15,
        scoring='recall',
        cv=3,
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    print("Starting model search...")
    t0 = time.time()
    search.fit(X_train_selected, y_train_sm)
    print(f"Search completed in {(time.time() - t0)/60:.2f} minutes.")
    print(f"Best params: {search.best_params_}")
    best_model = search.best_estimator_

    # --- Save Trained Artifacts ---
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(best_model, os.path.join(output_dir, "rf_model.joblib"), compress=3)
    joblib.dump(imputer, os.path.join(output_dir, "imputer.joblib"), compress=3)
    joblib.dump(selector, os.path.join(output_dir, "selector.joblib"), compress=3)
    joblib.dump(X_train.columns, os.path.join(output_dir, "columns.joblib"), compress=3)

    #save the best hyperparameters and training time to a text file.
    with open(os.path.join(output_dir, "best_params.txt"), "w") as f:
        f.write("Best Parameters Found:\n")
        for k, v in search.best_params_.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\nTotal Training Time: {(time.time() - start_time)/60:.2f} minutes\n")

    print("\n[INFO] Model and artifacts saved successfully.")
    print(f"Total training time: {(time.time() - start_time)/60:.2f} minutes")
    print("="*80)

#---Configure the File Path ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an optimized Random Forest model")
    parser.add_argument("--train-files", nargs="+", required=False, default=[
        #Insert the "Training File" here. 
        "features_array_2016-2017_training.csv",
        #Insert the "Validation File" here.
        "features_array_2016-2017_validation.csv"
    ])
    parser.add_argument("--output-dir", default="trained RF models/Training")
    parser.add_argument("--sep", default="auto")
    args = parser.parse_args()

    sep_arg = None if args.sep == "auto" else args.sep
    train_model(args.train_files, args.output_dir, sep_arg)
