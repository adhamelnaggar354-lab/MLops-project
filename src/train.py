import os
import pandas as pd
import numpy as np
import pickle
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"

def train_and_evaluate():
    # 1. Ensure processed data exists
    if not os.path.exists(f"{PROCESSED_DIR}/X_train.csv"):
        print("❌ Processed data not found. Run preprocess.py first.")
        return

    print("🚀 Loading processed data...")
    X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
    X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
    y_train = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").values.ravel()
    y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").values.ravel()

    # Calculate scale_pos_weight to handle Class Imbalance in XGBoost
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_weight = neg_count / pos_count

    print("\n" + "="*50 + "\n🏋️ TRAINING MODELS\n" + "="*50)

    # 2. Train Baseline Model (Decision Tree)
    print("🌲 Training Baseline Model (Decision Tree)...")
    baseline_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    baseline_model.fit(X_train, y_train)

    # 3. Train Improved Model (XGBoost) with class weights
    print("⚡ Training Improved Model (XGBoost)...")
    improved_model = XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        scale_pos_weight=scale_weight, 
        random_state=42,
        eval_metric='logloss'
    )
    improved_model.fit(X_train, y_train)

    # 4. Evaluate models and calculate metrics
    models = {
        "Baseline (Decision Tree)": baseline_model,
        "Improved (XGBoost)": improved_model
    }

    results = {}

    for name, model in models.items():
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1-Score": f1_score(y_test, preds),
            "ROC-AUC": roc_auc_score(y_test, probs)
        }

    # 5. Print the comparison table in the Terminal
    print("\n" + "="*50 + "\n📊 EXPERIMENT COMPARISON LOG\n" + "="*50)
    print(f"{'Metric':<15} | {'Baseline (Tree)':<15} | {'Improved (XGBoost)':<15}")
    print("-" * 55)
    for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
        base_val = results["Baseline (Decision Tree)"][metric]
        imp_val = results["Improved (XGBoost)"][metric]
        print(f"{metric:<15} | {base_val:<15.4f} | {imp_val:<15.4f}")
    print("="*50)

    # 6. Save the final Improved Model as an artifact for inference
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        
    model_path = f"{MODELS_DIR}/churn_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(improved_model, f)
        
    print(f"\n🏆 Final Improved Model saved successfully to: '{model_path}'")

if __name__ == "__main__":
    train_and_evaluate()