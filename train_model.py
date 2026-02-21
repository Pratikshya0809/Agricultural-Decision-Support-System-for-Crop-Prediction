"""
train_model.py
==============
Standalone CLI training script.
Run this to train and save the model without the Streamlit UI.

Usage:
    python train_model.py
    python train_model.py --no-tune
    python train_model.py --data path/to/custom.csv

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import os
import sys
import pickle
import argparse
import numpy as np

from utils import (
    load_dataset, preprocess, split_and_scale, get_dataset_summary,
    tune_random_forest, train_random_forest, evaluate_model,
    train_comparison_models,
)

DEFAULT_DATA = os.path.join("data", "crop_recommendation.csv")
MODEL_DIR    = "models"


def parse_args():
    p = argparse.ArgumentParser(description="AgriSense – Train Crop Prediction Model")
    p.add_argument("--data",    default=DEFAULT_DATA, help="Path to CSV dataset")
    p.add_argument("--no-tune", action="store_true",   help="Skip GridSearchCV tuning")
    p.add_argument("--no-compare", action="store_true", help="Skip model comparison")
    return p.parse_args()


def banner(msg: str):
    print(f"\n{'='*58}")
    print(f"  {msg}")
    print('='*58)


def main():
    args = parse_args()

    banner("AgriSense – Agricultural Crop Prediction AI")
    print(f"  Module  : STW5000CEM | Softwarica × Coventry University")
    print(f"  Dataset : {args.data}")

    # ── 1. Load ────────────────────────────────────────────────
    banner("Step 1/6 – Loading Dataset")
    df = load_dataset(args.data)
    sm = get_dataset_summary(df)
    print(f"  Rows    : {sm['shape'][0]}")
    print(f"  Columns : {sm['shape'][1]}")
    print(f"  Crops   : {sm['n_classes']}  → {', '.join(sm['classes'])}")
    print(f"  Missing : {sum(sm['missing'].values())} values total")

    # ── 2. Preprocess ──────────────────────────────────────────
    banner("Step 2/6 – Preprocessing")
    X, y, le, df_clean, prep_log = preprocess(df.copy())
    for step in prep_log:
        print(f"  {step}")

    # ── 3. Split & Scale ───────────────────────────────────────
    banner("Step 3/6 – Train/Test Split & Scaling")
    X_tr, X_te, y_tr, y_te, scaler, si = split_and_scale(X, y)
    print(f"  Train : {si['train_size']} samples")
    print(f"  Test  : {si['test_size']} samples")
    print(f"  Ratio : {100-si['test_pct']:.0f}% / {si['test_pct']:.0f}%")

    # ── 4. Hyperparameter Tuning ───────────────────────────────
    banner("Step 4/6 – Hyperparameter Tuning")
    if not args.no_tune:
        print("  Running GridSearchCV (5-fold) …")
        best_params, best_cv = tune_random_forest(X_tr, y_tr)
        print(f"  Best params  : {best_params}")
        print(f"  Best CV acc  : {best_cv*100:.2f}%")
    else:
        best_params = {"n_estimators": 100, "max_depth": None, "min_samples_split": 2}
        print(f"  Tuning skipped. Using defaults: {best_params}")

    # ── 5. Train ───────────────────────────────────────────────
    banner("Step 5/6 – Training Random Forest")
    model, cv_scores = train_random_forest(X_tr, y_tr, best_params)
    print(f"  CV Accuracy : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"  Per-fold    : {[f'{s*100:.2f}%' for s in cv_scores]}")

    # ── 6. Evaluate ────────────────────────────────────────────
    banner("Step 6/6 – Evaluation on Test Set")
    er = evaluate_model(model, X_te, y_te, le)
    print(f"  Accuracy  : {er['accuracy']*100:.4f}%")
    print(f"  Precision : {er['precision']*100:.4f}%")
    print(f"  Recall    : {er['recall']*100:.4f}%")
    print(f"  F1-Score  : {er['f1']*100:.4f}%")
    print(f"\n  Per-class report:\n{er['report']}")

    # ── Optional comparison ────────────────────────────────────
    if not args.no_compare:
        banner("Bonus – Model Comparison (RF vs DT vs KNN)")
        comp = train_comparison_models(X_tr, y_tr, X_te, y_te)
        header = f"  {'Model':<25} {'Accuracy':>9} {'F1':>9} {'CV Mean':>9}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for r in comp:
            print(f"  {r['Model']:<25} {r['Accuracy']:>8.2f}% {r['F1-Score']:>8.2f}% {r['CV Mean']:>8.2f}%")

    # ── Save model ─────────────────────────────────────────────
    banner("Saving Trained Artefacts")
    os.makedirs(MODEL_DIR, exist_ok=True)
    artefacts = {
        "model" : model,
        "scaler": scaler,
        "le"    : le,
        "params": best_params,
        "cv"    : cv_scores,
        "eval"  : er,
    }
    save_path = os.path.join(MODEL_DIR, "agrisense_rf_model.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(artefacts, f)
    print(f"  ✅ Artefacts saved → {save_path}")
    print(f"\n  Training complete! 🌾\n")


if __name__ == "__main__":
    main()
