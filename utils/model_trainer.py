"""
utils/model_trainer.py
======================
Model training, hyperparameter tuning, and evaluation utilities.

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────
# HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────
def tune_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    """
    Grid-search over Random Forest hyperparameters with 5-fold CV.

    Search space
    ------------
    n_estimators      : [50, 100, 200]
    max_depth         : [None, 10, 20]
    min_samples_split : [2, 5]

    Returns
    -------
    best_params : dict
    best_cv_acc : float
    """
    param_grid = {
        "n_estimators"     : [50, 100, 200],
        "max_depth"        : [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    rf   = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    gs   = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    return gs.best_params_, gs.best_score_


# ─────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────
def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict,
) -> tuple:
    """
    Train a Random Forest Classifier.

    Why Random Forest?
    ------------------
    • Handles 24-class multi-class problems natively.
    • Robust to outliers via bootstrap aggregation (bagging).
    • Provides mean-decrease-in-impurity feature importance.
    • Achieves high accuracy without deep tuning.

    Returns
    -------
    model     : fitted RandomForestClassifier
    cv_scores : np.ndarray  5-fold CV accuracy scores
    """
    model = RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    return model, cv_scores


# ─────────────────────────────────────────────────────────────
# COMPARATIVE MODELS  (for model comparison tab)
# ─────────────────────────────────────────────────────────────
def train_comparison_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test : np.ndarray,
    y_test : np.ndarray,
) -> list[dict]:
    """
    Train Decision Tree and KNN alongside Random Forest for comparison.

    Returns
    -------
    list of dicts with keys: name, accuracy, precision, recall, f1, cv_mean, cv_std
    """
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=20),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        cv     = cross_val_score(m, X_train, y_train, cv=5, scoring="accuracy")
        results.append({
            "Model"    : name,
            "Accuracy" : round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "Recall"   : round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "F1-Score" : round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "CV Mean"  : round(cv.mean() * 100, 2),
            "CV Std"   : round(cv.std() * 100, 2),
        })
    return results


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate_model(
    model,
    X_test : np.ndarray,
    y_test : np.ndarray,
    le     : LabelEncoder,
) -> dict:
    """
    Compute all evaluation metrics on the held-out test set.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1,
                    report (str), cm (np.ndarray),
                    y_pred, y_test, classes
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy"  : accuracy_score(y_test, y_pred),
        "precision" : precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall"    : recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1"        : f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "report"    : classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0),
        "cm"        : confusion_matrix(y_test, y_pred),
        "y_pred"    : y_pred,
        "y_test"    : y_test,
        "classes"   : le.classes_,
    }
