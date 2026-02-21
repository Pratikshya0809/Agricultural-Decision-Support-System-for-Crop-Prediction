"""
utils/preprocessing.py
=======================
Data loading, cleaning, and preprocessing utilities.

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ── Constants ────────────────────────────────────────────────
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN   = "label"
RANDOM_STATE    = 42
TEST_SIZE       = 0.20


# ─────────────────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """
    Load crop recommendation dataset from a CSV file.

    Parameters
    ----------
    path : str   Path to the CSV file.

    Returns
    -------
    pd.DataFrame  Raw dataframe.
    """
    df = pd.read_csv(path)
    return df


# ─────────────────────────────────────────────────────────────
def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Return a summary dictionary for the dataset overview panel.
    Includes shape, dtypes, missing values, and class counts.
    """
    return {
        "shape"       : df.shape,
        "n_classes"   : df[TARGET_COLUMN].nunique(),
        "classes"     : sorted(df[TARGET_COLUMN].unique().tolist()),
        "missing"     : df[FEATURE_COLUMNS].isnull().sum().to_dict(),
        "duplicates"  : int(df.duplicated().sum()),
        "describe"    : df[FEATURE_COLUMNS].describe().round(3),
        "class_counts": df[TARGET_COLUMN].value_counts().to_dict(),
    }


# ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. Drop duplicate rows.
    2. Impute missing numeric values with column median.
    3. Clip feature values to valid agronomic ranges.
    4. Label-encode the target variable.
    5. Separate features X from encoded target y.

    Returns
    -------
    X   : pd.DataFrame      Feature matrix (unscaled).
    y   : np.ndarray        Encoded target vector.
    le  : LabelEncoder      Fitted encoder for inverse-transform.
    df  : pd.DataFrame      Cleaned dataframe (with encoded column).
    log : list[str]         Preprocessing log messages.
    """
    log = []

    # Step 1 – Remove duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    log.append(f"✅ Duplicate rows removed   : {removed}")

    # Step 2 – Median imputation for missing values
    total_missing = 0
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            n_missing = df[col].isnull().sum()
            if n_missing > 0:
                df[col].fillna(df[col].median(), inplace=True)
                log.append(f"🔧 Imputed '{col}' ({n_missing} missing) → median")
                total_missing += n_missing
    if total_missing == 0:
        log.append("✅ No missing values detected")

    # Step 3 – Range clipping (agronomic sanity check)
    clip_ranges = {
        "N"          : (0, 140),
        "P"          : (5, 145),
        "K"          : (5, 205),
        "temperature": (8, 44),
        "humidity"   : (14, 100),
        "ph"         : (3.5, 9.5),
        "rainfall"   : (20, 300),
    }
    for col, (lo, hi) in clip_ranges.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    log.append("✅ Feature values clipped to valid agronomic ranges")

    # Step 4 – Label encode target
    le = LabelEncoder()
    df["crop_encoded"] = le.fit_transform(df[TARGET_COLUMN])
    log.append(f"✅ Target encoded → {len(le.classes_)} crop classes")

    X = df[FEATURE_COLUMNS].copy()
    y = df["crop_encoded"].values

    return X, y, le, df, log


# ─────────────────────────────────────────────────────────────
def split_and_scale(X: pd.DataFrame, y: np.ndarray):
    """
    Stratified 80/20 train-test split + StandardScaler normalisation.

    Note: Random Forest is scale-invariant. Scaling is included for
    reproducibility and to enable fair comparison with other models.

    Returns
    -------
    X_train_s, X_test_s : np.ndarray   Scaled feature arrays.
    y_train, y_test     : np.ndarray   Target arrays.
    scaler              : StandardScaler  Fitted scaler.
    split_info          : dict           Train/test sizes.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    split_info = {
        "train_size": len(X_train),
        "test_size" : len(X_test),
        "test_pct"  : TEST_SIZE * 100,
    }
    return X_train_s, X_test_s, y_train, y_test, scaler, split_info
