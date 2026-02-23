import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
RANDOM_STATE = 42
TEST_SIZE = 0.20

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def get_dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "n_classes": df[TARGET_COLUMN].nunique(),
        "classes": sorted(df[TARGET_COLUMN].unique().tolist()),
        "missing": df[FEATURE_COLUMNS].isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df[FEATURE_COLUMNS].describe().round(3),
        "class_counts": df[TARGET_COLUMN].value_counts().to_dict(),
    }

def preprocess(df: pd.DataFrame):
    log = []
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    log.append(f"[OK] Duplicate rows removed: {removed}")

    for col in FEATURE_COLUMNS:
        if col in df.columns:
            n_missing = df[col].isnull().sum()
            if n_missing > 0:
                df[col].fillna(df[col].median(), inplace=True)
                log.append(f"[*] Imputed '{col}' ({n_missing} missing)")
    
    if sum(df[FEATURE_COLUMNS].isnull().sum()) == 0:
        log.append("[OK] No missing values detected")

    clip_ranges = {
        "N": (0, 140), "P": (5, 145), "K": (5, 205),
        "temperature": (8, 44), "humidity": (14, 100),
        "ph": (3.5, 9.5), "rainfall": (20, 300),
    }
    for col, (lo, hi) in clip_ranges.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    log.append("[OK] Feature values clipped to valid ranges")

    le = LabelEncoder()
    df["crop_encoded"] = le.fit_transform(df[TARGET_COLUMN])
    log.append(f"[OK] Target encoded -> {len(le.classes_)} crop classes")

    X = df[FEATURE_COLUMNS].copy()
    y = df["crop_encoded"].values

    return X, y, le, df, log

def split_and_scale(X: pd.DataFrame, y: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    split_info = {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_pct": TEST_SIZE * 100,
    }
    return X_train_s, X_test_s, y_train, y_test, scaler, split_info
