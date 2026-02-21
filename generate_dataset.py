"""
generate_dataset.py
===================
Generates a synthetic but agronomically realistic crop recommendation
dataset and saves it to data/crop_recommendation.csv.

Run:    python generate_dataset.py

If you have the original Kaggle dataset, place it directly in the data/
folder — this script is only needed if you don't have it.

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import os
import numpy as np
import pandas as pd

RANDOM_STATE = 42
OUTPUT_PATH  = os.path.join("data", "crop_recommendation.csv")

# ── Crop profiles ─────────────────────────────────────────────
# Each entry: [N_μ, N_σ, P_μ, P_σ, K_μ, K_σ,
#              temp_μ, temp_σ, hum_μ, hum_σ,
#              ph_μ, ph_σ, rain_μ, rain_σ, n_samples]
CROP_PROFILES = {
    "rice"       : [80,15,  45,10,  40,10,  23,2,  82,5,  6.5,0.5, 200,30, 100],
    "wheat"      : [85,15,  55,10,  45,10,  18,3,  65,8,  6.8,0.4,  90,20, 100],
    "maize"      : [78,15,  48,10,  20,8,   22,3,  65,8,  6.2,0.5,  95,20, 100],
    "cotton"     : [120,15, 35,8,   35,8,   25,3,  70,8,  7.0,0.5,  80,20, 100],
    "sugarcane"  : [55,10,  35,8,   50,10,  27,2,  80,5,  6.5,0.4, 110,20, 100],
    "jute"       : [78,12,  46,10,  44,10,  25,2,  80,5,  6.5,0.4, 180,30, 100],
    "coffee"     : [100,15, 28,8,   30,8,   25,2,  58,8,  6.8,0.4, 140,25, 100],
    "coconut"    : [22,8,   16,5,   30,8,   27,2,  90,5,  5.9,0.5, 150,25, 100],
    "papaya"     : [49,10,  59,10,  50,10,  33,3,  90,5,  6.5,0.5, 145,25, 100],
    "orange"     : [20,8,   16,5,   10,5,   22,3,  90,5,  7.0,0.5, 110,20, 100],
    "apple"      : [20,8,   134,15, 200,20, 22,3,  92,5,  5.8,0.5, 112,20, 100],
    "muskmelon"  : [100,15, 18,8,   50,10,  28,3,  92,5,  6.5,0.5,  24,8,  100],
    "watermelon" : [100,15, 18,8,   50,10,  25,3,  85,5,  6.5,0.5,  50,10, 100],
    "grapes"     : [23,8,   132,15, 200,20, 24,3,  81,5,  6.0,0.5,  69,15, 100],
    "mango"      : [20,8,   27,8,   30,8,   31,3,  50,10, 5.7,0.5,  95,20, 100],
    "banana"     : [100,15, 82,12,  50,10,  27,2,  80,5,  5.5,0.5, 105,20, 100],
    "pomegranate": [18,8,   18,8,   40,10,  21,3,  90,5,  6.5,0.5, 107,20, 100],
    "lentil"     : [18,8,   68,12,  19,8,   24,3,  65,8,  6.9,0.4,  46,10, 100],
    "blackgram"  : [40,10,  67,12,  19,8,   29,3,  65,8,  7.0,0.4,  73,15, 100],
    "mungbean"   : [20,8,   47,10,  20,8,   28,3,  85,5,  6.7,0.4,  48,10, 100],
    "mothbeans"  : [21,8,   48,10,  20,8,   28,3,  53,8,  6.8,0.4,  51,10, 100],
    "pigeonpeas" : [20,8,   67,12,  20,8,   27,3,  85,5,  5.8,0.5, 149,25, 100],
    "kidneybeans": [20,8,   67,12,  20,8,   18,3,  22,5,  5.7,0.5, 105,20, 100],
    "chickpea"   : [40,10,  67,12,  79,15,  18,3,  16,5,  7.1,0.4,  80,15, 100],
}

# Valid agronomic ranges for clipping
CLIP_RANGES = {
    "N"          : (0,   140),
    "P"          : (5,   145),
    "K"          : (5,   205),
    "temperature": (8.0, 44.0),
    "humidity"   : (14.0,100.0),
    "ph"         : (3.5, 9.5),
    "rainfall"   : (20.0,300.0),
}


def generate(output_path: str = OUTPUT_PATH, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate the crop recommendation dataset and save to CSV."""
    np.random.seed(seed)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    rows = []
    for crop, p in CROP_PROFILES.items():
        n = p[14]
        vals = {}
        cols = ["N","P","K","temperature","humidity","ph","rainfall"]
        for i, col in enumerate(cols):
            mu, sigma = p[i*2], p[i*2+1]
            lo, hi    = CLIP_RANGES[col]
            arr = np.clip(np.random.normal(mu, sigma, n), lo, hi)
            vals[col] = arr

        for i in range(n):
            rows.append({c: round(vals[c][i], 2) for c in cols} | {"label": crop})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print(f"✅ Dataset generated → {output_path}")
    print(f"   Rows   : {len(df)}")
    print(f"   Crops  : {df['label'].nunique()}")
    print(f"   Sample :\n{df.head(5).to_string(index=False)}")
    return df


if __name__ == "__main__":
    generate()
