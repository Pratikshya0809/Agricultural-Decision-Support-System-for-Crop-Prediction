"""
utils/predictor.py
==================
Crop prediction and rule-based fertilizer recommendation engine.

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ── Fertilizer thresholds (kg/ha) ────────────────────────────
N_THRESHOLD = 40   # below → apply Urea
P_THRESHOLD = 30   # below → apply DAP
K_THRESHOLD = 20   # below → apply MOP


# ─────────────────────────────────────────────────────────────
def predict_crop(
    model  : RandomForestClassifier,
    scaler : StandardScaler,
    le     : LabelEncoder,
    N: float, P: float, K: float,
    temperature: float, humidity: float,
    ph: float, rainfall: float,
) -> dict:
    """
    Predict the most suitable crop for given soil and climate inputs.

    Parameters
    ----------
    model, scaler, le   : trained pipeline objects
    N, P, K             : soil nutrient levels (kg/ha)
    temperature         : ambient temperature (°C)
    humidity            : relative humidity (%)
    ph                  : soil pH
    rainfall            : annual rainfall (mm)

    Returns
    -------
    dict with keys:
        crop        – predicted crop name (str)
        confidence  – prediction probability for top crop (float)
        top3        – list of (crop_name, probability) tuples
        all_probs   – dict {crop_name: probability} for all classes
        fertilizers – list of fertilizer recommendation dicts
    """
    input_vec    = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_vec)

    pred_enc  = model.predict(input_scaled)[0]
    proba_vec = model.predict_proba(input_scaled)[0]

    # Top-3 crops
    top3_idx = np.argsort(proba_vec)[::-1][:3]
    top3     = [(le.inverse_transform([i])[0], float(proba_vec[i])) for i in top3_idx]

    # All crop probabilities (for bar chart)
    all_probs = {le.inverse_transform([i])[0]: float(proba_vec[i])
                 for i in range(len(proba_vec))}

    return {
        "crop"       : le.inverse_transform([pred_enc])[0],
        "confidence" : float(proba_vec[pred_enc]),
        "top3"       : top3,
        "all_probs"  : all_probs,
        "fertilizers": recommend_fertilizer(N, P, K),
    }


# ─────────────────────────────────────────────────────────────
def recommend_fertilizer(N: float, P: float, K: float) -> list:
    """
    Rule-based fertilizer recommendation engine.

    Decision Rules
    --------------
    IF   N < 40  THEN apply Urea        (46 % N)
    IF   P < 30  THEN apply DAP         (18 % N, 46 % P₂O₅)
    IF   K < 20  THEN apply MOP         (60 % K₂O)
    ELSE              no fertilizer needed

    Parameters
    ----------
    N, P, K : measured soil nutrient levels (kg/ha)

    Returns
    -------
    list[dict]  Each dict: fertilizer, nutrient, current, threshold, reason, status
    """
    recs = []

    if N < N_THRESHOLD:
        recs.append({
            "fertilizer": "Urea",
            "nutrient"  : "Nitrogen (N)",
            "current"   : round(N, 2),
            "threshold" : N_THRESHOLD,
            "deficit"   : round(N_THRESHOLD - N, 2),
            "reason"    : (
                "Urea (CO(NH₂)₂) contains 46% elemental Nitrogen. It is the most "
                "cost-effective and widely used nitrogenous fertilizer. Apply as "
                "basal dose or top-dressing, at 100–150 kg/ha depending on crop stage."
            ),
            "status": "deficient",
        })

    if P < P_THRESHOLD:
        recs.append({
            "fertilizer": "DAP — Diammonium Phosphate",
            "nutrient"  : "Phosphorus (P)",
            "current"   : round(P, 2),
            "threshold" : P_THRESHOLD,
            "deficit"   : round(P_THRESHOLD - P, 2),
            "reason"    : (
                "DAP ((NH₄)₂HPO₄) provides 18% Nitrogen and 46% P₂O₅. It is the "
                "most widely used phosphate fertilizer globally. Apply during land "
                "preparation at 100–125 kg/ha as a basal application."
            ),
            "status": "deficient",
        })

    if K < K_THRESHOLD:
        recs.append({
            "fertilizer": "MOP — Muriate of Potash",
            "nutrient"  : "Potassium (K)",
            "current"   : round(K, 2),
            "threshold" : K_THRESHOLD,
            "deficit"   : round(K_THRESHOLD - K, 2),
            "reason"    : (
                "MOP (KCl) contains 60% K₂O. Potassium improves drought resistance, "
                "disease tolerance, and overall crop quality. Apply at 50–100 kg/ha "
                "as basal or split application."
            ),
            "status": "deficient",
        })

    if not recs:
        recs.append({
            "fertilizer": "No fertilizer required",
            "nutrient"  : "N, P, K",
            "current"   : None,
            "threshold" : None,
            "deficit"   : 0,
            "reason"    : (
                "All primary soil nutrient levels (N, P, K) are within healthy "
                "agronomic thresholds. Maintain current soil management practices "
                "and monitor with periodic soil testing."
            ),
            "status": "adequate",
        })

    return recs
