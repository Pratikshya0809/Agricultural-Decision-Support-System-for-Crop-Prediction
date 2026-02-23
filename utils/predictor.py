import numpy as np

def predict_crop(model, scaler, le, N, P, K, temperature, humidity, ph, rainfall):
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)
    
    predicted_idx = model.predict(input_scaled)[0]
    predicted_crop = le.classes_[predicted_idx]
    
    probabilities = model.predict_proba(input_scaled)[0]
    confidence = probabilities[predicted_idx]
    
    top_3_indices = np.argsort(probabilities)[::-1][:3]
    top_3_crops = [(le.classes_[idx], probabilities[idx]) for idx in top_3_indices]
    
    all_probs = {le.classes_[i]: probabilities[i] for i in range(len(le.classes_))}
    
    return {
        'crop': predicted_crop,
        'confidence': confidence,
        'top3': top_3_crops,
        'all_probs': all_probs,
        'fertilizers': recommend_fertilizer(N, P, K),
    }

def recommend_fertilizer(N, P, K):
    recommendations = []
    
    if N < 40:
        recommendations.append({
            'fertilizer': 'Urea',
            'nutrient': 'N',
            'current': N,
            'threshold': 40,
            'deficit': 40 - N,
            'status': 'deficient',
            'reason': 'Apply 100-150 kg/ha Urea (46% N) as basal or top-dress',
        })
    
    if P < 30:
        recommendations.append({
            'fertilizer': 'DAP',
            'nutrient': 'P',
            'current': P,
            'threshold': 30,
            'deficit': 30 - P,
            'status': 'deficient',
            'reason': 'Apply 100-125 kg/ha DAP (18% N + 46% P2O5) as basal',
        })
    
    if K < 20:
        recommendations.append({
            'fertilizer': 'MOP',
            'nutrient': 'K',
            'current': K,
            'threshold': 20,
            'deficit': 20 - K,
            'status': 'deficient',
            'reason': 'Apply 50-100 kg/ha MOP (60% K2O) as basal or split',
        })
    
    if not recommendations:
        recommendations.append({
            'fertilizer': 'None',
            'status': 'adequate',
            'reason': 'All nutrients are adequate. Maintain current practices.',
        })
    
    return recommendations
