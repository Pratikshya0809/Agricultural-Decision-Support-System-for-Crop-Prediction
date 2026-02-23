# AGRISENSE: COMPLETE CODE SNIPPETS FOR DOCUMENTATION
# Agricultural Decision Support System for Crop Prediction

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv('data/crop_recommendation.csv')
print(f"Dataset shape: {data.shape}")
print(f"Crops: {data['label'].nunique()}")

# Separate features and target
X = data.drop('label', axis=1)
y = data['label']

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encode target variable
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Further split training into train-validation (80-20)
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"Training set: {X_train_final.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ============================================================================
# 2. HYPERPARAMETER TUNING WITH GRIDSEARCHCV
# ============================================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

# GridSearchCV
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Fit GridSearchCV
grid_search.fit(X_train_final, y_train_final)

# Best parameters
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")

# Get best model
best_model = grid_search.best_estimator_

# ============================================================================
# 3. MODEL TRAINING AND EVALUATION
# ============================================================================

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score

# Train final model
best_model.fit(X_train_final, y_train_final)

# Predictions
y_val_pred = best_model.predict(X_val)
y_test_pred = best_model.predict(X_test)

# Validation metrics
val_accuracy = accuracy_score(y_val, y_val_pred)
print(f"Validation Accuracy: {val_accuracy:.4f}")

# Test metrics
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, average='weighted')
test_recall = recall_score(y_test, y_test_pred, average='weighted')
test_f1 = f1_score(y_test, y_test_pred, average='weighted')

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1-Score: {test_f1:.4f}")

# Cross-validation scores
cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_split=5, random_state=42),
    X_train_final, y_train_final, cv=5, scoring='accuracy'
)

print(f"5-Fold CV Mean: {cv_scores.mean():.4f}")
print(f"5-Fold CV Std: {cv_scores.std():.4f}")

# Classification report
print(classification_report(y_test, y_test_pred, target_names=le.classes_))

# ============================================================================
# 4. FEATURE IMPORTANCE ANALYSIS
# ============================================================================

# Feature importance
feature_names = ['N', 'P', 'K', 'Temperature', 'Humidity', 'pH', 'Rainfall']
feature_importance = best_model.feature_importances_

# Sort by importance
indices = np.argsort(feature_importance)[::-1]

print("Feature Importance Ranking:")
for i, idx in enumerate(indices, 1):
    print(f"{i}. {feature_names[idx]}: {feature_importance[idx]:.4f}")

# ============================================================================
# 5. CROP PREDICTION FOR NEW FARM
# ============================================================================

# New farm data
new_farm = np.array([[60, 50, 40, 25, 75, 6.5, 100]])
new_farm_scaled = scaler.transform(new_farm)

# Prediction
predicted_crop_idx = best_model.predict(new_farm_scaled)[0]
predicted_crop = le.classes_[predicted_crop_idx]

# Confidence scores
probabilities = best_model.predict_proba(new_farm_scaled)[0]
top_3_indices = np.argsort(probabilities)[::-1][:3]

print(f"Predicted Crop: {predicted_crop}")
print(f"Confidence: {probabilities[predicted_crop_idx]:.2%}")
print("\nTop-3 Alternatives:")
for i, idx in enumerate(top_3_indices, 1):
    print(f"{i}. {le.classes_[idx]}: {probabilities[idx]:.2%}")

# ============================================================================
# 6. RULE-BASED FERTILIZER RECOMMENDATION
# ============================================================================

def recommend_fertilizer(N, P, K):
    """Rule-based fertilizer recommendation engine"""
    recommendations = []
    
    # Nitrogen deficiency
    if N < 40:
        deficiency = 40 - N
        application = 100 + (deficiency / 40) * 50
        recommendations.append({
            'fertilizer': 'Urea',
            'active_ingredient': '46% Nitrogen',
            'application_rate': f"{application:.0f} kg/ha",
            'method': 'Basal or top-dress'
        })
    
    # Phosphorus deficiency
    if P < 30:
        deficiency = 30 - P
        application = 100 + (deficiency / 30) * 25
        recommendations.append({
            'fertilizer': 'DAP',
            'active_ingredient': '18% N + 46% P₂O₅',
            'application_rate': f"{application:.0f} kg/ha",
            'method': 'Basal application'
        })
    
    # Potassium deficiency
    if K < 20:
        deficiency = 20 - K
        application = 50 + (deficiency / 20) * 50
        recommendations.append({
            'fertilizer': 'MOP',
            'active_ingredient': '60% K₂O',
            'application_rate': f"{application:.0f} kg/ha",
            'method': 'Basal or split application'
        })
    
    # All nutrients adequate
    if not recommendations:
        recommendations.append({
            'fertilizer': 'None',
            'recommendation': 'All nutrients adequate',
            'action': 'Maintain current practices'
        })
    
    return recommendations

# Example usage
fertilizer_recs = recommend_fertilizer(N=60, P=50, K=40)
for rec in fertilizer_recs:
    print(rec)

# ============================================================================
# 7. SAVE AND LOAD MODEL
# ============================================================================

import pickle

# Save model
model_path = 'models/agrisense_rf_model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)

# Save scaler
scaler_path = 'models/scaler.pkl'
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

# Save label encoder
encoder_path = 'models/label_encoder.pkl'
with open(encoder_path, 'wb') as f:
    pickle.dump(le, f)

print(f"Model saved to {model_path}")

# Load model
with open(model_path, 'rb') as f:
    loaded_model = pickle.load(f)

print("Model loaded successfully")

# ============================================================================
# 8. COMPLETE PREDICTION PIPELINE
# ============================================================================

def predict_crop_and_fertilizer(N, P, K, temperature, humidity, ph, rainfall):
    """Complete prediction pipeline"""
    
    # Prepare input
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)
    
    # Predict crop
    predicted_idx = best_model.predict(input_scaled)[0]
    predicted_crop = le.classes_[predicted_idx]
    
    # Get confidence
    probabilities = best_model.predict_proba(input_scaled)[0]
    confidence = probabilities[predicted_idx]
    
    # Get top-3
    top_3_indices = np.argsort(probabilities)[::-1][:3]
    top_3_crops = [(le.classes_[idx], probabilities[idx]) for idx in top_3_indices]
    
    # Get fertilizer recommendations
    fertilizer_recs = recommend_fertilizer(N, P, K)
    
    # Return results
    return {
        'predicted_crop': predicted_crop,
        'confidence': confidence,
        'top_3_alternatives': top_3_crops,
        'fertilizer_recommendations': fertilizer_recs
    }

# Example usage
result = predict_crop_and_fertilizer(
    N=60, P=50, K=40, 
    temperature=25, humidity=75, 
    ph=6.5, rainfall=100
)

print(f"Predicted Crop: {result['predicted_crop']}")
print(f"Confidence: {result['confidence']:.2%}")
print("\nTop-3 Alternatives:")
for crop, prob in result['top_3_alternatives']:
    print(f"  {crop}: {prob:.2%}")
print("\nFertilizer Recommendations:")
for rec in result['fertilizer_recommendations']:
    print(f"  {rec}")

# ============================================================================
# 9. MODEL COMPARISON
# ============================================================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Train alternative models
dt_model = DecisionTreeClassifier(random_state=42, max_depth=20)
dt_model.fit(X_train_final, y_train_final)
dt_accuracy = dt_model.score(X_test, y_test)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_final, y_train_final)
lr_accuracy = lr_model.score(X_test, y_test)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_final, y_train_final)
knn_accuracy = knn_model.score(X_test, y_test)

# Compare
print("Algorithm Comparison:")
print(f"Random Forest: {test_accuracy:.4f}")
print(f"Decision Tree: {dt_accuracy:.4f}")
print(f"Logistic Regression: {lr_accuracy:.4f}")
print(f"K-Nearest Neighbors: {knn_accuracy:.4f}")

# ============================================================================
# END OF CODE SNIPPETS
# ============================================================================
