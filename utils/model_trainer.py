from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

def tune_random_forest(X_train, y_train):
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_params_, grid_search.best_score_

def train_random_forest(X_train, y_train, params):
    model = RandomForestClassifier(**params, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    model.fit(X_train, y_train)
    return model, cv_scores

def evaluate_model(model, X_test, y_test, le):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1': f1_score(y_test, y_pred, average='weighted'),
        'cm': cm,
        'report': report,
        'classes': le.classes_,
    }

def train_comparison_models(X_train, y_train, X_test, y_test):
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=20),
        'K-Nearest Neighbours': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    }
    
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred) * 100,
            'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100,
            'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100,
            'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100,
            'CV Mean': cv_scores.mean() * 100,
            'CV Std': cv_scores.std() * 100,
        })
    
    return results
