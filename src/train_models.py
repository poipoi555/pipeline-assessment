from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import numpy as np


def train_model(X_train, y_train, X_test, y_test, preprocessor):
  models = {
    'logistic_regression': LogisticRegression(class_weight="balanced"),
    'random_forest': RandomForestClassifier(class_weight="balanced", random_state=42),
    'gradient_boosting': GradientBoostingClassifier(random_state=42)
  }

  param_grid = {
     'logistic_regression': {
        "model__C": [0.001, 0.1, 1, 10, 100],
        "model__solver": ["lbfgs"] 
     },
     'random_forest': {
        "model__n_estimators": [100, 200],
        'model__max_features':["sqrt", None],
        "model__max_depth": [10, 20, None],
        "model__min_samples_split": [2, 5]
     },
     'gradient_boosting': {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3, 4]
     }
  }
  
  results = {}

  for name, model in models.items():
    print(f"Evaluating {name}...")
    pipeline = Pipeline([
      ("preprocess", preprocessor),
      ("model", model) 
    ])

    grid_search = GridSearchCV(pipeline, param_grid[name], cv=5, scoring='f1_macro', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    print(f"Best params: {grid_search.best_params_}")
    print(f"Best estimators: {grid_search.best_estimator_}")
    cv_results = grid_search.cv_results_
    for mean_score, params in zip(cv_results['mean_test_score'], cv_results['params']):
        print(mean_score, params)

    best_est_for_model = grid_search.best_estimator_
    predictions = best_est_for_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Test accuracy for {name}: {accuracy:.4f}")

    results[name] = (accuracy, best_est_for_model)

  best_model_name = max(results, key=lambda x: results[x][0])
  best_acc, best_est = results[best_model_name]

  return best_model_name, best_acc, best_est, results
