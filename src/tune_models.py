import os
import sys
import json
# ensure src dir is on path for local imports
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from train_models import load_data, preprocess, split_scale
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score


def tune_models(data_path='default of credit card clients.xls', out_dir='models/tuned'):
    os.makedirs(out_dir, exist_ok=True)
    print('Loading and preprocessing data')
    df = load_data(data_path)
    df = preprocess(df)
    X_train, X_test, y_train, y_test, scaler = split_scale(df)

    results = {}

    # Random Forest tuning
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    print('Tuning Random Forest...')
    gs_rf = GridSearchCV(rf, rf_grid, scoring='roc_auc', cv=3, n_jobs=-1, verbose=1)
    gs_rf.fit(X_train, y_train)
    best_rf = gs_rf.best_estimator_
    print('RF best params:', gs_rf.best_params_, 'best CV AUC:', gs_rf.best_score_)

    # Evaluate on test
    y_prob = best_rf.predict_proba(X_test)[:,1]
    y_pred = best_rf.predict(X_test)
    metrics_rf = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    results['random_forest'] = {'best_params': gs_rf.best_params_, 'cv_score': gs_rf.best_score_, 'test_metrics': metrics_rf}
    joblib.dump(best_rf, os.path.join(out_dir, 'random_forest_best.joblib'))

    # Gradient Boosting tuning
    gb = GradientBoostingClassifier(random_state=42)
    gb_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    print('Tuning Gradient Boosting...')
    gs_gb = GridSearchCV(gb, gb_grid, scoring='roc_auc', cv=3, n_jobs=-1, verbose=1)
    gs_gb.fit(X_train, y_train)
    best_gb = gs_gb.best_estimator_
    print('GB best params:', gs_gb.best_params_, 'best CV AUC:', gs_gb.best_score_)

    y_prob = best_gb.predict_proba(X_test)[:,1]
    y_pred = best_gb.predict(X_test)
    metrics_gb = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    results['gradient_boosting'] = {'best_params': gs_gb.best_params_, 'cv_score': gs_gb.best_score_, 'test_metrics': metrics_gb}
    joblib.dump(best_gb, os.path.join(out_dir, 'gradient_boosting_best.joblib'))

    # save scaler too
    joblib.dump(scaler, os.path.join(out_dir, 'scaler.joblib'))

    # write summary
    with open(os.path.join(out_dir, 'tuning_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('Tuning completed. Results saved to', out_dir)
    return results


if __name__ == '__main__':
    res = tune_models()
    print(res)
