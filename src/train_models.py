import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import joblib


def load_data(path):
    # tries common header offset for this dataset
    try:
        df = pd.read_excel(path, header=1)
    except Exception:
        df = pd.read_excel(path)
    return df


def preprocess(df):
    df = df.copy()
    # Drop ID column if present
    for col in ["ID", "Id", "id"]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    # Rename target if needed
    target_candidates = [c for c in df.columns if 'default' in c.lower()]
    if target_candidates:
        target = target_candidates[0]
        df.rename(columns={target: 'default'}, inplace=True)
    # Ensure binary target 0/1
    df['default'] = df['default'].astype(int)
    # Fill missing numeric values with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        df[c].fillna(df[c].median(), inplace=True)
    # Convert categorical-like columns to category dtype
    for c in ['SEX', 'EDUCATION', 'MARRIAGE']:
        if c in df.columns:
            df[c] = df[c].astype('category')
    return df


def split_scale(df, test_size=0.25, random_state=42):
    X = df.drop(columns=['default'])
    y = df['default']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # Scale numeric cols
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train, X_test, y_train, y_test, scaler


def train_and_evaluate(X_train, X_test, y_train, y_test, out_dir='models'):
    os.makedirs(out_dir, exist_ok=True)
    models = {
        'logistic': LogisticRegression(max_iter=1000),
        'decision_tree': DecisionTreeClassifier(random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob)
        }
        results[name] = metrics
        # save model
        joblib.dump(model, os.path.join(out_dir, f'{name}.joblib'))
    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train baseline models for credit card default prediction')
    parser.add_argument('--data', type=str, default='default of credit card clients.xls', help='Path to dataset (xls)')
    parser.add_argument('--out', type=str, default='models', help='Output models directory')
    args = parser.parse_args()

    print('Loading data from', args.data)
    df = load_data(args.data)
    print('Initial shape:', df.shape)
    df = preprocess(df)
    X_train, X_test, y_train, y_test, scaler = split_scale(df)
    print('Training models...')
    results = train_and_evaluate(X_train, X_test, y_train, y_test, out_dir=args.out)
    print('Results:')
    for k, v in results.items():
        print(k, v)
    joblib.dump(scaler, os.path.join(args.out, 'scaler.joblib'))
    print('Models and scaler saved to', args.out)
