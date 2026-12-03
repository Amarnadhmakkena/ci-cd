import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])

def load_data(csv_path: str = 'set3_bank_marketing.csv') -> pd.DataFrame:
    return pd.read_csv(csv_path).drop_duplicates().copy()

def preprocess_data(df: pd.DataFrame, target_col: str = 'subscribed'):
    df = df.dropna(subset=[target_col]).copy()
    y = df[target_col].astype(str).str.strip().str.lower().map({'yes': 1, 'no': 0})
    X = df.drop(columns=[target_col])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test, build_preprocessor(X_train)

def train_model(X_train: pd.DataFrame, y_train: pd.Series, preprocessor) -> Pipeline:
    model = Pipeline([('preprocessor', preprocessor), ('classifier', RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=5, class_weight='balanced', random_state=42, n_jobs=-1))])
    return model.fit(X_train, y_train)

def evaluate_and_save(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, out_path: str = 'artifacts/best_model.joblib') -> dict:
    preds = model.predict(X_test)
    metrics = {'accuracy': float(accuracy_score(y_test, preds)), 'precision': float(precision_score(y_test, preds, zero_division=0)), 'recall': float(recall_score(y_test, preds, zero_division=0)), 'f1_score': float(f1_score(y_test, preds, zero_division=0))}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(model, out_path)
    return metrics

def run_pipeline(csv_path: str = 'set3_bank_marketing.csv') -> dict:
    df = load_data(csv_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    model = train_model(X_train, y_train, preprocessor)
    return evaluate_and_save(model, X_test, y_test)

if __name__ == '__main__':
    print(run_pipeline())
