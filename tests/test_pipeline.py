import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.pipeline import evaluate_and_save, load_data, preprocess_data, train_model

def sample_df(n=120):
    rng = np.random.default_rng(42)
    return pd.DataFrame({"age": rng.integers(18, 75, size=n), "job": rng.choice(["admin.", "technician", "management", None], size=n), "education": rng.choice(["primary", "secondary", "tertiary", None], size=n), "balance": rng.normal(1200, 2500, size=n).round(2), "campaign": rng.integers(1, 10, size=n), "subscribed": rng.choice(["yes", "no"], size=n, p=[0.2, 0.8])})

def test_preprocess(tmp_path):
    csv_path = tmp_path / "sample.csv"
    sample_df().to_csv(csv_path, index=False)
    df = load_data(str(csv_path))
    X_train, X_test, y_train, y_test, prep = preprocess_data(df)
    assert len(X_train) > 0 and len(X_test) > 0
    assert not np.isnan(prep.fit_transform(X_train)).any()

def test_train_and_api(tmp_path, monkeypatch):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "model.joblib"
    sample_df(160).to_csv(csv_path, index=False)
    df = load_data(str(csv_path))
    X_train, X_test, y_train, y_test, prep = preprocess_data(df)
    model = train_model(X_train, y_train, prep)
    metrics = evaluate_and_save(model, X_test, y_test, out_path=str(model_path))
    assert metrics["accuracy"] >= 0.65
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        res = client.post("/predict", json={"age": 39, "job": "technician", "education": "tertiary", "balance": 2450.0, "campaign": 2})
        assert res.status_code == 200
        assert res.json()["subscribed"] in {"yes", "no"}
