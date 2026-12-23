import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import ClientData, create_app
from src.features.build_features import CreditFeatures
from src.models.pipeline import create_pipeline
from src.models.train import compute_metrics
from src.schema import FEATURES, TARGET


def test_features(client_record):
    frame = pd.DataFrame([{**client_record, "EDUCATION": 6, "PAY_0": 2}])
    original = frame.copy()
    row = CreditFeatures().fit_transform(frame).iloc[0]
    assert row["DELAY_COUNT"] == 2
    assert row["HAS_PREVIOUS_DELAY"] == 1
    assert row["MAX_DELAY"] == 2
    assert row["EDUCATION"] == 0
    assert row["BILL_CHANGE"] == 37500
    assert row["UTILIZATION"] == pytest.approx(0.55)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("col", ["ID", TARGET])
def test_prevents_leakage(dataset, col):
    with pytest.raises(ValueError):
        CreditFeatures().fit(dataset[FEATURES + [col]])


def test_metrics():
    result = compute_metrics([0, 1, 1, 0], [0.2, 0.9, 0.4, 0.6])
    assert result["test_roc_auc"] == 0.75
    for metric in ("precision", "recall", "f1"):
        assert result["test_" + metric] == 0.5
    assert all(result[k] == 1 for k in ["tn", "tp", "fp", "fn"])


def test_pipeline_serialization_and_unknown_category(dataset, client_record, tmp_path):
    model = create_pipeline().fit(dataset[FEATURES], dataset[TARGET])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    # В обучающей фикстуре код PAY_0=1 отсутствует.
    frame = pd.DataFrame([client_record])
    p = model.predict_proba(frame)
    assert np.allclose(p, joblib.load(path).predict_proba(frame))
    assert set(ClientData.model_fields) == set(FEATURES)
    with TestClient(create_app(path)) as api:
        assert api.get("/health").status_code == 200
        response = api.post("/predict", json=client_record)
        assert response.status_code == 200
        result = response.json()
        assert result["default_probability"] == pytest.approx(p[0, 1])
        assert result["default_prediction"] == model.predict(frame)[0]
        for change in (
            {"AGE": 150},
            {"ID": 1},
            {TARGET: 1},
            {"PAY_AMT2": -1},
            {"LIMIT_BAL": 0},
            {"AGE": "42"},
        ):
            assert (
                api.post("/predict", json={**client_record, **change}).status_code
                == 422
            )
        assert api.post("/predict", json={}).status_code == 422
