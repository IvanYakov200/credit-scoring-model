"""Загрузка доверенного локального артефакта и прогноз."""

import joblib
import pandas as pd

from src.schema import FEATURES, MODEL_PATH


def load_model(path=MODEL_PATH):
    model = joblib.load(path)
    if list(model.classes_) != [0, 1] or set(model.feature_names_in_) != set(FEATURES):
        raise ValueError("Несовместимая модель или набор признаков")
    return model


def predict_one(model, record: dict) -> dict:
    frame = pd.DataFrame([record])
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "default_probability": probability,
        "default_prediction": int(probability > 0.5),
    }
