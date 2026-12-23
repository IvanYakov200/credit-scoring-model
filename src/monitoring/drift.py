"""Имитация запросов к локальному API и PSI по квантилям Train."""

import argparse
import json

import numpy as np
import pandas as pd
import requests

from src.models.predict import load_model
from src.schema import FEATURES, PROCESSED, ROOT


def psi(reference, current, bins=10):
    """Границы определяет только эталон. Крайние корзины открыты."""
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    for array in (ref, cur):
        if array.ndim != 1 or not array.size or not np.isfinite(array).all():
            raise ValueError("Ожидается непустой одномерный ряд конечных чисел")
    if bins < 2:
        raise ValueError("Необходимо минимум две корзины")
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if np.ptp(ref) == 0:
        cuts = [ref[0], np.nextafter(ref[0], np.inf)]
    edges = np.r_[-np.inf, cuts, np.inf]

    def distribution(values):
        freq = np.histogram(values, bins=edges)[0] / len(values)
        smooth = np.maximum(freq, 1e-6)
        return smooth / smooth.sum()

    p, q = distribution(ref), distribution(cur)
    return float(np.sum((q - p) * np.log(q / p)))


def simulate(url, size, seed):
    train = pd.read_csv(PROCESSED / "train.csv")[FEATURES]
    test = pd.read_csv(PROCESSED / "test.csv")[FEATURES]
    if not 1 <= size <= len(test):
        raise ValueError(f"Допустимый размер выборки от 1 до {len(test)}")
    sample = test.sample(n=size, random_state=seed)
    model = load_model()
    scores = []
    with requests.Session() as session:
        for record in sample.to_dict("records"):
            response = session.post(
                f"{url.rstrip('/')}/predict", json=record, timeout=10
            )
            response.raise_for_status()
            pred = response.json()
            score = pred["default_probability"]
            if not 0 <= score <= 1 or pred["default_prediction"] != int(score > 0.5):
                raise ValueError("Некорректный ответ API")
            scores.append(score)
    if not np.allclose(scores, model.predict_proba(sample)[:, 1], atol=1e-7, rtol=0):
        raise ValueError("Версии модели в API и локальном файле отличаются")
    return {
        "reference_rows": len(train),
        "sample_rows": size,
        "seed": seed,
        "psi_probability": psi(model.predict_proba(train)[:, 1], scores),
        "psi_limit": psi(train["LIMIT_BAL"], sample["LIMIT_BAL"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = simulate(args.url, args.size, args.seed)
    output = ROOT / "reports" / "drift.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
