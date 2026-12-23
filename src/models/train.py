"""Сравнение кандидатов по CV, отдельная проверка победителя и журнал MLflow."""

import hashlib
import json
from pathlib import Path

import cloudpickle
import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import (
    roc_curve,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from src.models.pipeline import make_search
from src.schema import FEATURES, MODEL_PATH, PROCESSED, ROOT, TARGET

matplotlib.use("Agg")
REPORTS = ROOT / "reports"
METRICS = ("roc_auc", "precision", "recall", "f1")
EXPERIMENT = "Credit scoring UCI"


def compute_metrics(y, probability):
    predicted = np.asarray(probability) > 0.5
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "test_roc_auc": float(roc_auc_score(y, probability)),
        "test_precision": float(precision_score(y, predicted, zero_division=0)),
        "test_recall": float(recall_score(y, predicted, zero_division=0)),
        "test_f1": float(f1_score(y, predicted, zero_division=0)),
        "test_brier": float(brier_score_loss(y, probability)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_roc(y, probability, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    fpr, tpr, _ = roc_curve(y, probability)
    auc = roc_auc_score(y, probability)
    ax.plot(fpr, tpr, color="#156776", lw=2.3, label=f"Модель (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#a34c29", label="Случайный прогноз")
    ax.set(
        title="ROC на отложенной выборке",
        xlabel="Доля ложных срабатываний",
        ylabel="Доля найденных дефолтов",
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.16)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def log_candidates(search, common):
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        estimator = clone(search.estimator).set_params(**params)
        clf = estimator["classifier"]
        name = f"{i+1:02d}-{type(clf).__name__}"
        scores = {
            f"cv_{metric}": float(results[f"mean_test_{metric}"][i])
            for metric in METRICS
        }
        scores["cv_auc_std"] = float(results["std_test_roc_auc"][i])
        config = {
            "algorithm": type(clf).__name__,
            "engineered": params["features__engineer"],
            "leaves": getattr(clf, "max_leaf_nodes", None),
        }
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_params({**common, **config})
            mlflow.log_params({f"clf.{k}": str(v) for k, v in clf.get_params().items()})
            mlflow.log_metrics(scores)
            mlflow.set_tag("selected", str(i == search.best_index_))
            mlflow.log_dict(
                {
                    metric: [
                        float(results[f"split{k}_test_{metric}"][i])
                        for k in range(search.n_splits_)
                    ]
                    for metric in METRICS
                },
                "folds.json",
            )
        rows.append(
            {
                "candidate": i + 1,
                **config,
                **scores,
                "selected": i == search.best_index_,
            }
        )
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())
    train_path = PROCESSED / "train.csv"
    train = pd.read_csv(train_path)
    common = {
        "seed": cfg["train"]["seed"],
        "folds": cfg["train"]["folds"],
        "train_rows": len(train),
        "threshold": 0.5,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="selection-and-test"):
        mlflow.log_params(common)
        mlflow.log_artifact(str(ROOT / "params.yaml"))
        search = make_search(**cfg["train"])
        with threadpool_limits(limits=2):
            search.fit(train[FEATURES], train[TARGET])
        table = log_candidates(search, common)
        table.to_csv(REPORTS / "cv_results.csv", index=False, float_format="%.8f")
        print(table.to_string(index=False), flush=True)

        # Критерий выбора зафиксирован. Теперь открываем тестовую выборку.
        best = search.best_estimator_
        test = pd.read_csv(PROCESSED / "test.csv")
        if not set(train["ID"]).isdisjoint(test["ID"]):
            raise ValueError("ID клиентов пересекаются между Train и Test")
        with threadpool_limits(limits=2):
            prob = best.predict_proba(test[FEATURES])[:, 1]
        scores = compute_metrics(test[TARGET], prob)
        scores["best_cv_roc_auc"] = float(search.best_score_)
        metrics_path = ROOT / "metrics.json"
        metrics_path.write_text(json.dumps(scores, indent=2) + "\n")
        save_roc(test[TARGET], prob, REPORTS / "roc.png")
        joblib.dump(best, MODEL_PATH, compress=3)

        mlflow.log_params(
            {
                "candidate": search.best_index_ + 1,
                "algorithm": type(best["classifier"]).__name__,
                "engineered": best["features"].engineer,
                "test_rows": len(test),
            }
        )
        mlflow.log_params(
            {f"clf.{k}": str(v) for k, v in best["classifier"].get_params().items()}
        )
        mlflow.log_metrics(scores)
        for path in [metrics_path, REPORTS / "roc.png", REPORTS / "cv_results.csv"]:
            mlflow.log_artifact(str(path))
        signature = infer_signature(
            train[FEATURES].head(), best.predict(train[FEATURES].head())
        )
        mlflow.sklearn.log_model(
            best,
            name="credit_default",
            signature=signature,
            serialization_format="cloudpickle",
            code_paths=[str(ROOT / "src")],
            pip_requirements=(ROOT / "requirements-api.txt").read_text().splitlines()
            + [f"cloudpickle=={cloudpickle.__version__}"],
        )
        print(metrics_path.read_text())


if __name__ == "__main__":
    main()
