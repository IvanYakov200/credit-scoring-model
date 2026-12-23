"""Единая схема CSV, преобразований признаков и API."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/UCI_Credit_Card.csv"
PROCESSED = ROOT / "data/processed"
MODEL_PATH = ROOT / "models/credit_default_model.joblib"
TARGET = "default.payment.next.month"

STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *STATUS,
    *BILLS,
    *PAYMENTS,
]
COLUMNS = ["ID", *FEATURES, TARGET]
