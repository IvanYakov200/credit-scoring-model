from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests


DATA_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATA_PATH = RAW_DATA_DIR / "UCI_Credit_Card.csv"

TARGET = "default.payment.next.month"


def download_data() -> pd.DataFrame:
    """Загружает исходный датасет из UCI."""

    print("Downloading dataset...")

    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as archive:
        excel_file = next(
            name
            for name in archive.namelist()
            if name.lower().endswith(".xls")
        )

        excel_data = archive.read(excel_file)

    df = pd.read_excel(
        BytesIO(excel_data),
        header=1,
        engine="xlrd",
    )

    df.columns = df.columns.str.strip()

    df = df.rename(
        columns={
            "default payment next month": TARGET,
        }
    )

    return df


def save_data(df: pd.DataFrame) -> None:
    """Сохраняет датасет в CSV."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved to {DATA_PATH}")


def main() -> None:
    df = download_data()

    print(f"Dataset shape: {df.shape}")

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    print(f"\nDefault rate: {df[TARGET].mean():.2%}")

    save_data(df)


if __name__ == "__main__":
    main()