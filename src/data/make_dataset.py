"""Проверка исходной таблицы и единственное разбиение для всех моделей."""

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data.validation import validate_data
from src.schema import DATA_PATH, PROCESSED, ROOT, TARGET


def split_data(df: pd.DataFrame, test_size=0.2, seed=42):
    if df["ID"].isna().any() or not df["ID"].is_unique:
        raise ValueError("ID должен быть заполнен и уникален")
    if set(df[TARGET]) != {0, 1}:
        raise ValueError("Требуются оба класса, 0 и 1")
    return train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df[TARGET]
    )


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]
    df = pd.read_csv(DATA_PATH)
    result = validate_data(df)
    print(f"Успешных проверок GX: {len(result.results)}")
    train, test = split_data(df, **params)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("test", test)]:
        part.to_csv(PROCESSED / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name} | {len(part)} строк | доля дефолтов {part[TARGET].mean():.4%}")


if __name__ == "__main__":
    main()
