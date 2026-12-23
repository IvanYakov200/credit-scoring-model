import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.download_data import DATA_PATH, PROJECT_ROOT, TARGET


PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяет данные на тренировочную и тестовую выборки."""

    if df["ID"].isna().any() or not df["ID"].is_unique:
        raise ValueError("ID должен быть заполнен и уникален")

    if set(df[TARGET]) != {0, 1}:
        raise ValueError("Целевая переменная должна содержать классы 0 и 1")

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )

    return train_df, test_df


def save_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Сохраняет подготовленные выборки."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        PROCESSED_DATA_DIR / "train.csv",
        index=False,
    )

    test_df.to_csv(
        PROCESSED_DATA_DIR / "test.csv",
        index=False,
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    train_df, test_df = split_data(df)

    print(f"Original dataset shape: {df.shape}")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")

    print(f"Original default rate: {df[TARGET].mean():.4%}")
    print(f"Train default rate: {train_df[TARGET].mean():.4%}")
    print(f"Test default rate: {test_df[TARGET].mean():.4%}")

    save_datasets(train_df, test_df)

    print("Datasets successfully saved.")


if __name__ == "__main__":
    main()