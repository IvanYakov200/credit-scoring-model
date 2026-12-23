import pandas as pd
import pytest

from src.data import make_dataset
from src.data.validation import validate_data
from src.schema import DATA_PATH, TARGET


@pytest.mark.integration
def test_raw_data():
    assert validate_data(pd.read_csv(DATA_PATH)).success


def test_accepts_negative_bill_and_known_codes(dataset):
    dataset.loc[0, ["PAY_2", "EDUCATION", "MARRIAGE"]] = [-2, 6, 0]
    assert validate_data(dataset).success


@pytest.mark.parametrize(
    "column, value, rule",
    [
        ("AGE", 150, "expect_column_values_to_be_between"),
        ("LIMIT_BAL", None, "expect_column_values_to_not_be_null"),
        ("PAY_AMT1", -1, "expect_column_values_to_be_between"),
        ("PAY_6", 10, "expect_column_values_to_be_between"),
        ("ID", 2, "expect_column_values_to_be_unique"),
        (TARGET, 2, "expect_column_distinct_values_to_equal_set"),
    ],
)
def test_rejects_bad_value(dataset, column, value, rule):
    dataset.loc[0, column] = value
    with pytest.raises(ValueError, match=rule):
        validate_data(dataset)


def test_wrong_type(dataset):
    with pytest.raises(ValueError, match="AGE — expect_column_values_to_be_of_type"):
        validate_data(dataset.astype({"AGE": "float64"}))


def test_missing_column(dataset):
    with pytest.raises(ValueError, match="expect_table_columns_to_match_set"):
        validate_data(dataset.drop(columns="PAY_2"))


def test_data_check_blocks_writes(monkeypatch, tmp_path, dataset):
    dataset.loc[0, "AGE"] = 150
    source = tmp_path / "input.csv"
    dataset.to_csv(source, index=False)
    monkeypatch.setattr(make_dataset, "DATA_PATH", source)
    monkeypatch.setattr(make_dataset, "PROCESSED", tmp_path / "processed")
    with pytest.raises(ValueError, match="AGE"):
        make_dataset.main()
    assert not (tmp_path / "processed").exists()


def test_split(dataset):
    train, test = make_dataset.split_data(dataset)
    assert len(test) == 12 and len(train) == 48
    assert set(train.ID).isdisjoint(test.ID)
    assert train[TARGET].mean() == test[TARGET].mean() == dataset[TARGET].mean()
    assert train.equals(make_dataset.split_data(dataset)[0])
