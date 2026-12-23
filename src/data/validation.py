import great_expectations as gx
import pandas as pd
from great_expectations import expectations as E

from src.schema import COLUMNS, DATA_PATH, PAYMENTS, STATUS, TARGET


def build_suite() -> gx.ExpectationSuite:
    """Создаёт набор правил валидации исходных данных."""

    suite = gx.ExpectationSuite(name="credit_raw")

    add = suite.add_expectation

    # Проверка структуры таблицы
    add(
        E.ExpectTableColumnsToMatchSet(
            column_set=COLUMNS,
            exact_match=True,
        )
    )

    # Проверка наличия данных
    add(
        E.ExpectTableRowCountToBeBetween(
            min_value=1,
        )
    )

    # Проверка пропусков и типов данных
    for col in COLUMNS:
        add(
            E.ExpectColumnValuesToNotBeNull(
                column=col,
            )
        )

        add(
            E.ExpectColumnValuesToBeOfType(
                column=col,
                type_="int64",
            )
        )

    # Уникальность идентификаторов
    add(
        E.ExpectColumnValuesToBeUnique(
            column="ID",
        )
    )

    # Кредитный лимит
    add(
        E.ExpectColumnValuesToBeBetween(
            column="LIMIT_BAL",
            min_value=1,
        )
    )

    # Возраст
    add(
        E.ExpectColumnValuesToBeBetween(
            column="AGE",
            min_value=18,
            max_value=100,
        )
    )

    # Пол
    add(
        E.ExpectColumnValuesToBeInSet(
            column="SEX",
            value_set=[1, 2],
        )
    )

    # Образование
    add(
        E.ExpectColumnValuesToBeBetween(
            column="EDUCATION",
            min_value=0,
            max_value=6,
        )
    )

    # Семейное положение
    add(
        E.ExpectColumnValuesToBeBetween(
            column="MARRIAGE",
            min_value=0,
            max_value=3,
        )
    )

    # Целевая переменная
    add(
        E.ExpectColumnDistinctValuesToEqualSet(
            column=TARGET,
            value_set=[0, 1],
        )
    )

    # История просрочек
    for col in STATUS:
        add(
            E.ExpectColumnValuesToBeBetween(
                column=col,
                min_value=-2,
                max_value=9,
            )
        )

    # Суммы внесённых платежей
    for col in PAYMENTS:
        add(
            E.ExpectColumnValuesToBeBetween(
                column=col,
                min_value=0,
            )
        )

    return suite


def validate_data(df: pd.DataFrame):
    """Проверяет DataFrame с помощью Great Expectations."""

    context = gx.get_context(mode="ephemeral")

    context.variables.progress_bars = {
        "globally": False,
    }

    batch = context.data_sources.pandas_default.read_dataframe(df)

    result = batch.validate(build_suite())

    if not result.success:
        errors = []

        for check in result.results:
            if not check.success:
                rule = check.expectation_config

                column = rule.kwargs.get(
                    "column",
                    "таблица",
                )

                errors.append(f"{column} — {rule.type}")

        raise ValueError("Ошибки GX\n" + "\n".join(errors))

    return result


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    result = validate_data(df)

    print(f"GX проверил {len(df)} строк. " f"Пройдено правил — {len(result.results)}.")
