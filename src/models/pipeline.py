"""Одинаковая обработка в каждом фолде кросс-валидации и при прогнозе."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build_features import CreditFeatures
from src.schema import STATUS

CATEGORIES = ["SEX", "EDUCATION", "MARRIAGE", *STATUS, "AGE_GROUP"]


def numeric_columns(df):
    return [col for col in df if col not in CATEGORIES]


def categorical_columns(df):
    return [col for col in df if col in CATEGORIES]


def create_pipeline():
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categories = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("num", numeric, numeric_columns),
            ("cat", categories, categorical_columns),
        ]
    )
    return Pipeline(
        [
            ("features", CreditFeatures()),
            ("preprocess", preprocess),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def make_search(seed, folds, leaves, iterations, learning_rate):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    grid = [
        {
            "features__engineer": [False, True],
            "classifier": [LogisticRegression(max_iter=1000, random_state=seed)],
        },
        {
            "features__engineer": [False, True],
            "classifier": [
                HistGradientBoostingClassifier(
                    random_state=seed,
                    early_stopping=False,
                    max_iter=iterations,
                    learning_rate=learning_rate,
                )
            ],
            "classifier__max_leaf_nodes": leaves,
        },
    ]
    return GridSearchCV(
        create_pipeline(),
        grid,
        cv=cv,
        refit="roc_auc",
        n_jobs=1,
        scoring={
            "roc_auc": "roc_auc",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": "recall",
            "f1": "f1",
        },
        error_score="raise",
    )
