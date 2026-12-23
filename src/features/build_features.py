"""Все производные признаки зависят только от истории одного клиента."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.schema import BILLS, FEATURES, PAYMENTS, STATUS


class CreditFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, engineer=True):
        self.engineer = engineer

    def fit(self, X, y=None):
        self._check_schema(X)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    @staticmethod
    def _check_schema(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Ожидается pandas.DataFrame")
        if not X.columns.is_unique or set(X.columns) != set(FEATURES):
            raise ValueError("Ожидаются ровно 23 признака без ID и целевого столбца")

    def transform(self, X):
        check_is_fitted(self)
        self._check_schema(X)
        data = X[FEATURES].copy()
        # Неизвестные коды объединяем с кодом 0, сохраняя исходный CSV.
        data["EDUCATION"] = data["EDUCATION"].replace({5: 0, 6: 0})
        if self.engineer:
            history = data[STATUS]
            data["DELAY_COUNT"] = history.gt(0).sum(axis=1)
            data["HAS_PREVIOUS_DELAY"] = (
                history[STATUS[1:]].gt(0).any(axis=1).astype(int)
            )
            data["MAX_DELAY"] = history.clip(lower=0).max(axis=1)
            data["AVG_BILL"] = data[BILLS].mean(axis=1)
            data["AVG_PAYMENT"] = data[PAYMENTS].mean(axis=1)
            data["BILL_CHANGE"] = data["BILL_AMT1"] - data["BILL_AMT6"]
            data["UTILIZATION"] = data["BILL_AMT1"] / data["LIMIT_BAL"].replace(
                0, np.nan
            )
            data["AGE_GROUP"] = pd.cut(
                data["AGE"], [0, 25, 35, 45, 55, np.inf], labels=False
            )
        return data
