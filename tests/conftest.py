import json

import pandas as pd
import pytest

from src.schema import FEATURES, ROOT, TARGET


@pytest.fixture
def client_record():
    return json.loads((ROOT / "examples/client.json").read_text())


@pytest.fixture
def dataset(client_record):
    """Фикстура с двумя классами без зависимости от сетевой загрузки."""
    frame = pd.DataFrame([client_record] * 60, columns=FEATURES)
    frame["ID"] = range(1, 61)
    frame[TARGET] = [0, 0, 1] * 20
    frame["PAY_0"] = [0, -1, 2] * 20
    frame["BILL_AMT1"] = [-100, 0, 1000] * 20
    return frame
