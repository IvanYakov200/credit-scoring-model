"""Сверка скачанного файла с версией входа из Git перед dvc repro."""

import hashlib
from pathlib import Path

import yaml

from src.schema import DATA_PATH


def verify_version(path: Path):
    entry = yaml.safe_load(Path(f"{path}.dvc").read_text())["outs"][0]
    digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    if digest != entry["md5"]:
        raise ValueError(f"{path.name} отличается от версии DVC")
    print(f"{path.name} соответствует версии DVC")


if __name__ == "__main__":
    verify_version(DATA_PATH)
