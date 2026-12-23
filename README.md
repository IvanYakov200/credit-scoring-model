# Прогноз дефолта по кредитной карте

[![Credit scoring CI](https://github.com/IvanYakov200/credit-scoring-model/actions/workflows/ci-cd.yml/badge.svg?branch=main)](https://github.com/IvanYakov200/credit-scoring-model/actions/workflows/ci-cd.yml)

Учебный проект по автоматизации разработки и тестирования ML-моделей. По шести месяцам истории клиента модель оценивает вероятность дефолта в следующем месяце. Одна команда DVC проверяет входную таблицу, готовит выборки, сравнивает модели и сохраняет победителя. FastAPI использует тот же обученный пайплайн.

**[Разбор кода и теории](docs/guide.md) · [Сценарий защиты](docs/defense.md) · [Ноутбук с EDA](notebooks/01_exploratory_data_analysis.ipynb)**

## Результат

На 24 000 строках Train сравнили шесть конфигураций на пяти одинаковых разбиениях. Лучший средний ROC-AUC составил **0,7863**. Победил `HistGradientBoostingClassifier` с восемью дополнительными признаками и ограничением в семь листьев на дерево. Для итоговой оценки использовали 6 000 отложенных наблюдений.

| ROC-AUC на Test | Precision | Recall | F1 | Brier score |
|---:|---:|---:|---:|---:|
| 0,7818 | 0,6640 | 0,3738 | 0,4783 | 0,1344 |

При правиле `p > 0.5` модель отметила 747 клиентов. У 496 из них произошёл дефолт. Ещё 831 дефолт модель пропустила. Для применения на практике потребовались бы проверка на более позднем периоде, оценка калибровки и выбор порога с учётом цены ошибок.

[Сравнение моделей](reports/cv_results.csv) · [Точные метрики](metrics.json) · [Проверка 500 запросов](reports/monitoring_example.json)

![ROC-кривая на отложенной выборке из 6 000 клиентов](reports/roc.png)

## Запуск с нуля

Нужны Git, Python 3.12 и интернет для установки пакетов и загрузки UCI. Команды для macOS и Linux выполняются из корня репозитория. При использовании Docker дополнительно нужен работающий Docker Engine.

```bash
git clone https://github.com/IvanYakov200/credit-scoring-model.git
cd credit-scoring-model
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Если для Python используется `uv`, после перехода в каталог проекта окружение можно создать и заполнить так.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Загрузите зафиксированную версию данных и воспроизведите обучение.

```bash
export DVC_SITE_CACHE_DIR="$PWD/.dvc-site"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m src.data.download_data
python -m src.data.verify_version
dvc repro
dvc metrics show
```

Стадия `prepare` запускает 71 проверку Great Expectations, затем создаёт `data/processed/train.csv` и `test.csv`. Стадия `train` сохраняет `models/credit_default_model.joblib`, отчёты и историю MLflow. При повторном `dvc repro` без изменений DVC пропускает готовые стадии. Чтобы записать новый запуск MLflow с теми же настройками, выполните `dvc repro --force train`.

Git хранит [указатель на CSV](data/raw/UCI_Credit_Card.csv.dvc), [описание стадий](dvc.yaml), [версии входов и результатов](dvc.lock), [параметры](params.yaml) и небольшие отчёты. Данные и модель хранятся в локальном кеше DVC. Общий DVC remote не настроен. В свежем клоне данные загружаются из UCI, модель обучается заново. Контрольная сумма позволяет заметить изменение исходного файла до обучения.

## Как посмотреть эксперименты

В новом терминале из корня проекта активируйте окружение и запустите сервер.

```bash
source .venv/bin/activate
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050 --workers 1
```

В [MLflow](http://127.0.0.1:5050) откройте **Credit scoring UCI → Training runs** (в режиме Model training раздел может называться **Runs**). Раскройте стрелку у `selection-and-test`. Внутри шесть запусков с параметрами, метриками `cv_*` и результатами по фолдам `folds.json`. В родительском запуске находятся метрики `test_*`, таблица сравнения, ROC-кривая и сохранённая модель. База `mlflow.db` и каталог `mlruns/` остаются локально.

Для ноутбука после `dvc repro` выполните команды ниже. В VS Code также можно выбрать интерпретатор `.venv/bin/python` в меню ядра.

```bash
python -m ipykernel install --sys-prefix --name credit-scoring-model --display-name "Python (credit-scoring-model)"
jupyter lab notebooks/01_exploratory_data_analysis.ipynb
```

## API и мониторинг

Запустите один из двух вариантов после обучения. Локальный процесс работает до нажатия Ctrl+C.

```bash
source .venv/bin/activate
bash scripts/run_api.sh
```

Для контейнера скрипт собирает образ, запускает его в фоне, проверяет `/health`, отправляет пример на `/predict` и выводит команду остановки. Образ содержит модель и зависимости для инференса. После переобучения образ нужно пересобрать.

```bash
bash scripts/run_docker.sh
```

В другом терминале из корня проекта проверьте ответ. [Swagger UI](http://127.0.0.1:8000/docs) позволяет менять поля вручную. В [примере JSON](examples/client.json) ровно 23 исходных целочисленных признака. Лишние поля, пропуски и нарушения диапазонов дают HTTP 422.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/client.json http://127.0.0.1:8000/predict
python -m src.monitoring.drift --size 500 --seed 42
```

Пример ответа сохранённой модели с округлением вероятности до шести знаков.

```json
{"default_prediction": 0, "default_probability": 0.165849}
```

Скрипт сравнивает вероятности от API с локальным пайплайном и вычисляет PSI относительно Train. Результат попадает в `reports/drift.json`. В контрольном запуске PSI вероятностей равен 0,0060, PSI кредитного лимита равен 0,0133. Это симуляция на Test за тот же период. Для альтернативного порта задайте `PORT=8001` перед командой запуска и передайте мониторингу `--url http://127.0.0.1:8001`.

## Проверки и структура

```bash
black --check src tests
flake8 src tests
python -m pytest -q -m "not integration"
python -m src.data.validation
python -m pytest -q
```

Последние две команды требуют скачанный CSV. [GitHub Actions](.github/workflows/ci-cd.yml) при каждом push и pull request проверяет формат и код, запускает тесты, скачивает и сверяет данные, выполняет GX, воспроизводит обучение, собирает Docker-образ и проверяет 100 запросов к контейнеру с расчётом PSI. Публичный сервер при этом не разворачивается.

| Путь | Задача |
|---|---|
| [src/schema.py](src/schema.py) и [src/data](src/data) | Схема, загрузка, проверка версии, GX и разбиение |
| [src/features](src/features) | Преобразования истории платежей и возраста |
| [src/models](src/models) | Построение пайплайна, GridSearchCV, MLflow и прогноз |
| [src/api](src/api) и [src/monitoring](src/monitoring) | HTTP-сервис и контроль распределений |
| [tests](tests) | Проверки функций, некорректных данных, API и PSI |
| [Dockerfile](Dockerfile) и [scripts](scripts) | Сборка и запуск |
| [reports](reports) | График, результаты отбора и пример мониторинга |

## Данные и ограничения

I-Cheng Yeh, 2009. [Default of Credit Card Clients, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Исходный Excel преобразуется в CSV с единым именем целевого столбца. Данные относятся к Тайваню, история платежей охватывает апрель–сентябрь 2005 года. Проект демонстрирует инженерный процесс. Принимать кредитные решения с его помощью нельзя.
