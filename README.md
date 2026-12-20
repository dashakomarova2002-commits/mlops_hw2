# mlops_hw2
# Airline Passenger Satisfaction --- End-to-End MLOps Pipeline

Сквозной MLOps-пайплайн для предсказания удовлетворённости
авиапассажиров (бинарная классификация).

**Задача:** предсказать, останется ли пассажир доволен полётом
(`satisfied`) или нет (`neutral or dissatisfied`).

В рамках ДЗ-2 поверх модели из ДЗ-1 реализован полный эксплуатационный
контур: версионирование данных и стадий через DVC, трекинг экспериментов
и Model Registry в MLflow, упаковка модели в Docker-контейнер,
развёртывание FastAPI-сервиса, мониторинг метрик и дрейфа данных, а
также регламент переобучения по обратной связи.

------------------------------------------------------------------------

## Стек технологий

-   **Язык:** Python 3.14 (проект), Python 3.12 (контейнер сервиса)
-   **ML-библиотеки:** Scikit-Learn, Pandas, NumPy, SciPy, Joblib,
    PyArrow
-   **Data & Pipeline Versioning:** DVC (`dvc.yaml`, `params.yaml`,
    `dvc.lock`)
-   **Experiment Tracking & Registry:** MLflow 3.x
    (`sqlite:///mlflow_new.db`, Model Registry, aliases)
-   **Сервис инференса:** FastAPI, Uvicorn, Pydantic
-   **Контейнеризация:** Docker, Docker Compose (Compose v2)
-   **Мониторинг:** Prometheus, Grafana, `prometheus-client`
-   **Анализ дрейфа:** PSI (Population Stability Index) на Pandas/NumPy
    (`src/drift.py`)
-   **Визуализация (EDA):** Matplotlib, Seaborn

------------------------------------------------------------------------

## Структура проекта

``` text
airline-mlops/
├── app/
│   └── main.py                 # FastAPI: /predict, /health, /metrics, /feedback
├── data/
│   ├── raw/                    # Исходные данные (DVC)
│   └── processed/              # Обработанные train/test (DVC)
├── models/
│   ├── preprocessor.pkl        # OneHotEncoder, медианы, список рейтинговых колонок
│   └── airline_model.pkl       # Бандл: model, model_name, preprocessor, features, experiment
├── src/
│   ├── features.py             # Feature engineering и очистка
│   ├── prepare.py              # Стадия prepare: очистка, FE, split, медианы
│   ├── train.py                # Стадия train: CV, сравнение моделей, t-тест, MLflow
│   ├── finalize.py             # Проверка и финализация артефакта модели
│   ├── evaluate.py             # Стадия evaluate: метрики на тесте -> metrics/eval.json
│   ├── drift.py                # Стадия drift: PSI по 41 входному признаку -> metrics/drift.json
│   └── register_model.py       # Регистрация модели в MLflow Registry (при необходимости)
├── metrics/
│   ├── eval.json               # Финальные метрики (F1, ROC-AUC и др.)
│   └── drift.json              # Результаты PSI-анализа
├── feedback/
│   ├── feedback.csv            # request_id,timestamp,model_version,prediction,true_label
│   └── features.jsonl          # Исходные признаки для последующего переобучения
├── report/                     # LaTeX-отчёт и скриншоты ДЗ-2
├── dvc.yaml                    # Стадии пайплайна: prepare -> train -> evaluate -> drift
├── dvc.lock                    # Зафиксированные хэши стадий
├── params.yaml                 # Параметры split и гиперпараметры модели
├── Dockerfile                  # Образ сервиса на python:3.12-slim
├── docker-compose.yml          # api + prometheus + grafana
├── prometheus.yml              # Конфигурация скрейпинга /metrics
├── requirements.txt            # Зависимости для обучения/разработки
├── requirements-service.txt    # Минимальные зависимости для контейнера сервиса
├── отчет_комарова.pdf
└── README.md
```

------------------------------------------------------------------------

## Данные и Feature Engineering

**Источник:** Kaggle --- `teejmahal20/airline-passenger-satisfaction`.

-   **Общий объём:** 129 880 записей.
-   **Train:** 103 904 строки.
-   **Test:** 25 976 строк.
-   **Баланс классов:** \~57% `neutral or dissatisfied` / \~43%
    `satisfied`. Ресэмплинг не требуется.
-   **Исходные колонки:** 25 (после удаления технических `Unnamed: 0`,
    `id` --- 23 содержательные; после удаления дублирующей
    `Arrival Delay in Minutes` --- 21 базовый признак).
-   **После feature engineering:** 41 входной признак модели (целевая
    `satisfaction` не входит в матрицу признаков).

**Ключевые доменные решения:** 1. **Нули в рейтингах --- это не
оценка.** В 14 колонках (Wi-Fi, комфорт кресел и т.д.) ноль означает
«пассажир не пользовался услугой». Созданы 14 бинарных признаков
`*_not_rated`, а сами нули заполнены медианами, рассчитанными только по
train-выборке. 2. **Удаление избыточности.** Колонка
`Arrival Delay in Minutes` удалена как почти дублирующая
`Departure Delay in Minutes` (корреляция \~0.97) и содержащая пропуски.
3. **Новые агрегаты:** `avg_service_rating`, `n_services_not_rated`,
`total_delay`, `distance_per_age`, `business_business`. 4.
**Кодирование:** OneHot для `Class` (`Class_Eco`, `Class_Eco_Plus`),
бинарное кодирование `Gender`, `Customer Type`, `Type of Travel`.

------------------------------------------------------------------------

## Модели и эксперименты (ДЗ-1)

Сравнение трёх алгоритмов с 5-фолдовой `StratifiedKFold` по метрике F1:

  Модель                     CV F1-score (mean)
  -------------------------- --------------------
  kNN (Baseline)             0.9266
  Random Forest              0.9579
  **HistGradientBoosting**   **0.9586**

Парный t-тест показал статистическую незначимость различия между RF и
HGB (p-value = 0.2460 в ДЗ-1). Выбран **HistGradientBoosting** как более
быстрый и современный алгоритм.

**Гиперпараметры финальной модели:** - `learning_rate = 0.0814` -
`max_iter = 689` - `max_leaf_nodes = 53` - `min_samples_leaf = 37` -
`l2_regularization = 0.1538` - `max_bins = 128`

------------------------------------------------------------------------

## Финальные метрики на тесте

  Метрика        Значение
  -------------- -------------
  Accuracy       0.96458
  Precision      0.97473
  Recall         0.94379
  **F1-score**   **0.95901**
  **ROC-AUC**    **0.99533**

Метрики зафиксированы в `metrics/eval.json` и воспроизводятся стадией
`evaluate`.

------------------------------------------------------------------------

## DVC-пайплайн

Пайплайн описан в `dvc.yaml` и состоит из четырёх стадий:

1.  `prepare` --- очистка, feature engineering, расчёт медиан по train,
    split, сохранение `preprocessor.pkl`;
2.  `train` --- CV, сравнение моделей, t-тест, обучение HGB, упаковка
    `airline_model.pkl`, логирование в MLflow;
3.  `evaluate` --- расчёт метрик на тесте, запись `metrics/eval.json`;
4.  `drift` --- расчёт PSI по 41 входному признаку (целевая переменная
    `satisfaction` исключена), запись `metrics/drift.json`.

Параметры вынесены в `params.yaml`. Исходные данные версионируются через
`dvc add`, выходы стадий --- через `outs`/`metrics` в `dvc.yaml`.

**Воспроизведение:**

``` powershell
dvc repro
dvc metrics show metrics/eval.json
dvc status
```

Ожидаемый статус: `Data and pipelines are up to date.`

------------------------------------------------------------------------

## MLflow: трекинг и Model Registry

В MLflow 3.x файловое хранилище `mlruns` находится в maintenance mode,
поэтому используется SQLite:

``` text
sqlite:///mlflow_new.db
```

В `src/train.py` логируются: - параметры модели; - метрики (`accuracy`,
`precision`, `recall`, `f1_score`, `roc_auc`); - артефакты
(`airline_model.pkl`, `experiment.json`); - зарегистрированная модель
`airline_histgradientboosting` (Version 1).

Поскольку MLflow 3.x сериализует sklearn-модели через `skops`, при
логировании явно передаётся доверенный тип:

``` python
skops_trusted_types=[
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
]
```

Вместо устаревших стадий `Staging/Production` используется алиас
`champion`:

``` python
client.set_registered_model_alias(
    "airline_histgradientboosting", "champion", "1"
)
```

**Запуск UI:**

``` powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow_new.db --port 5000
```

Открыть `http://localhost:5000` → Models →
`airline_histgradientboosting` → Version 1 с алиасом `@champion`.

------------------------------------------------------------------------

## Контейнеризация

Минимальный контейнер для работы ML-модели включает: 1. базовый образ
`python:3.12-slim`; 2. зависимости из `requirements-service.txt`:
`fastapi`, `uvicorn`, `scikit-learn`, `pandas`, `numpy`, `joblib`,
`prometheus-client`, `pydantic`, `pyarrow`; 3. код сервиса `app/main.py`
и модуль `src/features.py`; 4. артефакт `models/airline_model.pkl`
(словарь `model`, `model_name`, `preprocessor`, `features`,
`experiment`); 5. точку входа
`uvicorn app.main:app --host 0.0.0.0 --port 8000`.

> **Важно:** `pyarrow` обязателен для корректной десериализации
> `pandas.Series` с медианами внутри `airline_model.pkl`.

**Сборка и запуск всего контура:**

``` powershell
docker compose up -d --build
docker compose ps
```

Поднимаются три сервиса: - `api` --- FastAPI-сервис на
`http://localhost:8000`; - `prometheus` --- `http://localhost:9090`; -
`grafana` --- `http://localhost:3000` (`admin` / `admin`).

------------------------------------------------------------------------

## Сервис инференса (FastAPI)

Эндпоинты (`app/main.py`):

  Метод    Путь          Назначение
  -------- ------------- -----------------------------------------------
  `POST`   `/predict`    Инференс по сырым признакам пассажира
  `GET`    `/health`     Статус сервиса, имя модели, число признаков
  `GET`    `/metrics`    Метрики в формате Prometheus
  `POST`   `/feedback`   Сохранение истинной метки и контекста запроса

**Особенности инференса:** - сервис повторяет feature engineering из
`src/features.py`; - колонки приводятся к порядку `bundle["features"]`
(41 признак); - отсутствующие поля заполняются разумными значениями по
умолчанию; - ответ содержит `prediction`, `probability`, `model`.

**Формат `/feedback`:**

``` json
{
  "request_id": "req-001",
  "timestamp": "2026-12-17T00:00:00Z",
  "model_version": "airline_histgradientboosting@champion",
  "prediction": 1,
  "true_label": 1,
  "features": {"Age": 35, "Class": "Business"}
}
```

Данные сохраняются в `feedback/feedback.csv` и
`feedback/features.jsonl`. Обязательны только `prediction` и
`true_label`; остальные поля опциональны.

Проверка: `http://localhost:8000/docs` (Swagger UI).

------------------------------------------------------------------------

## Мониторинг

### 1. Логи предсказаний

Каждое предсказание пишется в stdout в JSON-формате:

``` json
{"event": "prediction", "model": "HistGradientBoosting", "prediction": 1, "probability": 0.6632, "latency_ms": 86.68}
```

Просмотр:

``` powershell
docker compose logs api --tail 20
```

### 2. Дашборд метрик сервиса (Prometheus + Grafana)

Prometheus скрейпит `/metrics` каждые 5 секунд (`prometheus.yml`). В
Grafana построен дашборд `dashboard_airlines` с панелями:

-   **Predictions per minute:**

    ``` promql
    sum(rate(predictions_total[1m])) * 60
    ```

-   **Latency p95 (s):**

    ``` promql
    histogram_quantile(0.95, sum by (le) (rate(prediction_latency_seconds_bucket[15m])))
    ```

-   **Error rate:**

    ``` promql
    sum(rate(request_errors_total[1m])) or vector(0)
    ```

### 3. Отслеживание дрейфа данных (PSI)

Скрипт `src/drift.py` считает PSI по **41 входному признаку модели**.
Целевая переменная `satisfaction` исключена из расчёта, так как не
подаётся на вход модели и в продакшене известна только после обратной
связи.

В демо-режиме референс --- `data/processed/train.csv`, текущее окно ---
`data/processed/test.csv`; в продакшене текущим окном становится батч
реальных запросов `/predict` за период (например, сутки или 1000
запросов). Результат сохраняется в `metrics/drift.json`:

``` json
{
  "n_numeric_features": 41,
  "drifted_features": [],
  "share_of_drifted_columns": 0.0
}
```

На train/test доля дрейфующих признаков равна 0, максимальный PSI ≈
5·10⁻⁴.

------------------------------------------------------------------------

## Условия переобучения и обратная связь

### Триггеры переобучения модели

  ----------------------------------------------------------------------------
  Триггер                 Порог                   Источник
  ----------------------- ----------------------- ----------------------------
  Падение F1-score        \> 5% от baseline       Валидация / feedback
                          0.9590 (ниже 0.911)     

  PSI по ключевым         \> 0.2 хотя бы по 2     `metrics/drift.json`
  признакам               признакам               

  Доля дрейфующих         \> 30%                  `share_of_drifted_columns`
  признаков                                       

  Накопление feedback     \> 5000 размеченных     `feedback/feedback.csv`
                          примеров                
  ----------------------------------------------------------------------------

### Технические триггеры (не запускают переобучение)

  -----------------------------------------------------------------------
  Триггер                 Порог                   Действие
  ----------------------- ----------------------- -----------------------
  Доля ошибок сервиса     \> 2% за 15 минут       Алерт, диагностика API
                                                  и логов

  Задержка p95            \> 1.0 с                Проверка CPU, памяти,
                                                  БД и сети
  -----------------------------------------------------------------------

### Сценарий обновления модели (feedback loop)

1.  `POST /feedback` сохраняет истинную метку и контекст запроса
    (`request_id`, `timestamp`, `model_version`, `features`) в
    `feedback/`.
2.  При срабатывании любого триггера переобучения запускается
    `dvc repro` на обновлённом датасете.
3.  Новый запуск логируется в MLflow (`sqlite:///mlflow_new.db`) и
    сравнивается с baseline F1 = 0.9590.
4.  Новая версия модели регистрируется в MLflow и получает алиас
    `canary`.
5.  **Маршрутизация трафика 90% / 10%** между `champion` и `canary`
    реализуется либо на уровне reverse-proxy / API Gateway (Nginx,
    Traefik, Envoy с весами upstream), либо внутри сервиса: загружаются
    обе версии по алиасам из MLflow Registry, а выбор версии для каждого
    запроса выполняется вероятностно с фиксацией версии в логах и
    метриках.
6.  В течение 24 часов (или 10 000 запросов) сравниваются F1, error rate
    и p95 latency по обеим веткам.
7.  При отсутствии регрессии алиас `champion` переводится на новую
    версию; иначе выполняется автоматический rollback.

------------------------------------------------------------------------

## Воспроизведение проекта с нуля

``` powershell
# 1. Клонировать репозиторий
git clone <URL_РЕПОЗИТОРИЯ>
cd airline-mlops

# 2. Создать окружение и установить зависимости
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Подтянуть данные и артефакты через DVC
dvc pull

# 4. Воспроизвести пайплайн (prepare -> train -> evaluate -> drift)
dvc repro
dvc metrics show metrics/eval.json

# 5. Запустить контур сервиса и мониторинга
docker compose up -d --build
docker compose ps

# 6. Проверить сервис
# Swagger:    http://localhost:8000/docs
# Prometheus: http://localhost:9090/targets
# Grafana:    http://localhost:3000 (admin / admin)

# 7. Открыть MLflow UI
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow_new.db --port 5000
```

------------------------------------------------------------------------

## Возможные улучшения

-   Настройка CI/CD (GitHub Actions) с автоматическим запуском
    `dvc repro`, сборкой Docker-образа и деплоем.
-   Перевод мониторинга дрейфа на потоковый батч реальных запросов
    `/predict` (вместо отложенного test) с периодическим пересчётом PSI.
-   Интеграция Evidently для расширенных отчётов по дрейфу и качеству
    данных.
-   Настройка алертов в Grafana (Alertmanager) по порогам latency/error
    rate.
-   Полноценный canary-деплой через reverse-proxy с автоматическим
    переключением трафика.
