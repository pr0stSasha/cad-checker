# CAD Inspection — сверка 2D-чертежей и 3D CAD-моделей

Проект автоматического нормоконтроля машиностроительных деталей: агент сверяет размеры и
элементы на 2D-чертеже (PNG) с фактической геометрией 3D-модели (STEP), вычисляемой
детерминированно через OpenCASCADE (OCP), и формирует отчёт о расхождениях.

## Структура проекта

```
cad_checker/
├── backend/                  # Веб-сервис (FastAPI) — основной сервис проверки
│   ├── main.py               # FastAPI-приложение, очередь задач, REST API (/api/v1/jobs)
│   ├── agent_pipeline.py     # 3-шаговый пайплайн: 2D-экстракция → 3D-геометрия → сверка
│   ├── cad_engine.py         # OpenCASCADE (OCP): грани, цилиндры, линейные размеры, HLR-проекции
│   ├── vision_slicer.py      # Нарезка чертежа на зоны (PIL + OpenCV)
│   ├── validator.py          # Проверка входных данных (изображение + валидный STEP)
│   ├── database.py           # SQLite-хранилище очереди задач (aiosqlite)
│   └── benchmark.py          # Асинхронный бенчмарк (GT vs agent) с LLM-судьёй
├── frontend/
│   └── index.html            # Статический веб-интерфейс (раздаётся бэкендом)
├── harness.py                # Детерминированный 3-шаговый пайплайн (одна деталь)
├── benchmark.py              # Прогон harness.py по датасету (CLI, --limit)
├── evaluator.py              # Сравнение Ground Truth с отчётом агента (метрики)
└── tools/
    ├── pdf_to_png.py         # Конвертация sheet.pdf → drawing.png (PyMuPDF)
    └── run_clean_benchmark.py# Запуск backend.benchmark по очищенному датасету
```

### Два контура

1. **Веб-сервис** (`backend/` + `frontend/`) — полноценный REST API с очередью задач:
   загружаешь чертёж и STEP, сервер в фоне прогоняет пайплайн и отдаёт JSON-отчёт.
2. **Оффлайн-контур для исследований** (`harness.py`, `benchmark.py`, `evaluator.py`) —
   строгий детерминированный 3-шаговый пайплайн:
   - **Шаг 1** — VLM-декомпозиция 2D-чертежа на компоненты и размеры (`decompose_2d`);
   - **Шаг 2** — замер компонентов в 3D через OpenCASCADE (`measure_components_3d`);
   - **Шаг 3** — итоговый отчёт и метрики (`build_report` / `save_report`).
   `benchmark.py` гоняет пайплайн по датасету, `evaluator.py` сравнивает отчёты с эталоном.

## Переменные окружения

Скопируйте `.env.example` в `.env` (все переменные опциональны, есть разумные дефолты):

| Переменная          | Назначение                                      | Значение по умолчанию                                  |
| :------------------ | :---------------------------------------------- | :----------------------------------------------------- |
| `CAD_VLM_MODEL`     | VLM-модель OpenCode по умолчанию                | `opencode/nemotron-3.5-super-vl-free`                  |
| `OPENCODE_MODEL`    | Явное переопределение модели для CLI-вызова     | (пусто — берётся модель из вызова)                     |
| `OPENCODE_TIMEOUT`  | Таймаут одного VLM-вызова, сек                  | `600`                                                  |
| `CAD_MATCH_TOL_MM`  | Допуск сравнения размеров 2D↔3D, мм             | `0.5`                                                  |
| `CAD_DATASET_DIR`   | Путь к датасету для `backend/benchmark.py`      | `test_data/comparison/golden_traces`                   |

## Установка

```bash
# 1) Зависимости (кроме OCP)
pip install -r requirements.txt

# 2) OpenCASCADE (OCP) — ставится через conda или wheel (НЕ обычным pip):
#    conda install -c conda-forge pythonocc-core=7.8.1
#    либо (используется в этом проекте):
pip install cadquery-ocp

# 3) Внешний бинарник OpenCode CLI (нужен для VLM-вызовов):
#    https://opencode.ai  →  opencode-cli.exe / opencode
```

## Запуск

### Веб-сервис (FastAPI)

```bash
python -m uvicorn backend.main:app --reload
# Открыть: http://127.0.0.1:8000  (фронтенд)  или  http://127.0.0.1:8000/docs  (Swagger)
```

### Быстрый прогон бенчмарка (--limit 1)

```bash
# Детерминированный пайплайн harness.py по одному кейсу датасета
python benchmark.py --dataset dataset_clean/dataset_clean --limit 1 --out harness_results

# Асинхронный бенчмарк backend/benchmark.py (GT vs agent) по одному кейсу
python -m backend.benchmark
```

### Одиночный прогон harness.py

```bash
python harness.py --drawing path/to/drawing.png --step path/to/candidate.step --out harness_single
```

## Примечания

- Тяжёлые папки с датасетами (`test_data/`, `dataset_clean/`, `benchmark_dataset/`,
  `eval_results*/`, `harness_results/`, `storage/`) исключены из git через `.gitignore` —
  в репозитории хранится только код.
- Модель по умолчанию задаётся через `CAD_VLM_MODEL` и синхронизирована между
  `harness.py`, `backend/agent_pipeline.py` и `backend/main.py`.
