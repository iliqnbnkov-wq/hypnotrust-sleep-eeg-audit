# Възпроизвеждане на резултатите на HypnoTrust (Temporal V3)

> Изследователски резултат върху публични данни (Sleep-EDF Expanded, sleep-cassette). Не е клинична валидация.

Този документ описва как друг човек може да получи същите числа от същите публични данни. Нищо тук не
обучава модел наново за употреба, не променя `LOCKED_SPLIT.json` и не отваря заключения тест отново.

## 1. Среда

- Python 3.12 (резултатите са получени с 3.12.10).
- `requirements-studio.txt` и `requirements.txt` фиксират едни и същи версии; задължително
  `scikit-learn==1.8.0`, защото замразените модели отказват да се заредят с друга версия.
  Проверка: `python scripts/check_requirements.py` (изход 0 = версиите съвпадат).
- Кандидат 4 (CNN, само за крос-валидация) използва и PyTorch 2.6.0; той не е нужен за приложението.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-studio.txt pytest
PYTHONPATH=.:src .venv/bin/python -m pytest -q -p no:cacheprovider
```

В Windows `run_tests.ps1` прави същото.

## 2. Замразени файлове и техните хешове

| Файл | SHA-256 | Проверява се в |
|---|---|---|
| `results/temporal_v3/temporal_v3_hgb_hmm.joblib` (Temporal V3) | `a8a57def…6484` | `src/hypnotrust/studio/temporal_v3.py`, `FROZEN_MODEL.json` |
| `experiments/v3_expanded_sleep_edf/LOCKED_SPLIT.json` | `00cf05a0…0c7a` | `PROTOCOL.md` |
| Таблица с признаци за разработка | `cc048d8b…7c2e` | `FROZEN_MODEL.json`, `CV_REPORT.md` |
| Таблица с признаци за заключения тест | `836a6838…97e0` | `locked_test_report.json` |

Пълните стойности са в `experiments/v3_expanded_sleep_edf/results_locked_test/`.

## 3. Данни

Само публичният Sleep-EDF Expanded (PhysioNet, sleep-cassette). Списъкът с файлове е в `LOCKED_SPLIT.json`;
скриптът проверява всеки файл срещу `SHA256SUMS.txt` на PhysioNet.

```bash
python -I scripts/v3_expanded/download_cassette.py <data_dir> 8
```

## 4. Стъпки на експеримента (в реда на протокола)

| Стъпка | Команда | Резултат |
|---|---|---|
| Признаци, разработка | `python -P -E scripts/v3_expanded/extract_features.py <data_dir> <features_dir> --role development` | таблица с 65 признака |
| Крос-валидация, кандидати 1–3 | `python -P -E scripts/v3_expanded/cross_validate.py <features_dir> <cv_dir>` | `cv_report.json`, `CV_REPORT.md` |
| Сурови епохи, кандидат 4 | `python -P -E scripts/v3_expanded/extract_raw_epochs.py <data_dir> <raw_dir> --role development` | `raw_development.npz` |
| Крос-валидация, кандидат 4 | `python -P -E scripts/v3_expanded/cross_validate_cnn.py <features_dir> <raw_dir> <cv_dir>` | `cv_report_cnn.json`, `selection.json` |
| Замразяване | `python -P -E scripts/v3_expanded/freeze_and_evaluate.py freeze <features_dir> <cv_dir> <out_dir>` | модел и `FROZEN_MODEL.json` |
| Заключен тест | `freeze_and_evaluate.py evaluate …` | **вече е изпълнено веднъж (2026-12-17); не се пуска отново** |
| Прозорец lights-off + 9 h (Amendment 2) | `python scripts/v3_expanded/cv_lights_window.py <baseline_full_development.parquet> experiments/v3_expanded_sleep_edf/SC_LIGHTS_OFF.csv <data_dir> <cv_dir>/cv_report.json 9 <out_dir>` | `CV_LIGHTS_9H.json` |

Проверка, че крос-валидацията е възпроизведена: точността на `hgb+hmm` трябва да е 0.79829, kappa 0.7221
(тези числа излизат и в `CV_LIGHTS_9H.json`, рамо „experiment“).

Семената са фиксирани: модели `random_state=42`, разделяне `StratifiedGroupKFold(n_splits=5, shuffle=True,
random_state=42)`, bootstrap `seed=20261216` с 2000 повторения по участници.

## 5. Фигури и таблици за дипломната работа

```bash
python scripts/thesis/make_thesis_outputs.py            # записва в docs/thesis/
```

Скриптът чете само записаните JSON резултати; не зарежда модел и не преизчислява заключения тест.
`docs/thesis/MANIFEST.json` пази SHA-256 на всеки входен файл.

## 6. Какво не може да се възпроизведе само от хранилището

- Прогнозите по епохи за заключения тест не са в хранилището (само обобщените метрики и матриците на
  объркване). Нови метрики върху заключения тест изискват повторно прилагане на замразения модел и затова
  отделно, изрично одобрение.
- Обучението на CNN кандидата на GPU не е побитово детерминистично; затова той е само за сравнение.
