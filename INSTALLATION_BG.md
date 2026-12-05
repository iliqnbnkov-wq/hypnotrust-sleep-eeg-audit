# Инсталиране на HypnoTrust Research Studio · v1.0.0-rc.1

Нужни са Git и CPython 3.12 с `venv`. Средите за проверка на изданието използват CPython **3.12.10**. Първоначалната инсталация изисква достъп до GitHub и до индекса за Python пакети. След нея Studio работи локално. Изпълнете командите от ново работно копие и пазете регистъра извън него.

## Изтегляне на изданието

За PowerShell използвайте следните команди.

```powershell
git clone --filter=blob:none --single-branch --no-tags --no-checkout --branch release/hypnotrust-research-v1.0 https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit.git
cd hypnotrust-sleep-eeg-audit
@'
/*.md
/RELEASE_MANIFEST.json
/.github/workflows/studio-ci.yml
/app/
/configs/
/core/
/docs/
/scripts/
/src/
/tests/
/requirements-studio.txt
/run_studio.ps1
/results/calibration_v3b/calibrator_v3b.joblib
/results/temporal_v2/sleep_stage_random_forest_temporal_v2.joblib
/results/temporal_v2/sleep_stage_temporal_v2_features.json
'@ | git sparse-checkout set --no-cone --stdin
git checkout
git rev-parse HEAD
```

За Bash използвайте следните команди.

```bash
git clone --filter=blob:none --single-branch --no-tags --no-checkout --branch release/hypnotrust-research-v1.0 https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit.git
cd hypnotrust-sleep-eeg-audit
git sparse-checkout set --no-cone --stdin <<'EOF'
/*.md
/RELEASE_MANIFEST.json
/.github/workflows/studio-ci.yml
/app/
/configs/
/core/
/docs/
/scripts/
/src/
/tests/
/requirements-studio.txt
/run_studio.ps1
/results/calibration_v3b/calibrator_v3b.joblib
/results/temporal_v2/sleep_stage_random_forest_temporal_v2.joblib
/results/temporal_v2/sleep_stage_temporal_v2_features.json
EOF
git checkout
git rev-parse HEAD
```

Селективното изтегляне включва приложението, документацията, тестовете и трите одобрени замразени файла за изпълнение. Сравнете изписания SHA с комита на кандидата в release pull request. [Манифестът](RELEASE_MANIFEST.json) съдържа и неизменната продуктова ревизия, и каноничните хешове на файловете.

## Windows · PowerShell

```powershell
py -3.12 -m venv .venv-studio
$studioPython = Join-Path $PWD.Path '.venv-studio/Scripts/python.exe'
$env:PYTHONPATH = "$($PWD.Path);$($PWD.Path)/src"
$env:HYPNOTRUST_STUDIO_DATA = Join-Path ([IO.Path]::GetTempPath()) ('hypnotrust-rc1-' + [guid]::NewGuid().ToString('N'))
& $studioPython -m pip --require-virtualenv install -r requirements-studio.txt
& $studioPython -m pip check
& $studioPython -B -m streamlit run app/studio_ux.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --server.maxUploadSize=512 --browser.gatherUsageStats=false
```

## Ubuntu · Bash

CI проверката използва Ubuntu 24.04. Използвайте `python3.12` с работещ модул `venv`. За точно повторение използвайте CPython 3.12.10.

```bash
python3.12 -m venv .venv-studio
export PYTHONPATH="$PWD:$PWD/src"
export HYPNOTRUST_STUDIO_DATA="$(mktemp -d)"
.venv-studio/bin/python -m pip --require-virtualenv install -r requirements-studio.txt
.venv-studio/bin/python -m pip check
.venv-studio/bin/python -B -m streamlit run app/studio_ux.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --server.maxUploadSize=512 --browser.gatherUsageStats=false
```

Отворете [локалния Workstation](http://127.0.0.1:8501). При зает порт сменете порта в командата и адреса. Спрете с `Ctrl+C`. Регистърът от примера е за синтетични записи. За да продължите същата сесия, подайте същата папка в `HYPNOTRUST_STUDIO_DATA`. За празен регистър създайте нова временна папка. [Синтетична демонстрация](DEMONSTRATION_GUIDE_BG.md)

## Повторение на синтетичните проверки

Първо спрете интерактивното приложение. Използвайте същия терминал и Python от вече създадената среда. Дръжте синтетичния регистър отделно от изследователските. Точният набор тестове и версии са в [CI конфигурацията](.github/workflows/studio-ci.yml). Преките зависимости са фиксирани в [requirements-studio.txt](requirements-studio.txt). За повторяемо сравнение запазете списъка на инсталираните пакети и данните за платформата.

Команди за PowerShell

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
& $studioPython --version
& $studioPython -m pip --require-virtualenv install pytest==9.2.0
& $studioPython -m pip check
& $studioPython -m compileall -q src/hypnotrust core app/app.py app/studio.py app/studio_ux.py tests/studio scripts
& $studioPython -B scripts/studio_startup_check.py
& $studioPython -B scripts/studio_release_bench.py --synthetic-hours 1
& $studioPython -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
& $studioPython -m pip freeze --all
```

Команди за Bash

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
.venv-studio/bin/python --version
.venv-studio/bin/python -m pip --require-virtualenv install pytest==9.2.0
.venv-studio/bin/python -m pip check
.venv-studio/bin/python -m compileall -q src/hypnotrust core app/app.py app/studio.py app/studio_ux.py tests/studio scripts
.venv-studio/bin/python -B scripts/studio_startup_check.py
.venv-studio/bin/python -B scripts/studio_release_bench.py --synthetic-hours 1
.venv-studio/bin/python -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
.venv-studio/bin/python -m pip freeze --all
```

Скриптът за стартиране проверява готовността на локалния HTTP сървър и първото отваряне на Workstation и предишния Studio. Измерването използва едночасов синтетичен запис. Вижте [контролния списък](RELEASE_NOTES_v1.0.md) и [изпълненията в GitHub Actions](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/workflows/studio-ci.yml?query=branch%3Arelease%2Fhypnotrust-research-v1.0).
