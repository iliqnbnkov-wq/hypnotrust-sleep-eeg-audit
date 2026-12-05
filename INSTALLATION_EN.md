# Install HypnoTrust Research Studio · v1.0.0-rc.1

Use Git and CPython 3.12 with `venv`. The two release verification environments use CPython **3.12.10**. The first setup needs network access to GitHub and the Python package index. Studio runs locally after setup. Run the commands from a new checkout and keep the registry outside it.

## Get the release checkout

In PowerShell, run these commands.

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

In Bash, run these commands.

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

The sparse checkout includes the app, documentation, tests, and three approved frozen runtime files. Compare the printed SHA with the candidate SHA on the release pull request. The [manifest](RELEASE_MANIFEST.json) also records the immutable source revision and canonical file hashes.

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

The Ubuntu CI runner uses Ubuntu 24.04. Use a `python3.12` installation with `venv` available. Use CPython 3.12.10 to match the verified CI runtime exactly.

```bash
python3.12 -m venv .venv-studio
export PYTHONPATH="$PWD:$PWD/src"
export HYPNOTRUST_STUDIO_DATA="$(mktemp -d)"
.venv-studio/bin/python -m pip --require-virtualenv install -r requirements-studio.txt
.venv-studio/bin/python -m pip check
.venv-studio/bin/python -B -m streamlit run app/studio_ux.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --server.maxUploadSize=512 --browser.gatherUsageStats=false
```

Open [the local Workstation](http://127.0.0.1:8501). On a port conflict, select another local port in the launch command and URL. Stop the process with `Ctrl+C`. The registry from this example is for a synthetic session. To resume that session, use the same path for `HYPNOTRUST_STUDIO_DATA`. To start with an empty registry, create a new temporary directory. [Synthetic demonstration](DEMONSTRATION_GUIDE_BG.md)

## Repeat the synthetic checks

Stop the interactive server first. Use the same terminal from the previous steps and the Python executable from that environment. Keep the synthetic registry separate from any existing research registry. The exact CI test selection and dependency versions are in the [workflow](.github/workflows/studio-ci.yml). The direct runtime dependencies are pinned in [requirements-studio.txt](requirements-studio.txt). Retain the package freeze and platform details for repeatable comparisons.

PowerShell commands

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

Bash commands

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

The startup command checks HTTP readiness and first render for the Workstation and the earlier Studio entry point. The benchmark uses a one-hour synthetic recording. See the [release checklist](RELEASE_NOTES_v1.0.md) and [GitHub Actions runs](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/workflows/studio-ci.yml?query=branch%3Arelease%2Fhypnotrust-research-v1.0).
