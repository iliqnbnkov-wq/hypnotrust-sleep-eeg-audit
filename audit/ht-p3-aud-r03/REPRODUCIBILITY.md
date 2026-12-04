# Възпроизводимост · HT-P3-AUD-R03

Целевият код е `1a488903c5221df657d09857e137d98fb7ce2c4a` от `feature/final-audit-remediation`. Базата `57815e9bccb35285ddc56d014b8327c0c5aa10ed` е проверен предшественик. PR #7 е draft и не е слят. Публикуваният оригинален AUD-04–06 е `15ba58889ad2d005d80139e3a6259d994fafd841`; replay скриптът чете точните Git обекти и проверява хешовете им. [PR #7](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/7)

## Подготовка

В отделно празно Git копие запишете `origin` и настройката за частично копие. [Подготвящият скрипт](prepare_sparse.py) използва Git копие `hypnotrust-008b` като съседен източник. Той проверява разрешения списък преди материализация и копира само посочените blobs и необходимите Git метаданни. Наблюдавани са 77 материализирани пътя и 110 проверени Git обекта. Изходите на тази проверка са в `audit/ht-p3-aud-r03`. Оригиналните audit копия R01, R02 и AUD-04–06 трябва да са съседни директории, за да могат да се прочетат точните скриптове от техните публикувани commit-и.

Инсталираните директни версии съвпадат с `requirements-studio.txt`. [Проверката на зависимостите](dependency-checks.json) потвърди **8 879** SHA-256 записа от инсталационните RECORD метаданни и `pip check` без конфликт. Синтактично са проверени 71 разрешени Python файла. За възпроизводимите PDF тестове средата е Windows, Python 3.12.10, Matplotlib 3.11.0, fontTools 4.63.0, Pillow 12.3.0, FreeType 2.14.3 и DejaVu Sans с SHA‑256 `3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22`. Изходната документация е измервала с друга версия на fontTools. Настоящият резултат потвърждава байтова стабилност **в рамките на конкретната среда**. Манифестът фиксира директните версии; транзитивните версии и системните шрифтове трябва да бъдат запазени отделно за повторение на конкретен PDF хеш на друга машина.

## Изпълнени команди

От корена на `ht-p3-aud-r03`:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:GIT_NO_LAZY_FETCH='1'
python -B audit/ht-p3-aud-r03/check_dependencies.py
python -B audit/ht-p3-aud-r03/replay.py r02 --mode isolation --checkout .
python -B audit/ht-p3-aud-r03/replay.py r02 --mode regressions --checkout .
python -B audit/ht-p3-aud-r03/replay.py r02 --mode historical --checkout .
python -B audit/ht-p3-aud-r03/replay.py 04-06 --audit 04
python -B audit/ht-p3-aud-r03/verify_selection.py
python -B audit/ht-p3-aud-r03/verify_reports.py
```

`verify_reports.py` връща 1 за възпроизведената находка R03-F01. Всички архиви, PDF и регистри на тези проверки са временни. Скриптът сравнява архивните байтове между отделни процеси с различни `PYTHONHASHSEED` и `SOURCE_DATE_EPOCH`. За възстановяване от JSON използва независимо канонизиране и сверка на `report_id` преди извикване на продуктовия renderer. Полетата в JSON, които служат само за локализирания експорт, се изваждат от хешираното съдържание. Съхраняването на очаквания `report_id` по отделен доверен канал дава независима проверка за архивния документ.

За браузърния прогон инсталирахме Playwright 1.56.0 в отделна временна директория и използвахме инсталирания Chrome, със свеж браузърен контекст и свеж временен регистър за всяка комбинация. `--chrome` сочи изпълнимия файл на Chrome, а `PYTHONPATH` съдържа временната инсталация на Playwright. Скриптът стартира реалния Streamlit entry point, слуша само на loopback и блокира заявки към външни сайтове. Всяка комбинация използва действително качен през браузъра синтетичен EDF. Временните изтеглени отчети се изтриват след проверка; снимките от тестваното приложение са одитни доказателства.

```powershell
python -B -m pip install --target "$env:TEMP/ht-aud-r03-playwright" 'playwright==1.56.0'
$env:PYTHONPATH="$env:TEMP/ht-aud-r03-playwright"
python -B audit/ht-p3-aud-r03/browser_acceptance.py --chrome 'C:/Program Files/Google/Chrome/Application/chrome.exe' --output audit/ht-p3-aud-r03/browser.json

$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONDONTWRITEBYTECODE='1'
python -B scripts/studio_release_bench.py --synthetic-hours 1
python -B scripts/studio_release_bench.py --synthetic-hours 8
python -B scripts/studio_release_bench.py --synthetic-hours 24
python -B scripts/studio_release_bench.py --synthetic-hours 1
```

CI е проверен през GitHub Actions за фиксирания SHA, с успешни задачи на Windows и Ubuntu при push и PR. Локално са изпълнени само изрично подбрани синтетични проверки. Индексът на доказателствата се актуализира с `python -B audit/ht-p3-aud-r03/make_evidence.py` след запис на JSON резултатите от изброените команди и на снимките от браузъра. [CI push](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/runs/47173064882) · [CI PR](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/runs/47173075546) · [Ремедиация, описана в репозитория](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/1a488903c5221df657d09857e137d98fb7ce2c4a/docs/phase3/unified_workstation/FINAL_AUDIT_REMEDIATION.bg.md)
