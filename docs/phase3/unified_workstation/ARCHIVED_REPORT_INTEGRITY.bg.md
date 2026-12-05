# HT-P3-010D · Цялост на архивираните отчети

Фиксираната база е `1a488903c5221df657d09857e137d98fb7ce2c4a`. Кодът и регресионните тестове са в `935ab2ca9fa54df02e85955ed05b543107e0a536`. Одитният комит `3ab8ac236ba93c572689865b31ae80b245b6b563` има тази база за родител. Всички 39 файла от AUD‑R03 съвпадат с Git blob идентификаторите. [Независим AUD‑R03](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/tree/3ab8ac236ba93c572689865b31ae80b245b6b563/audit/ht-p3-aud-r03)

## Матрица на корекцията

| Находка | Възпроизвеждане на базата | Корекция и потвърден резултат | Файлове |
|---|---|---|---|
| **R03-F01 · P2** | Промяна на продължителността на синтетичен запис мина през `render_report` и се изнесе със стария `report_id`. Независимият SHA‑256 се различава. | Всеки от четирите рендерера преизчислява каноничния SHA‑256 преди форматиране и прекъсва с `report_integrity_mismatch`. Повторението на същата проверка потвърди този отказ. | `report_integrity.py`, `report.py`, `report_figures.py` |
| **Възстановяване от JSON** | Локализираният JSON изисква отделна проекция за възстановяване на документа. | `load_report_archive` премахва само изрично дефинираните полета за представяне и проверява останалото съдържание. Стойностите, специалистките решения, научните ограничения и произходът остават част от каноничния документ. | `report_integrity.py`, `tests/studio/test_report_archive_integrity.py` |
| **Независим идентификатор и по-стари отчети** | Базовият рендерер няма вход за сверка с отделно запазен идентификатор. | `expected_report_id` се сверява след проверката на вградения идентификатор. Неизвестна версия или липсващ идентификатор водят до контролиран статус за непроверим архив. Изходите от валидните базови архиви съвпаднаха байтово. | `report_integrity.py`, `review_backend.py`, `review_text.py`, `tests/studio/test_report_archive_integrity.py` |

## Договор за проверка

`hypnotrust.studio.report_integrity.verify_report_integrity` проверява подготвен каноничен документ. Проверката използва съществуващата сериализация `json.dumps(..., ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))`, UTF‑8 и SHA‑256. Изключва се единствено `report_provenance.report_id`. Проверяваните версии са `hypnotrust-studio-report/2` и `ht-report-provenance/1`.

`load_report_archive` приема съдържанието на JSON експорта. От корена се премахват `language`, `limitations` и `review_actions`, а от `findings[]` се премахва `explanation`. Научното поле `findings[].limitations`, метаданните и вложените измервания се запазват. Локализираните текстове се генерират от подготвеното съдържание при износ. Дублирани JSON ключове и невалидни константи се отхвърлят.

Вграденият идентификатор проверява съгласуваността на съдържанието. Отделно получен доверен идентификатор позволява сверка с известен документ. Удостоверяването на автор или източник изисква отделно доказателство, например цифров подпис.

| Код | Значение |
|---|---|
| `report_archive_unverifiable` | Липсва идентификатор, манифест или поддържана версия. Оригиналният архив се запазва без преиздаване на идентификатор. |
| `report_archive_invalid` | JSON или каноничното съдържание има невалиден формат. |
| `report_integrity_invalid_id` | Вграденият идентификатор е с невалиден формат. |
| `report_integrity_mismatch` | Преизчисленият идентификатор се различава от вградения. |
| `report_integrity_invalid_expected_id` | Отделно подаденият идентификатор е с невалиден формат. |
| `report_integrity_expected_mismatch` | Вграденият идентификатор съвпада със съдържанието, а отделно подаденият идентификатор се различава. |

```python
from pathlib import Path

from hypnotrust.studio.report import render_report
from hypnotrust.studio.report_integrity import load_report_archive

expected = Path("trusted-report-id.txt").read_text(encoding="utf-8").strip()
report = load_report_archive(Path("archived-report.json").read_bytes(), expected_report_id=expected)
output = render_report(report, "pdf", "bg", reproducible_pdf=True, expected_report_id=expected)
Path("verified-report.bg.pdf").write_bytes(output)
```

Валидният архив възстановява режима, измерванията и решенията от момента на изнасяне. Текущият преглед в приложението продължава да се подготвя от действащите решения. При обикновен PDF остава реалният UTC час на генериране. Байтова възпроизводимост на PDF е сравнена с изрично избран режим при еднаква среда.

## Изпълнени проверки

| Прогон | База | След корекцията |
|---|---|---|
| AUD‑R03 · отчети | 48 преминали, 1 находка, 0 неочаквани, изход 1 | 49 преминали, 0 находки, 0 неочаквани, изход 0 |
| AUD‑R03 · Workstation | 28 проверки в публикувания одит | 28 преминали |
| AUD‑R02 | Публикувани проверки на изолацията и регресиите | 93 проверки за изолация, 118 регресии, 7 за исторически валиден синтетичен план |
| AUD‑04 · двигател за преглед | Публикувани 27 проверки | 27 преминали |
| Архиви, изнесени на фиксираната база | 16 оригинални файла от фиксиран и текущ отчет на двата езика | 32 байтови сравнения с оригиналите за двата входни езика, двата изходни езика и четирите формата |

Архивът от базата има SHA‑256 идентификатор `82159fe450383cbc6dbcaa603abab6341dc3b8b5492304374bbf40668c8ffbbf` за фиксиран отчет и `f6c6f73b890ff4f5f366f52a84d9e9fcb01add5021d8d74e10f3ad1c93a5f309` за текущ. Сравненията са само със синтетични записи, в Windows с Python 3.12.10, Matplotlib 3.11.0, fontTools 4.69.1, NumPy 2.5.0 и pytest 9.2.0.

SHA‑256 на изпълнения `verify_reports.py` от AUD‑R03 е `5e8970d4d510271146608a6fb7ed269a177545ce9e3d1c7beba5e307fa6d780a`. Стартерът проверява оригиналния Git обект. В паметта задава целевия SHA и очаква точно `report_integrity_mismatch` за R03-F01. Другите одитни проверки се изпълняват с оригиналните очаквания. Пълната локална следа е в работната папка за доказателства HT-P3-010D.

```powershell
# От ht-p3-aud-r03, върху проверения одитен комит.
python -B audit/ht-p3-aud-r03/verify_reports.py

# От фиксираното базово копие.
python -B '../HT-P3-010D Evidence/archive_compatibility.py' capture '../HT-P3-010D Evidence'

# От поправения клон, с PYTHONPATH към корена и src.
python -B '../HT-P3-010D Evidence/archive_compatibility.py' verify '../HT-P3-010D Evidence'
python -B '../HT-P3-010D Evidence/replay_audit.py' reports
python -B '../HT-P3-010D Evidence/replay_audit.py' selection
python -B '../HT-P3-010D Evidence/replay_audit.py' r02 --mode isolation --checkout .
python -B '../HT-P3-010D Evidence/replay_audit.py' r02 --mode regressions --checkout .
python -B '../HT-P3-010D Evidence/replay_audit.py' r02 --mode historical --checkout .
python -B '../HT-P3-010D Evidence/replay_audit.py' 04-06 --audit 04
python -B -m compileall -q src/hypnotrust core app/app.py app/studio.py app/studio_ux.py tests/studio scripts
python -B -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
```

Пълният локален Studio CI набор премина с **288 теста и 10 подтеста**, 0 пропуснати и 2 наследени предупреждения за Cohen κ при един клас, за 187,62 s и с изход 0. Добавени са 22 теста за архивния договор. Проверката на синтаксиса също премина.

Независимото решение за приемане се взема от Scientific Auditor чрез HT-P3-AUD-R04.
