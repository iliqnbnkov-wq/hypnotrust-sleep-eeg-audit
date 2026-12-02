"""Bilingual (EN / BG) biomedical workstation vocabulary extending studio.i18n."""

from __future__ import annotations

from hypnotrust.studio.i18n import MESSAGES as BASE_MESSAGES

UX_MESSAGES: dict[str, tuple[str, str]] = {
    "ux_consolidated_groups": ("Consolidated groups", "Групирани находки"),
    "review_conflict": ("Another decision was saved. Check the latest review and submit again.",
                        "Записано е друго решение. Прегледайте последната версия и опитайте отново."),
    "review_context_stale": ("The source revisions changed. Save a fresh selection in Findings.",
                             "Версиите на източниците са променени. Запазете нов избор в „Находки“."),
    "ux_clipped": ("outside scale", "извън скалата"),
    "ux_inspector": ("Signal Inspector · raw samples", "Инспектор на сигнала · оригинални семпли"),
    "ux_sample_pair": ("Cursors A and B · sample indices in window", "Курсори A и B · индекси на пробите в прозореца"),
    # Navigation groups & pages
    "nav_workspace": ("Workspace", "Работно пространство"),
    "nav_signal_analysis": ("Signal Analysis", "Сигнален анализ"),
    "nav_research": ("Research", "Изследвания"),
    "nav_system": ("System", "Система"),
    "overview": ("Overview", "Общ преглед"),
    "participants": ("Participants", "Участници"),
    "registry": ("Recording Library", "Библиотека със записи"),
    "datasets": ("Dataset Management", "Управление на набори"),
    "lab": ("EEG Laboratory", "ЕЕГ лаборатория"),
    "sleep": ("Sleep Architecture", "Архитектура на съня"),
    "quality": ("Signal Quality", "Качество на сигнала"),
    "deviations": ("Statistical Deviations", "Статистически отклонения"),
    "findings": ("Findings", "Находки"),
    "reliability": ("Reliability", "Надеждност"),
    "analytics": ("Cohort Analytics", "Кохортен анализ"),
    "transitions": ("Transition Explorer", "Изследовател на преходи"),
    "breathing": ("Respiratory Research", "Респираторни изследвания"),
    "biomarkers": ("EEG Biomarkers", "ЕЕГ биомаркери"),
    "report": ("Reports", "Отчети"),
    "settings": ("Settings", "Настройки"),
    "docs": ("Documentation", "Документация"),

    # Top bar & status bar
    "ux_brand_sub": ("Biomedical Research Workstation", "Работна станция за биомедицински изследвания"),
    "ux_coverage": ("Recording Coverage", "Покритие на записа"),
    "ux_status": ("Status", "Статус"),
    "ux_theme": ("Theme", "Тема"),
    "ux_light": ("Light", "Светла"),
    "ux_dark": ("Dark", "Тъмна"),
    "ux_evidence_panel": ("Evidence panel", "Панел с доказателства"),
    "ux_show_evidence": ("Show evidence", "Покажи доказателствата"),
    "ux_hide_evidence": ("Hide evidence", "Скрий доказателствата"),
    "ux_no_active_record": ("No active recording selected", "Няма избран активен запис"),
    "ux_status_window": ("Window", "Прозорец"),
    "ux_status_fs": ("Sampling", "Дискретизация"),
    "ux_status_channels": ("Channels", "Канали"),
    "ux_status_analysis": ("Analyses", "Анализи"),
    "ux_status_source": ("Data source", "Източник на данни"),
    "ux_unavailable": ("Unavailable", "Неналично"),
    "ux_real_research": ("Imported Research", "Импортирани изследвания"),
    "ux_synthetic_demo": ("Synthetic Demo", "Синтетична демонстрация"),
    "ux_experimental_proto": ("Experimental Prototype", "Експериментален прототип"),
    "ux_ready": ("Ready", "Готов"),
    "ux_pending_reviews": ("Pending review ({count})", "За преглед ({count})"),
    "ux_annotations_ok": ("Annotations present", "Налични анотации"),
    "ux_no_annotations_short": ("No hypnogram", "Без хипнограма"),

    # Evidence panel
    "ux_selected_event": ("Selected event", "Избрано събитие"),
    "ux_time_interval": ("Time interval", "Времеви интервал"),
    "ux_measured_value": ("Measured value", "Измерена стойност"),
    "ux_reference_value": ("Reference / baseline", "Референция / база"),
    "ux_detection_method": ("Detection method", "Метод на откриване"),
    "ux_supporting_evidence": ("Supporting evidence", "Подкрепящи доказателства"),
    "ux_limitations_label": ("Scientific limitations", "Научни ограничения"),
    "ux_no_event_selected": ("Select a finding, event, or epoch to inspect supporting evidence.", "Изберете находка, събитие или епоха за преглед на доказателствата."),

    # Overview workstation
    "ux_avail_hours": ("Available recording hours", "Налични часове записи"),
    "ux_actual_coverage": ("Actual analyzed coverage", "Реално анализирано покритие"),
    "ux_pending_workflows": ("Pending analyses", "Предстоящи анализи"),
    "ux_findings_awaiting": ("Findings awaiting review", "Находки за преглед"),
    "ux_dataset_composition": ("Dataset composition", "Състав по набори данни"),
    "ux_research_limitations": ("Research scope & limitations", "Изследователски обхват и ограничения"),
    "ux_limit_banner": ("Research proof of concept — not a clinically validated diagnostic device. Reported metrics reflect only analyzed intervals in the selected local registry.", "Изследователски прототип — не е клинично валидирано диагностично изделие. Показателите отразяват само анализираните интервали в избрания локален регистър."),
    "ux_load_demo_cta": ("Load synthetic demonstration recordings", "Зареди синтетични демонстрационни записи"),

    # Participants & Recording Library
    "ux_night_info": ("Night", "Нощ"),
    "ux_annotations_avail": ("Annotations", "Анотации"),
    "ux_import_status": ("Import", "Импорт"),
    "ux_review_progress": ("Review progress", "Напредък по прегледа"),
    "ux_page_info": ("Showing {start}–{end} of {total}", "Показани {start}–{end} от {total}"),
    "ux_page": ("Page", "Страница"),
    "ux_page_size": ("Rows per page", "Редове на страница"),
    "ux_select_active": ("Activate selected recording", "Активирай избрания запис"),

    # EEG Laboratory
    "ux_window_preset": ("Time window", "Времеви прозорец"),
    "ux_jump_time": ("Jump to timestamp (s)", "Прескочи към време (s)"),
    "ux_jump_go": ("Go", "Към"),
    "ux_jump_finding": ("Jump to finding", "Прескочи към находка"),
    "ux_trace_mode": ("Trace display", "Изглед на сигнала"),
    "ux_trace_raw": ("Raw", "Оригинал"),
    "ux_trace_filtered": ("Filtered", "Филтриран"),
    "ux_trace_overlay": ("Raw + Filtered", "И двата"),
    "ux_scale_preset": ("Amplitude scale", "Амплитудна скала"),
    "ux_scale_auto": ("Auto", "Автоматична"),
    "ux_channel_visibility": ("Visible channels", "Видими канали"),
    "ux_navigator_strip": ("Full-recording navigator & current window", "Навигатор на целия запис и текущ прозорец"),
    "ux_downsample_warning": ("Display envelope uses min-max decimation when samples exceed 3,200 points; spectral and quality calculations use every raw sample in the interval.", "Графичната обвивка използва min-max редукция над 3200 точки; спектралните и качествените изчисления използват всички оригинални проби."),
    "ux_zoom_pan_hint": ("Drag on traces to box-zoom or select Pan in the plot toolbar; double-click to reset.", "Плъзнете по сигналите за увеличение или изберете Pan; двоен клик нулира."),

    # Sleep Architecture
    "ux_compare_ref_pred": ("Overlay reference vs. predicted", "Сравни референтни и предсказани"),
    "ux_reference_stages": ("Reference annotations", "Референтни анотации"),
    "ux_predicted_stages": ("Model predictions", "Предсказания на модела"),
    "ux_stage_distribution": ("Stage distribution", "Разпределение по стадии"),
    "ux_jump_epoch": ("Inspect selected epoch in EEG Lab", "Провери избраната епоха в ЕЕГ лабораторията"),

    # Findings Workspace (Codex HT-P3-004 contract)
    "ux_findings_source": ("Findings source", "Източник на находки"),
    "ux_live_registry": ("Live registry findings", "Находки от локалния регистър"),
    "ux_synthetic_fixture": ("Synthetic contract fixture (HT-P3-004)", "Синтетичен образец по договор (HT-P3-004)"),
    "ux_review_budget": ("Review budget", "Бюджет за преглед"),
    "ux_budget_top_10": ("Top 10", "Топ 10"),
    "ux_budget_top_25": ("Top 25", "Топ 25"),
    "ux_budget_top_50": ("Top 50", "Топ 50"),
    "ux_budget_top_100": ("Top 100", "Топ 100"),
    "ux_budget_pct_10": ("Top 10%", "Топ 10%"),
    "ux_budget_pct_25": ("Top 25%", "Топ 25%"),
    "ux_budget_all": ("All findings", "Всички находки"),
    "ux_search_findings": ("Search findings (channel, method, ID)", "Търси находки (канал, метод, код)"),
    "ux_prev_finding": ("Previous finding", "Предишна находка"),
    "ux_next_finding": ("Next finding", "Следваща находка"),
    "ux_priority_note": ("Review priority orders technical inspection workload — it is not a clinical severity or diagnostic score.", "Приоритетът за преглед подрежда техническата проверка — не е клинична тежест или диагноза."),
    "ux_workflow_ribbon": ("Workflow: Recording → Finding → Supporting signals → Explanation → Expert review", "Работен поток: Запис → Находка → Подкрепящи сигнали → Обяснение → Експертен преглед"),

    # Respiratory Workspace (Claude HT-P3-005 contract)
    "ux_resp_mode": ("Signal source", "Източник на сигнали"),
    "ux_resp_live": ("Active recording channels", "Канали от активния запис"),
    "ux_resp_fixture": ("Synthetic PSG respiratory fixture (HT-P3-005)", "Синтетичен респираторен PSG образец (HT-P3-005)"),
    "ux_resp_expert_events": ("Expert respiratory annotations (Reference)", "Експертни респираторни анотации (Референция)"),
    "ux_resp_candidate_events": ("Experimental candidate detections (Prototype)", "Експериментални кандидат-събития (Прототип)"),
    "ux_resp_desat": ("Oxygen desaturation & SpO2", "Кислородна десатурация и SpO2"),
    "ux_resp_missing_intervals": ("Missing signal & artifact intervals", "Липсващи сигнали и артефакти"),
    "ux_resp_disclaimer": ("Frontend presentation prototype only. Not an operational or validated respiratory event detector. Clinical AHI is intentionally not calculated from experimental detections.", "Фронтенд прототип за представяне. Не е оперативен или валидиран респираторен детектор. Клиничен AHI умишлено не се изчислява от експериментални детекции."),
    "ux_channel_availability": ("Channel availability matrix", "Матрица за наличност на каналите"),

    # EEG Biomarkers
    "ux_biomarker_disclaimer": ("Exploratory quantitative EEG metrics for research inspection only. Not validated for individual diagnostic or Alzheimer's disease prediction.", "Експлораторни количествени ЕЕГ показатели само за изследователски преглед. Не са валидирани за индивидуална диагноза или прогноза на болест на Алцхаймер."),
    "ux_participant_comparison": ("Exploratory participant comparison (Synthetic benchmark)", "Експлораторно сравнение на участници (Синтетичен ориентир)"),

    "ux_mode": ("Workstation mode", "Режим на работното пространство"),
    "ux_mode_research": ("Research", "Изследвания"),
    "ux_mode_signal": ("Signal", "Сигнал"),
    "ux_mode_review": ("Review", "Преглед"),
    "ux_mode_report": ("Report", "Отчет"),
    "ux_focus_enter": ("Focus mode", "Режим на фокус"),
    "ux_focus_exit": ("Exit focus", "Изход от фокус"),
    "ux_navigate_recording": ("Window position (seconds from recording start)", "Позиция на прозореца (секунди от началото на записа)"),
    "ux_signal_controls": ("Signal and navigation controls", "Контроли за сигнал и навигация"),
    "ux_measurement": ("Measurement", "Измерване"),
    "ux_channel_scales": ("Channel scales", "Скали на каналите"),
    "ux_channel_scale_help": ("Enter the symmetric ± amplitude limit in each channel’s unit. Use 0 for automatic scaling.", "Въведете симетрична граница ± в единицата на всеки канал. Използвайте 0 за автоматична скала."),
    "ux_cursor": ("Cursor", "Курсор"),
    "ux_cursor_a": ("Cursor A sample", "Семпъл за курсор A"),
    "ux_cursor_b": ("Cursor B sample", "Семпъл за курсор B"),
    "ux_cursor_help": ("Original recording samples {first}–{last} (zero-based). Both endpoints are included in RMS and peak-to-peak.", "Оригинални семпли {first}–{last} (номерация от нула). RMS и размахът включват двата края."),
    "ux_amplitude": ("Amplitude", "Амплитуда"),
    "ux_delta_amplitude": ("Δ amplitude", "Δ амплитуда"),
    "ux_abs_peak": ("Absolute peak", "Абсолютен пик"),
    "ux_peak_to_peak": ("Peak-to-peak", "Размах"),
    "ux_focus_epoch": ("Focus epoch", "Покажи епоха"),
    "ux_open_signal_window": ("Open current signal window", "Отвори текущия сигнален прозорец"),

    # Reports
    "ux_report_sections": ("Report sections", "Секции на отчета"),
    "ux_sec_coverage": ("Analysis coverage & provenance", "Покритие на анализа и произход"),
    "ux_sec_hypnogram": ("Hypnogram & stage distribution", "Хипнограма и разпределение по стадии"),
    "ux_sec_findings": ("Selected & prioritized findings", "Избрани и приоритизирани находки"),
    "ux_sec_evidence": ("Evidence signal previews", "Сигнални прегледи на доказателствата"),
    "ux_sec_limits": ("Scientific limitations", "Научни ограничения"),
    "ux_report_preview": ("Structured report preview", "Преглед на структурирания отчет"),
}


def ux_translate(language: str, key: str, **values) -> str:
    lang = "bg" if language == "bg" else "en"
    pair = UX_MESSAGES.get(key) or BASE_MESSAGES.get(key)
    text = pair[int(lang == "bg")] if pair else key
    return text.format(**values) if values else text
