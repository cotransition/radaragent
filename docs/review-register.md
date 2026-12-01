# Регистър на прегледите

Решени находки от независимите прегледи, за да не се отварят наново. Един ред за всяко ACCEPT или TODO и за
FIX NOW, който решава въпрос на дизайна. Находка оттук се вдига отново само с `NEW EVIDENCE:` (нов вход,
падащ тест или нов път в кода); иначе е `ACCEPT settled`. Правила: skill `review-triage` на плъгина
cotransition-factory. Най-новите са последни.

| Дата | Задача, кръг, находка | Файл или област | Находка | Решение | Доказателство |
|---|---|---|---|---|---|
| 2026-12-01 | RA-014 r1 F1 | src/radar_agent/graph.py (gate, name_only_match) | new_role без стария работодател от CRM-а отива за преглед, не в CRM-а | ACCEPT owner decision (опашка към собственика) | сигналът е в опашката, не е загубен; a11 показва защо правилото е нужно |
| 2026-12-01 | RA-014 r1 F2 | config/radar.yaml (injection_patterns) | шаблоните хващат обикновени новини | FIX NOW | test_injection_markers_leave_ordinary_news_alone |
| 2026-12-01 | RA-014 r1 F3 | src/radar_agent/crm/fixture.py | дубликат във fixture без 30-дневния прозорец | FIX NOW | test_fixture_crm_answers_duplicate_like_the_crm |
| 2026-12-01 | RA-014 r1 F4 | src/radar_agent/verify.py (url_key) | невалиден порт хвърля ValueError | FIX NOW | test_url_key_same_source |
| 2026-12-01 | RA-014 r1 F7 | src/radar_agent/verify.py (is_blocked_host) | поддомейни като cloud.google.com/blog стават bad_source | ACCEPT valid design | CRM фирмите не публикуват в поддомейни на търсачки |
| 2026-12-01 | RA-014 r1 F8 | evals/evaluators.py (LLM_REASONS) | ambiguous от кода се брои като classify_miss | TODO → RA-013 (out of the task's scope) | първият провален етап ще го отдели като gate |
| 2026-12-01 | RA-014 r1 F9 | граф, CLAUDE.md | вратата с LLM мозъка не е пусната | TODO → координатор (production or external system: няма ключ в сесията) | няма OPENROUTER_API_KEY |
