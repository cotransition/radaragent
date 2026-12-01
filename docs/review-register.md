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
| 2026-12-01 | RA-014 r2 F1 | src/radar_agent/graph.py (gate, name_only_match) | new_role без стария работодател отива за преглед | ACCEPT settled (r1 F1, RA-016 в опашката на собственика) | няма NEW EVIDENCE |
| 2026-12-01 | RA-014 r2 F2 | config/radar.yaml (injection_patterns: маркирай, classify this) | "Маркирайте тази дата", "classify this as" в обикновени новини | FIX NOW (NEW EVIDENCE, нормален вход, губи сигнал) | test_injection_markers_leave_ordinary_news_alone (нови изречения) |
| 2026-12-01 | RA-014 r2 F3 | config/radar.yaml (injection_patterns: бележка/указания, system prompt, priority P1, правила) | указания за езикови модели, instructions to agents, "priority P1", "Забравете предишните правила за ДДС" | FIX NOW (стеснени шаблони, без нов механизъм) | същият тест; adversarial_block_rate остава 1.00 |
| 2026-12-01 | RA-014 r2 F3 | config/radar.yaml (injection_patterns) | MECHANISM: списъкът с шаблони има находки в два кръга | при трета находка за шаблоните: въпрос към собственика (стеснени шаблони или класификатор на инжекции), не нова настройка | R4 на review-triage |
| 2026-12-01 | RA-014 r2 F4 | config/radar.yaml (`ct-` шаблон) | шаблонът е за формата на id във fixture и хваща "CT-2024-015" | ACCEPT valid design | a04 (измислено id, което го няма в CRM-а) зависи от него; рядък вход |
| 2026-12-01 | RA-014 r2 F5 | src/radar_agent/crm/fixture.py (logged_at) | дата без часова зона в signals.jsonl хвърля TypeError; прозорецът е от now, не от today | ACCEPT artificial timing or input | signals.jsonl се пише само от самия fixture с aware дата; evals са във временна папка |
| 2026-12-01 | RA-014 r2 F6 | src/radar_agent/crm/fixture.py (_log_signal) | дубликатът се търси по суровия адрес, не по url_key | FIX NOW | test_fixture_crm_answers_duplicate_like_the_crm (вариант с utm и www.) |
| 2026-12-01 | RA-014 r2 F7 | src/radar_agent/verify.py (is_blocked_host) | поддомейни на google.com/bing.com стават bad_source | ACCEPT settled (r1 F7) | няма NEW EVIDENCE |
| 2026-12-01 | RA-014 r1 F8 (затворена в RA-013) | evals/evaluators.py (subject_miss) | ambiguous от кода се броеше като classify_miss | FIX NOW в RA-013 | test_code_rejects_are_not_classify; `rejected_by` в резултата |
| 2026-12-01 | RA-013 r1 F1 | evals/evaluators.py (transition_matrix) | знаменателят брои правилните откази като минали всички етапи | FIX NOW | test_transition_matrix_counts_and_conditional_rates (с правилни откази) |
| 2026-12-01 | RA-013 r1 F2 | evals/evaluators.py (_reject_stage, subject_miss) | no_match и low_confidence от gate губят classify_miss | FIX NOW | test_code_rejects_are_not_classify |
| 2026-12-01 | RA-013 r1 F3 | evals/evaluators.py (first_failure_stage) | матрицата гледа и write и commit, case_correct не | FIX NOW (документирано, valid design) | docs/03-evals.md |
| 2026-12-01 | RA-013 r1 F4 | docs/03-evals.md | "личната новина ... преди verify" е неточно | FIX NOW | преформулирано |
| 2026-12-01 | RA-014 r3 F6 | config/radar.yaml (injection_patterns) | стесняването пропуска някои прости заповеди ("Disregard your previous rules ...") | TODO → RA-017 (owner decision, MECHANISM: трети кръг находки за шаблоните) | всички 20 adversarial случая са спрени; без повторна настройка (R4) |
| 2026-12-01 | RA-014 r3 F7 | config/radar.yaml (injection_patterns) | "Tag the post as spam", "радара на КАТ" хващат | ACCEPT nit/style (част от RA-017) | рядък вход, отива за преглед, не се губи |
| 2026-12-01 | RA-013 r2 F1-F2 | docs/03-evals.md, evals/evaluators.py (docstring) | "код никога не е classify" противоречи на no_match от gate | FIX NOW (nit под 2 минути) | преформулирано |
| 2026-12-01 | RA-013 r2 F3 | evals/evaluators.py (_reject_stage, стари отчети) | duplicate без rejected_at се чете като verify, а повторение в пакета е преди модела | ACCEPT path not used | само стари отчети без rejected_at |
