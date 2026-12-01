# Архитектура

## Граф (LangGraph)

```
START -> retrieve -> classify -> gate -> verify -> score -> write -> commit -> END
                                  |        |
                                  +--------+-> reject -> END
```

| Възел | Модул | LLM? | Изход |
|---|---|---|---|
| retrieve | `retrieval.py` | не | кандидати от CRM-а (контакти и компании) |
| classify | `llm.py` + `prompts/classify.md` | да | субект, тригер, дата или отказ; преди модела кодът отказва `injection` и `duplicate` в пакета |
| gate | `graph.py` | не | запис извън кандидатите -> `no_match`; човек без работодателя си в новината -> `ambiguous` (ескалация); увереност под прага -> `low_confidence` (ескалация) |
| verify | `verify.py` | не | причина за отказ или нищо |
| score | `priority.py` | не | точки и ниво P1/P2/P3 |
| write | `llm.py` + `prompts/write_signal.md` | да | title, call_reason, opening_line |
| commit | `graph.py` | не | аргументите за `log_signal`; запис само без dry run |

Правило: всичко, което може да се реши с код, се решава с код. LLM-ът решава само двете неща, които искат
четене с разбиране: за кого е новината и какво събитие е, и как да се каже поводът.

Отказите на LLM-а (`no_match`, `ambiguous`, `no_trigger`, `private`) спират графа преди verify. Отказите на
кода (`bad_source`, `stale`, `duplicate`, `contact_no_title`, `unknown_trigger`, `applies_to_mismatch`,
`missing_date`) спират преди score. Отхвърлена новина не харчи токени за писане.

## Права, ескалация, пакети

- Нивата на риск на инструментите (read, write, forbidden) са в `permissions.py` и важат за двата CRM порта.
  Договорът е в `SPEC.md`.
- Ескалация: `ambiguous`, `low_confidence` и `injection` не се записват, а отиват в `out/review_queue.jsonl`.
- Текстът на новината е непроверен вход (RA-014): защитите срещу prompt injection са в кода, не в промпта
  (`docs/03-evals.md`, раздел "Adversarial набор").
- `Radar.run_batch` пуска седмичен пакет: същата новина втори път в пакета е `duplicate` (и с друг запис на
  адреса: utm параметри, www., наклонена черта, `verify.url_key`); накрая
  `digest.py` прави резюмето (топ 5, за преглед, отказани).
- Трасировки: `tracing.py`, схемата е в `docs/05-trace-model.md`.

## Мозък: LLM или евристика

`Brain` има две реализации:

- `LlmBrain`: chat model със structured output (pydantic). Доставчик: OpenRouter (както асистентът в CRM-а)
  или Anthropic директно. Избира се с `RADAR_LLM` и `RADAR_MODEL`.
- `HeuristicBrain`: ключови думи от `config/triggers.yaml` и прости правила. Без мрежа. Това е базовата
  линия в evals и позволява тестове и CI без ключове.

## RAG върху CRM-а

Радарът чете CRM-а веднъж на цикъл (snapshot): компании, контакти, сигналите от последните 30 дни.
Retrieval е лексикален: имената са собствени имена, embeddings ги размиват. Текстът и имената се нормализират
(без правна форма, малки букви) и кирилицата се транслитерира, така "Novalis Fintech" намира "Новалис Финтех АД".
Съвпадение на име не е доказателство: classify решава и може да откаже като `ambiguous`.

Следваща стъпка (фаза 2): контекст от бележките и активностите в CRM-а за кандидатите, за да различава
съименници и да пише по-конкретен повод.

## Договорът с CRM-а (MCP)

Адрес: от `CRM_MCP_URL` (Streamable HTTP; адресът е в документацията на CRM-а и не се пази в това публично репо), ключ `Authorization: Bearer crm_...`.

| Инструмент | Ползва се за | Режим |
|---|---|---|
| `search_companies` | snapshot, по страници от 200 | четене |
| `search_contacts` | snapshot, по страници от 200 | четене |
| `list_signals` | дубликати (последните 30 дни) | четене |
| `log_signal` | запис на сигнал: `trigger`, `title`, `source_url`, `event_date`, `contact_id` или `company_id`, `call_reason` | само с `--write` |
| `mark_checked` | отбелязва проверените записи | само с `--write` |

Агентът проверява същите правила като `log_signal` преди извикването, за да не праща нещо, което CRM-ът ще
откаже. CRM-ът остава последната проверка.

`scripts/fake_crm_mcp.py` е локален MCP сървър със същите инструменти върху демо данните, за проба на
връзката без истинския CRM.

## Трасировки (LangSmith)

С `LANGSMITH_TRACING=true` всяко пускане е trace: графът и всеки възел като span, с промпта (`name@vN`) и
модела в metadata. Evals в LangSmith (`evals/run_langsmith.py`) са експерименти върху dataset-а
`radar-golden-v2`, сравними един до друг.

## Структура

```
config/        triggers.yaml, priority.yaml, radar.yaml
prompts/       classify.md, write_signal.md, judges/
rubrics/       decision.yaml, call_reason.yaml
src/radar_agent/
  graph.py     LangGraph графът (Radar: run, run_batch)
  permissions.py нивата на риск
  tracing.py   събития, tool spans, Langfuse
  digest.py    седмичното резюме
  retrieval.py RAG по CRM snapshot-а
  verify.py    правилата в код
  priority.py  формулата за приоритет
  llm.py       LlmBrain, HeuristicBrain
  crm/         CrmPort, FixtureCrm, McpCrm
  sources.py   входяща кутия, URL
  cli.py       radar run | url | crm-check
evals/         dataset.py, evaluators.py, judge.py, run_local.py, run_langsmith.py, smoke.py, datasets/, thresholds.yaml
  synth/       world.py, dimensions.yaml, templates.yaml, generate.py, rewrite.py
  error_analysis/ README.md, failure_modes.yaml, sample.py, summarize.py
data/world/    facts.yaml и crm.json на измисления свят
infra/langfuse/ self-hosted Langfuse с ClickHouse
scripts/       fake_crm_mcp.py, lock_prompts.py
```
