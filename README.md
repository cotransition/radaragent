# radaragent

Агентът "Радар" на CoTransition: чете публични новини и ги превръща в продажбени сигнали за CRM-а. За всяка
новина решава дали е за фирма или човек от CRM-а, кое задействащо събитие е (нов ръководител, финансиране,
сливане...), проверява правилата, смята приоритет P1/P2/P3 и пише повод за обаждане на български.

Отделен проект от CRM-а (`cotransition/crm`). Работи самостоятелно с демо данни; връзката с CRM-а е през
неговото MCP и е само за четене, докато не се даде `--write`. Кодът на CRM-а не се пипа.

## Как работи

```
новина ─► retrieve ─► classify ─► verify ─► score ─► write ─► commit (log_signal)
          (RAG по     (LLM:       (код:     (код:     (LLM:
          CRM-а)      кой и       правила)  P1/P2/P3) повод)
                      какво)          └──── reject ◄──┘
```

| Стъпка | Файл | Какво прави |
|---|---|---|
| retrieve | `src/radar_agent/retrieval.py` | Намира фирмите и хората от CRM-а в текста. Кирилица и латиница, alias-и, сайт. |
| classify | `prompts/classify.md` | Решава субекта и тригера или отказва (`no_match`, `ambiguous`, `no_trigger`, `private`). |
| verify | `src/radar_agent/verify.py` | Детерминистичните правила на CRM-а: източник, дата до 30 дни, каталог, дубликат, длъжност. |
| score | `src/radar_agent/priority.py` | Формулата за приоритет от CRM-а (`config/priority.yaml`). |
| write | `prompts/write_signal.md` | title, call_reason и първо изречение за съобщение. |
| commit | `src/radar_agent/graph.py` | Аргументите за `log_signal`. Пише само с `--write`. |

Графът е на LangGraph, трасировките и експериментите са в LangSmith.

Договорът на агента (обхват, роли, инструменти, нива на риск, ескалация) е в **`SPEC.md`**.

Всички данни в репото са измислени: фирмите, хората, новините и сайтовете (`.example`). Резултатите от
реални пускания остават локално (`out/`, `private/`) и не се качват.

## Структура

```
config/      каталог тригери, тежести за приоритета, правила на радара (YAML)
prompts/     промптовете, всеки във файл с версия; prompts/judges/ за LLM съдиите
rubrics/     рубриките: какво е "добро" (решение, текст на сигнала)
data/demo/   измислен CRM и примерна входяща кутия
data/world/  измисленият свят за синтетичните данни (facts.yaml, crm.json)
src/         агентът (graph, retrieval, verify, priority, permissions, tracing, digest, llm, crm портове, cli)
evals/       golden и синтетични набори, оценители, LLM съдия, runner-и, smoke отчет, error analysis
infra/       self-hosted Langfuse с ClickHouse (по избор)
tests/       pytest
docs/        продукт, архитектура, evals, решения, пътна карта
```

## Пускане

```bash
uv venv && uv pip install -e ".[dev]"      # или: python -m venv .venv && pip install -e ".[dev]"
cp .env.example .env                        # ключове по желание

radar run --inbox data/demo/inbox.yaml --today 2026-11-29     # без ключове: базова евристика
RADAR_LLM=openrouter radar run --inbox data/demo/inbox.yaml --today 2026-11-29

pytest                                      # тестове, без мрежа
python -m evals.smoke                       # 500 синтетични сценария + 150 пакета, покритие и срезове
python -m evals.synth.generate --llm        # синтетичният набор с естествен текст (нужен е ключ)
python -m evals.error_analysis.sample evals/reports/<report>.json --n 50   # таблица за open coding
python -m evals.run_local                   # golden set + release gate
RADAR_LLM=openrouter python -m evals.run_local --baseline --judge
python -m evals.run_langsmith run --prefix classify-v1        # експеримент в LangSmith
```

С истинския CRM (личен ключ `crm_...` от профила в CRM-а):

```bash
RADAR_CRM=mcp CRM_MCP_TOKEN=crm_... radar crm-check           # само чете
RADAR_CRM=mcp CRM_MCP_TOKEN=crm_... radar run --inbox inbox.yaml         # dry run
RADAR_CRM=mcp CRM_MCP_TOKEN=crm_... radar run --inbox inbox.yaml --write # записва сигнали
```

## Evals накратко

Подробно: `docs/03-evals.md`.

- **Golden dataset** (`evals/datasets/golden_v2.yaml`): 22 етикетирани новини, от тях 8 капана (съименник,
  лична новина, стара новина, дубликат, търсачка вместо източник, контакт без длъжност, без тригер, без запис).
- **Оценители в код** (`evals/evaluators.py`): решение, причина за отказ, тригер, субект, ниво на приоритет,
  precision и recall на записаните сигнали.
- **LLM съдия** (`evals/judge.py`) по рубриката `rubrics/call_reason.yaml`: двоично, критерий по критерий.
- **Release gate** (`evals/thresholds.yaml`): нов prompt или модел се пуска само ако минава праговете.
- **Базова линия**: евристиката без LLM. Ако LLM-ът не я бие ясно, не си струва цената.
