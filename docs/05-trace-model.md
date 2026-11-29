# Модел на трасировките

Едно пускане на радара за една новина е една трасировка. Схемата е еднаква в LangSmith и в локалните
отчети (`RadarResult.events`); Langfuse получава графа и LLM извикванията.

## Дърво

```
radar                                  run_type: chain   metadata: event_id, url, brain
├── retrieve                           chain             изход: candidates
├── classify                           chain
│   └── ChatOpenAI / ChatAnthropic     llm               metadata: prompt (classify@v1+<sha>), model
│       (или heuristic.classify)       chain
├── gate                               chain
│   └── event.escalated | event.invalid_record           ако има
├── verify                             chain
│   └── event.verify_reject            chain             reason, trigger, event_date
├── score                              chain             изход: priority (точки, ниво, разбивка)
├── write                              chain
│   └── ChatOpenAI / ChatAnthropic     llm               metadata: prompt (write_signal@v1+<sha>), model
├── commit                             chain
│   └── crm.log_signal                 tool              само с --write
└── reject                             chain             при отказ (вместо score/write/commit)

извън пускането (snapshot):
crm.search_companies | crm.search_contacts | crm.list_signals      tool
event.permission_denied                                             при отказ на права
```

## Атрибути

| Атрибут | Къде | Защо |
|---|---|---|
| `event_id`, `url` | корен | връзка с dataset-а и с новината |
| `brain` | корен | heuristic или доставчик:модел; сравнение на експерименти |
| `prompt` = `име@vN+sha12` | всяко LLM извикване | версията казва какво искахме; хешът хваща промяна без нова версия |
| `model` | всяко LLM извикване | цена и сравнение |
| `crm_tool` | tool spans | кои извиквания към CRM-а, с какви аргументи, колко време |
| `radar_event` | event spans | филтриране на отказите и ескалациите |

## Събития

| Събитие | Кога | Полета |
|---|---|---|
| `escalated` | `ambiguous` или увереност под прага | `reason`, `confidence`, `trigger` |
| `invalid_record` | моделът избира запис извън кандидатите | `contact_id`, `company_id` |
| `verify_reject` | правило в код отказва | `reason`, `trigger`, `event_date` |
| `permission_denied` | инструмент извън нивото на риск | `tool`, `tier`, `reason` |

## Включване

```bash
# LangSmith (cloud)
export LANGSMITH_TRACING=true LANGSMITH_API_KEY=... LANGSMITH_PROJECT=radaragent

# Langfuse (self-hosted, с ClickHouse)
docker compose -f infra/langfuse/docker-compose.yml up -d     # http://localhost:3000
pip install -e ".[langfuse]"
export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_HOST=http://localhost:3000
```

Двете могат да са включени едновременно. Langfuse получава LangChain callbacks (графът и LLM извикванията);
tool и event spans са в LangSmith и в `RadarResult.events`.

## Защо така

- **Хеш на промпта, не само версия:** версията е обещание, хешът е факт. Тест (`prompts.lock.json`) не
  пуска промяна на текста без нова версия.
- **Отказите са събития, не само крайно състояние:** при error analysis търсим "защо", а то е в събитието.
- **Tool spans за CRM-а:** когато агентът стане по-бавен или по-скъп, причината често е в данните, не в модела.
