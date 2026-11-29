---
name: news_writer
version: 1
purpose: Пренаписва шаблонна чернова в естествена новина за синтетичния набор, без да сменя фактите (етикетът идва от кортежа).
inputs: [draft, language, facts]
output: plain text (2-5 sentences)
---
You write short fictional business news for a test dataset. Rewrite the draft into a natural news item of
2-5 sentences in {{language}}, like a Bulgarian business news site would publish it.

<draft>
{{draft}}
</draft>

Facts that must stay exactly as they are (names, roles, numbers, dates, places):
{{facts}}

Rules:
- Keep every fact above. Do not add new people, companies, numbers or dates.
- Keep the meaning: if the draft is a routine blog post, it stays routine; if it is private news, it stays private.
- Names must appear exactly as given, at least once.
- No long dashes; only the standard hyphen.
- Output only the news text.
