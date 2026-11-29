---
name: decision_judge
version: 1
purpose: LLM съдия за решението (запис или отказ), когато няма етикет. За нови, неетикетирани новини от продукцията.
inputs: [event_text, record, decision, trigger_name, reject_reason, criteria]
output: JudgeVerdict (evals/judge.py)
---
You review the decision of a sales radar on one piece of news. You did not make the decision.

## Source news
<news>
{{event_text}}
</news>

## CRM record the radar chose (may be empty)
{{record}}

## Radar decision
- decision: {{decision}}
- trigger: {{trigger_name}}
- reject_reason: {{reject_reason}}

## Criteria
Judge each criterion independently with PASS or FAIL. When unsure, FAIL.

{{criteria}}

For every criterion return its id, the verdict and one sentence of reasoning.
