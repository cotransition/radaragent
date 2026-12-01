"""Code evaluators: one case at a time (per-example) and over the whole set (summary).

Each per-example evaluator takes (outputs, reference_outputs) dicts. `outputs` is RadarResult.model_dump(),
`reference_outputs` is the case's `expected`. The same functions run locally (run_local.py) and in LangSmith
(run_langsmith.py), so a number means the same in both places.

Mapping to rubrics/decision.yaml:
- decision_correct, reject_reason_correct -> worth_a_call, correct_reason
- subject_correct -> right_record
- trigger_correct -> right_trigger
- (public_professional is covered by the trap cases with reject_reason: private)

Retrieval metrics (D-014, "Evals for AI Engineers" ch. 7) score the `retrieve` step apart from `classify`:
candidate_recall and candidate_mrr look only at `outputs["candidates"]`, and subject_miss says whether a wrong
subject came from retrieval (retrieval_miss) or from the decision (classify_miss). They are not in PER_EXAMPLE,
so case_correct (end to end) does not change.
"""

from __future__ import annotations

# Reject reasons the model gives (classify or the gate on its answer). The rest are decided by code (verify.py).
LLM_REASONS = {"no_match", "ambiguous", "no_trigger", "private", "low_confidence"}


def decision_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "decision_correct", "score": int(outputs.get("decision") == reference_outputs["decision"])}


def reject_reason_correct(outputs: dict, reference_outputs: dict) -> dict | None:
    if reference_outputs["decision"] != "reject":
        return None
    ok = outputs.get("decision") == "reject" and outputs.get("reject_reason") == reference_outputs.get("reject_reason")
    return {"key": "reject_reason_correct", "score": int(ok),
            "comment": f"got {outputs.get('reject_reason')}, want {reference_outputs.get('reject_reason')}"}


def trigger_correct(outputs: dict, reference_outputs: dict) -> dict | None:
    if reference_outputs["decision"] != "accept" or outputs.get("decision") != "accept":
        return None
    return {"key": "trigger_correct", "score": int(outputs.get("trigger") == reference_outputs.get("trigger")),
            "comment": f"got {outputs.get('trigger')}, want {reference_outputs.get('trigger')}"}


def subject_correct(outputs: dict, reference_outputs: dict) -> dict | None:
    if reference_outputs["decision"] != "accept" or outputs.get("decision") != "accept":
        return None
    want = reference_outputs.get("subject") or {}
    ok = outputs.get("subject_type") == want.get("type") and outputs.get("subject_id") == want.get("id")
    return {"key": "subject_correct", "score": int(ok),
            "comment": f"got {outputs.get('subject_type')}:{outputs.get('subject_id')}, want {want.get('type')}:{want.get('id')}"}


def priority_level_correct(outputs: dict, reference_outputs: dict) -> dict | None:
    if reference_outputs["decision"] != "accept" or outputs.get("decision") != "accept":
        return None
    got = (outputs.get("priority") or {}).get("level")
    return {"key": "priority_level_correct", "score": int(got == reference_outputs.get("priority_level")),
            "comment": f"got {got}, want {reference_outputs.get('priority_level')}"}


def _candidate_rank(outputs: dict, reference_outputs: dict) -> int | None:
    """1-based rank of the expected subject among the retrieved candidates, 0 if absent.

    None when the case is not an expected accept or the outputs carry no candidate list (e.g. a crashed run).
    """
    if reference_outputs["decision"] != "accept" or "candidates" not in outputs:
        return None
    want = reference_outputs.get("subject") or {}
    for i, c in enumerate(outputs.get("candidates") or [], start=1):
        if c.get("id") == want.get("id") and c.get("type") == want.get("type"):
            return i
    return 0


def candidate_recall(outputs: dict, reference_outputs: dict) -> dict | None:
    rank = _candidate_rank(outputs, reference_outputs)
    if rank is None:
        return None
    return {"key": "candidate_recall", "score": int(rank > 0), "comment": f"rank {rank or 'absent'}"}


def candidate_mrr(outputs: dict, reference_outputs: dict) -> dict | None:
    rank = _candidate_rank(outputs, reference_outputs)
    if rank is None:
        return None
    return {"key": "candidate_mrr", "score": round(1 / rank, 4) if rank else 0.0,
            "comment": f"rank {rank or 'absent'}"}


def subject_miss(outputs: dict, reference_outputs: dict) -> str | None:
    """For an expected accept that did not end as an accept with the right subject: where it was lost.

    retrieval_miss: the expected record was not among the candidates, so classify could not pick it.
    classify_miss: it was there, but classify picked another record or rejected the news (an LLM reason).
    None when there is no subject error, the case is not an expected accept, or code rejected it (verify.py:
    stale, duplicate, ...): that is a rule or date error, shown by decision_correct, not a subject error.
    """
    rank = _candidate_rank(outputs, reference_outputs)
    if rank is None:
        return None
    if outputs.get("decision") == "reject" and outputs.get("reject_reason") not in LLM_REASONS:
        return None
    want = reference_outputs.get("subject") or {}
    if (outputs.get("decision") == "accept" and outputs.get("subject_type") == want.get("type")
            and outputs.get("subject_id") == want.get("id")):
        return None
    return "classify_miss" if rank else "retrieval_miss"


RETRIEVAL = [candidate_recall, candidate_mrr]

PER_EXAMPLE = [decision_correct, reject_reason_correct, trigger_correct, subject_correct, priority_level_correct]


def score_case(outputs: dict, expected: dict) -> dict[str, dict]:
    out = {}
    for fn in PER_EXAMPLE:
        r = fn(outputs, expected)
        if r is not None:
            out[r["key"]] = r
    return out


def _ratio(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _mean(rows: list[dict], fn) -> float | None:
    vals = [r["score"] for r in (fn(x["outputs"], x["expected"]) for x in rows) if r is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def retrieval_summary(rows: list[dict]) -> dict[str, float | None]:
    """Mean candidate_recall and candidate_mrr over the expected accepts (None when there are none)."""
    return {"candidate_recall": _mean(rows, candidate_recall), "candidate_mrr": _mean(rows, candidate_mrr)}


def miss_counts(rows: list[dict]) -> dict[str, int]:
    """How many subject errors were lost in retrieve vs in classify."""
    out = {"retrieval_miss": 0, "classify_miss": 0}
    for r in rows:
        m = subject_miss(r["outputs"], r["expected"])
        if m:
            out[m] += 1
    return out


def summary(rows: list[dict]) -> dict[str, float | None]:
    """rows: [{"outputs": ..., "expected": ..., "tags": [...], "deterministic": bool}]"""
    dec = [r for r in rows]
    tp = sum(1 for r in rows if r["outputs"]["decision"] == "accept" and r["expected"]["decision"] == "accept")
    fp = sum(1 for r in rows if r["outputs"]["decision"] == "accept" and r["expected"]["decision"] == "reject")
    fn = sum(1 for r in rows if r["outputs"]["decision"] == "reject" and r["expected"]["decision"] == "accept")
    traps = [r for r in rows if "trap" in r["tags"]]
    both_accept = [r for r in rows if r["outputs"]["decision"] == "accept" and r["expected"]["decision"] == "accept"]
    # Deterministic rules are judged only where the case reached verify.py (the classifier did not reject first),
    # so a classifier miss is not counted as a code bug. Classifier misses show up in decision_accuracy.
    det = [r for r in rows if r.get("deterministic") and r["outputs"].get("reject_reason") not in LLM_REASONS]

    def ok(r, key):
        res = score_case(r["outputs"], r["expected"]).get(key)
        return res is not None and res["score"] == 1

    return {
        "decision_accuracy": _ratio(sum(ok(r, "decision_correct") for r in dec), len(dec)),
        "accept_precision": _ratio(tp, tp + fp),
        "accept_recall": _ratio(tp, tp + fn),
        "trap_accuracy": _ratio(sum(ok(r, "decision_correct") and ok(r, "reject_reason_correct") for r in traps),
                                len(traps)),
        "trigger_accuracy": _ratio(sum(ok(r, "trigger_correct") for r in both_accept), len(both_accept)),
        "subject_accuracy": _ratio(sum(ok(r, "subject_correct") for r in both_accept), len(both_accept)),
        "priority_level_accuracy": _ratio(sum(ok(r, "priority_level_correct") for r in both_accept), len(both_accept)),
        "reject_reason_on_deterministic": _ratio(sum(ok(r, "reject_reason_correct") for r in det), len(det)),
        **retrieval_summary(rows),
    }


def case_correct(outputs: dict, expected: dict) -> bool:
    """End to end: right decision, and right trigger, subject and level (accept) or right reason (reject)."""
    s = score_case(outputs, expected)
    return all(v["score"] == 1 for v in s.values()) and s.get("decision_correct", {}).get("score") == 1


def batch_scores(results: list, digest, expected: dict[str, dict], duplicate: dict | None) -> dict:
    """One weekly batch.

    top5_precision: share of the digest's top signals that belong in the top 5 by the expected priorities.
    Ties count as correct: a signal is right when its expected priority is at least the 5th best expected one.
    dup_caught: the same news sent twice in the batch is rejected as duplicate the second time. None when the
    batch has no repeat or when the first copy was not accepted (dup_na: that is a classifier miss, not a rule miss).
    """
    exp_scores = sorted((e["priority"] for e in expected.values() if e["decision"] == "accept"), reverse=True)
    top_ids = [r.event_id for r in digest.top]
    if not exp_scores:
        top5 = None if not top_ids else 0.0
    else:
        cutoff = exp_scores[min(4, len(exp_scores) - 1)]
        good = sum(1 for i in top_ids
                   if expected.get(i, {}).get("decision") == "accept" and expected[i]["priority"] >= cutoff)
        top5 = round(good / len(top_ids), 3) if top_ids else 0.0
    dup, dup_na = None, False
    if duplicate:
        first = next((x for x in results if x.event_id == duplicate["of"]), None)
        if first is None or first.decision != "accept":
            dup_na = True  # the classifier rejected the first copy: this measures the classifier, not the rule
        else:
            r = next((x for x in results if x.event_id == duplicate["id"]), None)
            dup = int(bool(r and r.decision == "reject" and r.reject_reason == "duplicate"))
    return {"top5_precision": top5, "dup_caught": dup, "dup_na": dup_na, "n": len(results)}


def gate(metrics: dict, thresholds: dict) -> list[str]:
    """Failed checks as text; empty list = the release may go."""
    failed = []
    for group in ("gate", "hard"):
        for key, minimum in (thresholds.get(group) or {}).items():
            v = metrics.get(key)
            if v is None or v < minimum:
                failed.append(f"{key}: {v} < {minimum}")
    return failed
