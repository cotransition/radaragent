"""The same golden set and evaluators as an experiment in LangSmith.

    export LANGSMITH_API_KEY=... LANGSMITH_TRACING=true
    python -m evals.run_langsmith push            # create or update the dataset "radar-golden-v2"
    RADAR_LLM=openrouter python -m evals.run_langsmith run --prefix sonnet-classify-v1

Each run is an experiment in LangSmith: per-case traces of the whole graph (retrieve, classify, verify, score,
write) plus the scores. Compare experiments side by side there when you change a prompt or a model.
"""

from __future__ import annotations

import argparse
import sys

from langsmith import Client, evaluate

from radar_agent import prompts
from radar_agent.config import Settings
from radar_agent.crm import FixtureCrm
from radar_agent.graph import build_graph, run_event
from radar_agent.llm import make_brain
from radar_agent.models import Event

from . import dataset, evaluators


def dataset_name(meta: dict) -> str:
    return f"{meta['dataset']}-v{meta['version']}"


def case_hash(c) -> str:
    import hashlib
    import json

    blob = json.dumps({"inputs": c.inputs(), "expected": c.expected}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def push(client: Client, path=dataset.DEFAULT) -> str:
    meta, cases = dataset.load(path)
    name = dataset_name(meta)
    if client.has_dataset(dataset_name=name):
        ds = client.read_dataset(dataset_name=name)
        existing = {e.metadata.get("case_id"): e.metadata.get("hash")
                    for e in client.list_examples(dataset_id=ds.id) if e.metadata}
    else:
        ds = client.create_dataset(name, description="Radar golden set (evals/datasets). Do not edit in the UI.")
        existing = {}
    drift = [c.id for c in cases if c.id in existing and existing[c.id] != case_hash(c)]
    if drift:
        raise SystemExit(f"{name}: cases changed without a new dataset version: {drift}. Bump the version "
                         "(a new file and a new LangSmith dataset); never edit a published case.")
    new = [c for c in cases if c.id not in existing]
    if new:
        client.create_examples(
            dataset_id=ds.id,
            examples=[
                {"inputs": c.inputs(), "outputs": c.expected,
                 "metadata": {"case_id": c.id, "tags": c.tags, "hash": case_hash(c)}}
                for c in new
            ],
        )
    print(f"{name}: {len(new)} new, {len(existing)} already there")
    return name


def _wrap(fn):
    def ev(outputs: dict, reference_outputs: dict) -> dict:
        r = fn(outputs, reference_outputs)
        return r if r is not None else {"key": fn.__name__, "score": None}

    ev.__name__ = fn.__name__
    return ev


def run(client: Client, prefix: str, path=dataset.DEFAULT):
    settings = Settings.from_env()
    meta, _ = dataset.load(path)
    graph = build_graph(crm=FixtureCrm(settings.crm_fixture), brain=make_brain(settings), dry_run=True)

    def target(inputs: dict) -> dict:
        ev = Event(id=inputs["case_id"], url=inputs["url"], title=inputs.get("title", ""), text=inputs["text"],
                   published=inputs.get("published"))
        return run_event(graph, ev, inputs["today"]).model_dump()

    def summary_eval(outputs: list[dict], reference_outputs: list[dict]) -> list[dict]:
        rows = [{"outputs": o, "expected": r, "tags": [], "deterministic": False}
                for o, r in zip(outputs, reference_outputs, strict=True)]
        m = evaluators.summary(rows)
        return [{"key": k, "score": v} for k, v in m.items() if k in ("accept_precision", "accept_recall")]

    return evaluate(
        target,
        data=dataset_name(meta),
        evaluators=[_wrap(f) for f in evaluators.PER_EXAMPLE + evaluators.RETRIEVAL],
        summary_evaluators=[summary_eval],
        experiment_prefix=prefix,
        metadata={
            "brain": settings.llm, "model": settings.model,
            "prompts": [prompts.load("classify").ref, prompts.load("write_signal").ref],
        },
        max_concurrency=2,
        client=client,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push")
    r = sub.add_parser("run")
    r.add_argument("--prefix", default="radar")
    a = ap.parse_args(argv)
    client = Client()
    if a.cmd == "push":
        push(client)
    else:
        push(client)
        run(client, a.prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
