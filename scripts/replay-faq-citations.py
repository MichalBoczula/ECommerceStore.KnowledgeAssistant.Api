"""Rescore a complete KA-40 capture locally. No retrieval or model calls."""

import argparse
import json
from pathlib import Path

from knowledge_assistant.application.contracts import Answer
from knowledge_assistant.application.evaluation.faq import faq_sources
from knowledge_assistant.application.services.dependency_answers import dependency_sources
from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.faq import supporting_sources
from knowledge_assistant.domain.models import Corpus
from knowledge_assistant.infrastructure.evaluation.judge import cases
from knowledge_assistant.infrastructure.ingestion.faq import FaqCatalog, attach_faq


def replay(args):
    corpus = Corpus.model_validate_json(args.corpus.read_bytes())
    suite, scopes = cases(args, corpus)
    captured = json.loads(args.cases.read_bytes())
    original = {case["id"]: case for case in captured}
    if len(original) != len(captured) or original.keys() != suite.keys():
        raise ValueError("Capture and suite IDs differ")
    attach_faq(corpus, FaqCatalog.model_validate_json(args.catalog.read_bytes()))
    targets = faq_sources(corpus)
    by_id = {d.id: d for d in corpus.documents}
    pinned = {doc.source.id: doc.source for doc in corpus.documents}
    if len(pinned) != len(corpus.documents):
        raise ValueError("Duplicate source ID")
    graph = DependencyGraph(corpus)
    for edge in corpus.dependencies:
        for source in dependency_sources(graph, edge):
            if pinned.setdefault(source.id, source) != source:
                raise ValueError("Conflicting dependency source")
    rows = []
    for identity, query in suite.items():
        case = original[identity]
        if (case["q"], case["group"]) != (query.question, query.service):
            raise ValueError(f"Different question or service for {identity}")
        record = json.loads((args.answers / f"{identity}.json").read_bytes())
        if record["id"] != identity:
            raise ValueError(f"Mismatched capture for {identity}")
        cited = set()
        if record.get("answer") is not None:
            answer = Answer.model_validate(record["answer"])
            sources = {s.id: s for s in answer.sources}
            cited = {sid for section in answer.sections for sid in section.source_ids}
            if (
                answer.snapshot_id != corpus.snapshot_id
                or answer.is_demo != corpus.is_demo
                or answer.service != query.service
                or len(sources) != len(answer.sources)
                or not cited <= sources.keys()
                or any(
                    s != pinned.get(s.id)
                    or s.snapshot_id != corpus.snapshot_id
                    or query.service not in ("all", s.service)
                    for s in answer.sources
                )
            ):
                raise ValueError(f"Unverified capture for {identity}")
        support = set()
        if query.service == "all":
            expected = set(case["expected"].split(", "))
            if expected != set(scopes[identity]):
                raise ValueError(f"Different service set for {identity}")
            legacy = primary = approved = expected <= {pinned[i].service for i in cited}
        else:
            key = identity.rsplit("-", 1)[0]
            group = targets[key]
            support = {d.source.id for d in supporting_sources(group[0], key, by_id)}
            if group[0].source.service != query.service:
                raise ValueError(f"Wrong FAQ service for {identity}")
            legacy = any(pinned[i].path == case["expected"] for i in cited)
            primary = group[0].source.id in cited
            approved = any(doc.source.id in cited for doc in group)
        if legacy != record["hit"]:
            raise ValueError(f"Original score mismatch for {identity}")
        rows.append(
            dict(
                id=identity,
                service=query.service,
                legacy=legacy,
                primary=primary,
                anyApproved=approved,
                supportingRequired=len(support),
                supportingCited=len(support & cited),
                status=record["status"],
            )
        )

    def totals(items):
        return {
            "total": len(items),
            **{k: sum(r[k] for r in items) for k in ("legacy", "primary", "anyApproved")},
        }

    linked = [r for r in rows if r["supportingRequired"]]
    complete = [r for r in linked if r["supportingRequired"] == r["supportingCited"]]
    return dict(
        supporting=dict(
            total=len(linked),
            complete=len(complete),
            completeWithoutApproved=sum(not r["anyApproved"] for r in complete),
        ),
        snapshotId=corpus.snapshot_id,
        **totals(rows),
        byService={
            k: totals([r for r in rows if r["service"] == k])
            for k in sorted({r["service"] for r in rows})
        },
        cases=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("knowledge/faq-en.json"))
    parser.add_argument("--suite", type=Path, default=Path("evaluation/semantic-660.json"))
    parser.set_defaults(case_id=[], max_cases=660)
    print(json.dumps(replay(parser.parse_args()), indent=2))
