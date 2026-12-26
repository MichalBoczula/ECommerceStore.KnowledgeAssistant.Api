"""Semantic review of final answers against the cited, pinned artifacts."""

from collections import Counter
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Corpus

from ..contracts import Answer, Query
from ..services.answer_assembler import link_warning
from ..services.claim_verification import verify_edges
from ..services.dependency_answers import dependency_sources

_EXCLUDED = {
    "faqAliases",
    "faqAllureExamples",
    "faqAlternativeIds",
    "faqSupportingIds",
    "provenance",
}
RUBRIC = "ka-32-v1"
Grade = Literal["poor", "partial", "good"]
METRICS = ("relevance", "groundedness", "completeness", "citations")


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    relevance: Grade
    groundedness: Grade
    completeness: Grade
    citations: Grade
    issues: list[
        Literal[
            "off_topic",
            "unsupported_fact",
            "missing_detail",
            "wrong_source",
            "unsupported_dependency",
            "missing_scope",
            "test_confusion",
            "contradiction",
        ]
    ]
    affected_sections: list[int]

    def result(self, count: int) -> dict:
        if any(i < 1 or i > count for i in self.affected_sections):
            raise ValueError("Invalid section reference")
        grades = {k: getattr(self, k) for k in METRICS}
        good = all(v == "good" for v in grades.values())
        if good == bool(self.issues) or (good and self.affected_sections):
            raise ValueError("Inconsistent judgement")
        return {
            "outcome": "pass" if good else "review",
            "grades": grades,
            "issues": sorted(set(self.issues)),
            "sections": sorted(set(self.affected_sections)),
        }


def _legacy_warnings(answer: Answer, corpus: Corpus, extra: set[str]) -> dict[str, str]:
    """Bind old limitation-only citations to pinned contracts without changing captured sections."""
    if not extra:
        return {}
    contracts = {
        (s.operation_id, sid)
        for s in answer.sections
        if s.type == "api_contract"
        for sid in s.source_ids
    }
    operations = {
        (d.source.service, d.operation_id)
        for d in corpus.documents
        if d.kind == "api_contract" and (d.operation_id, d.source.id) in contracts
    }
    return {
        d.source.id: link_warning(d.operation_id)
        for d in corpus.documents
        if d.source.id in extra
        and d.kind == "operation_links"
        and d.operation_id
        and d.payload.get("ingestionWarnings")
        and (d.source.service, d.operation_id) in operations
        and link_warning(d.operation_id) in answer.limitations
    }


def evidence_packet(query: Query, answer: Answer, corpus: Corpus, graph: DependencyGraph) -> dict:
    verify_edges(answer, graph)
    ids = {sid for s in answer.sections for sid in s.source_ids}
    warnings = _legacy_warnings(answer, corpus, {s.id for s in answer.sources} - ids)
    ids.update(warnings)
    if (
        query.snapshot_id != corpus.snapshot_id
        or answer.service != query.service
        or answer.is_demo != corpus.is_demo
        or any(not s.source_ids for s in answer.sections)
        or ids != {s.id for s in answer.sources}
        or any(query.service != "all" and s.service != query.service for s in answer.sources)
    ):
        raise EvidenceVerificationError("Invalid judge citation scope")
    sources = {s.id: s for s in answer.sources}
    documents = []
    resolved = set()
    for doc in corpus.documents:
        if doc.source.id not in ids:
            continue
        if doc.source != sources[doc.source.id]:
            raise EvidenceVerificationError("Mismatched citation")
        resolved.add(doc.source.id)
        documents.append(
            {
                "id": doc.source.id,
                "service": doc.source.service,
                "path": doc.source.path,
                "kind": doc.kind,
                "title": doc.title,
                "content": doc.content,
                "payload": {k: v for k, v in doc.payload.items() if k not in _EXCLUDED},
            }
        )
    bindings = []
    for claim in answer.dependency_edges:
        for edge in graph.links[claim.caller, claim.provider]:
            if [s.id for s in dependency_sources(graph, edge)] == claim.source_ids:
                bindings.append(
                    {
                        "sourceIds": claim.source_ids,
                        "caller": edge.caller,
                        "provider": edge.provider,
                        "method": edge.method,
                        "path": edge.path,
                    }
                )
                resolved.update(claim.source_ids)
    if ids != resolved:
        raise EvidenceVerificationError("Unknown citation")
    return {
        "question": query.question,
        **({"limitationSources": warnings} if warnings else {}),
        "answer": answer.model_dump(
            by_alias=True,
            include={
                "status",
                "limitations",
                "sections",
                "dependency_edges",
                "clarification_options",
            },
        ),
        "documents": documents,
        "verifiedBindings": bindings,
    }


def statistics(rows: list[dict]) -> dict:
    graded = [r for r in rows if "grades" in r]
    points = {"poor": 0, "partial": 1, "good": 2}
    return {
        "total": len(rows),
        "graded": len(graded),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "meanScores": {k: round(mean(points[r["grades"][k]] for r in graded), 3) for k in METRICS}
        if graded
        else {},
    }
