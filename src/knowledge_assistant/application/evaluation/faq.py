"""Measure whether unseen wording retrieves the intended LiveDocs document."""

from collections import defaultdict
from typing import Literal

from pydantic import Field, model_validator

from knowledge_assistant.domain.common.model import Model
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.faq import (
    alternative_sources,
    faq_aliases,
    question_key,
    supporting_sources,
)
from knowledge_assistant.domain.models import Corpus, Document

from ..contracts import Query
from ..errors import DependencyUnavailableError
from ..ports import KnowledgeRetriever


class FaqCase(Model):
    faq_id: str = Field(pattern=r"^[A-Z]+-FAQ-[0-9]+$")
    question: str = Field(min_length=3, max_length=4000)


class FaqEvaluation(Model):
    schema_version: Literal[1]
    language: Literal["en"]
    cases: list[FaqCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({case.faq_id for case in self.cases}) != len(self.cases):
            raise ValueError("FAQ evaluation IDs must be unique")
        return self


def _counts(results: list[dict], field: str = "rank") -> dict:
    ranks = [row[field] for row in results if row[field] is not None]
    return {
        "total": len(results),
        "first": ranks.count(1),
        "topFive": sum(rank <= 5 for rank in ranks),
        "retrieved": len(ranks),
        "errors": sum(row["error"] is not None for row in results),
    }


def faq_sources(corpus: Corpus) -> dict[str, tuple[Document, ...]]:
    """One canonical source followed by approved same-snapshot alternatives."""
    by_id = {doc.id: doc for doc in corpus.documents}
    if len(by_id) != len(corpus.documents):
        raise ValueError("FAQ corpus contains duplicate document IDs")
    sources = {}
    for document in corpus.documents:
        for identity in faq_aliases(document):
            if identity in sources or document.source.snapshot_id != corpus.snapshot_id:
                raise ValueError("FAQ corpus contains duplicate or out-of-snapshot references")
            sources[identity] = (document, *alternative_sources(document, identity, by_id))
    return sources


def citation_runs(targets: tuple[Document, ...], by_id: dict[str, Document]) -> dict[str, str]:
    """Map verified passed run source IDs to their approved scenario source IDs.

    Only explicitly reviewed FAQ targets qualify. Shared operation names,
    supporting evidence and related Allure examples grant no equivalence.
    """
    result = {}
    for case in targets:
        if case.kind != "scenario" or not case.operation_id:
            continue
        links = case.payload.get("executionDocumentIds")
        if not isinstance(links, list):
            continue
        for identity in links:
            run = by_id.get(identity) if isinstance(identity, str) else None
            if (
                run is not None
                and run.id == identity
                and run.kind == "execution"
                and run.payload.get("status") == "passed"
                and run.payload.get("scenarioDocumentIds") == [case.id]
                and run.source.service == case.source.service
                and run.source.snapshot_id == case.source.snapshot_id
                and run.source.commit_sha == case.source.commit_sha
                and run.source.bundle_sha256 == case.source.bundle_sha256
                and run.operation_id == case.operation_id
                and run.payload.get("operationIds", [run.operation_id]) == [case.operation_id]
                and case.payload.get("operationIds", [case.operation_id]) == [case.operation_id]
            ):
                result[run.source.id] = case.source.id
    return result


def _summary(rows: list[dict]) -> dict:
    bundles = [r for r in rows if r["completeBundle"] is not None]
    return {
        **_counts(rows),
        "anyApproved": _counts(rows, "approvedRank"),
        "bundles": {"total": len(bundles), "complete": sum(r["completeBundle"] for r in bundles)},
    }


def evaluate_faq(
    corpus: Corpus, retriever: KnowledgeRetriever, suite: FaqEvaluation, limit: int = 12
) -> dict:
    sources = faq_sources(corpus)
    by_id = {d.id: d for d in corpus.documents}
    indexed_questions = defaultdict(set)
    for identity, targets in sources.items():
        doc = targets[0]
        indexed_questions[doc.source.service].add(question_key(faq_aliases(doc)[identity]))
    prepared = []
    for case in suite.cases:
        targets = sources.get(case.faq_id)
        if targets is None:
            raise ValueError(f"Missing indexed source for FAQ evaluation case {case.faq_id}")
        service = targets[0].source.service
        if question_key(case.question) in indexed_questions[service]:
            raise ValueError(f"FAQ evaluation case {case.faq_id} reuses indexed wording")
        prepared.append(
            (
                case,
                targets,
                Query(question=case.question, service=service, snapshot_id=corpus.snapshot_id),
            )
        )

    results = []
    for case, targets, query in prepared:
        source = targets[0]
        supporting = supporting_sources(source, case.faq_id, by_id)
        missing = {d.id: d for d in supporting}
        rank = approved_rank = approved_path = failure = None
        try:
            hits = retriever.search(query, limit)
            for position, doc in enumerate(hits[:limit], 1):
                if doc.id in missing and doc.source == missing[doc.id].source:
                    del missing[doc.id]
                if not any(doc.id == t.id and doc.source == t.source for t in targets):
                    continue
                if approved_rank is None:
                    approved_rank = position
                    approved_path = doc.source.path
                if doc.id == source.id and rank is None:
                    rank = position
        except DependencyUnavailableError:
            failure = "provider_unavailable"
        except EvidenceVerificationError:
            failure = "evidence_verification_failed"
        results.append(
            {
                "faqId": case.faq_id,
                "service": query.service,
                "sourcePath": source.source.path,
                "rank": rank,
                "alternativePaths": [t.source.path for t in targets[1:]],
                "approvedRank": approved_rank,
                "approvedPath": approved_path,
                "supportingPaths": [d.source.path for d in supporting],
                "missingSupportingPaths": [d.source.path for d in missing.values()],
                "completeBundle": (approved_rank is not None and not missing)
                if supporting
                else None,
                "error": failure,
            }
        )
    by_service = defaultdict(list)
    for result in results:
        by_service[result["service"]].append(result)
    return {
        "schemaVersion": 1,
        "snapshotId": corpus.snapshot_id,
        "retrievalMode": retriever.mode,
        "candidateLimit": limit,
        **_summary(results),
        "byService": {name: _summary(rows) for name, rows in sorted(by_service.items())},
        "cases": results,
    }
