"""One bounded search per service question, with one opportunity to fill a gap."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from knowledge_assistant.domain.models import Document

from ..contracts import Query
from ..errors import DependencyUnavailableError
from .evidence_catalog import Intent, intent
from .query_planning import SearchTask

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 2
Retrieve = Callable[[Query], list[Document]]


def trace(strategy: str, service: str, attempt: int = 0, reason: str = "initial") -> None:
    logger.info(
        "knowledge_route strategy=%s service=%s attempt=%d reason=%s",
        strategy,
        service,
        attempt,
        reason,
    )


def requested_evidence(task: SearchTask) -> Intent:
    legacy = intent(task.original.question)
    return Intent(
        legacy.validation or "validation" in task.sections,
        legacy.contract or bool({"contract", "request", "response"}.intersection(task.sections)),
    )


def missing_evidence(task: SearchTask, docs: list[Document]) -> str:
    kinds = {d.kind for d in docs}
    if not kinds - {"operation_links"}:
        return "missing_evidence"
    requested = requested_evidence(task)
    if requested.validation and "validation" not in kinds:
        return "missing_rules"
    if requested.contract and "api_contract" not in kinds:
        return "missing_contract"
    return ""


@dataclass
class ScopedSearch:
    task: SearchTask
    retrieve: Retrieve
    required: bool = True
    attempts: int = 0
    seen: set[str] = field(default_factory=set)

    def initial(self, *, auto_retry: bool = True) -> list[Document]:
        self.attempts = 1
        docs = self.retrieve(self.task.retrieval())
        self.seen.update(d.id for d in docs)
        if auto_retry and (gap := missing_evidence(self.task, docs)):
            extra = self.retry(gap)
            if extra:
                # Reserve one slot per requested kind before applying the candidate cap.
                merged = docs + extra
                requested = requested_evidence(self.task)
                priority = []
                for kind, needed in (
                    ("api_contract", requested.contract),
                    ("validation", requested.validation),
                ):
                    if needed and (first := next((d for d in merged if d.kind == kind), None)):
                        priority.append(first)
                reserved = {d.id for d in priority}
                rest = (d for d in merged if d.id not in reserved)
                return priority + sorted(rest, key=lambda d: d.kind == "operation_links")
        return docs

    def retry(self, reason: str = "not_found") -> list[Document]:
        if not self.required or self.attempts >= MAX_ATTEMPTS:
            return []
        hints = {
            "missing_rules": "validation rules constraints",
            "missing_contract": "OpenAPI request response schema",
            "payment_outcome": "declined timeout rejected payment failure status retry",
            "invoice_eligibility": "invoice eligibility paid order status required payment failed",
        }
        focus = self.task.focus or "business flow BDD scenarios"
        hint = hints.get(reason, focus)
        prefix = f"{self.task.service} {hint}\n"
        original = self.task.original.question
        if len(prefix) + len(original) > 4000:
            trace("stop", self.task.service, self.attempts, "question_limit")
            return []
        query = self.task.retrieval().model_copy(update={"question": prefix + original})
        self.attempts += 1
        trace("retry", self.task.service, self.attempts, reason)
        try:
            docs = self.retrieve(query)
        except DependencyUnavailableError:
            trace("stop", self.task.service, self.attempts, "retry_unavailable")
            return []
        fresh = []
        for doc in docs:
            if doc.id not in self.seen:
                self.seen.add(doc.id)
                fresh.append(doc)
        if not fresh:
            trace("stop", self.task.service, self.attempts, "no_new_evidence")
        return fresh
