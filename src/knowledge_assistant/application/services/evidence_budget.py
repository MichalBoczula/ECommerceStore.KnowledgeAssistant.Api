"""Fair selection before any per-service planner runs."""

from collections import Counter
from dataclasses import dataclass

from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Document

from .evidence_catalog import intent
from .evidence_projection import MAX_DOCUMENT_BYTES, MAX_INPUT_BYTES, empty_body, encoded, project
from .query_planning import SearchTask


@dataclass
class Selection:
    documents: dict[str, list[Document]]
    omitted: dict[str, int]
    input_bytes: int


def _operations(doc: Document) -> set[str]:
    if doc.operation_id:
        return {doc.operation_id}
    return {op for op in doc.payload.get("operationIds", []) if isinstance(op, str)}


def select_evidence(
    tasks: dict[str, SearchTask],
    results: dict[str, list[Document]],
    required: set[str],
    limit: int,
    byte_limit: int = MAX_INPUT_BYTES,
) -> Selection:
    """Reserve one feasible hit per necessary service, then round-robin by diversity."""
    seen = {}
    sources = {}
    queues = {name: [] for name in results}
    sizes = {}
    overhead = {}
    counts = Counter()
    for name, hits in results.items():
        question = tasks[name].planning_question()
        overhead[name] = len(encoded(empty_body(question, intent(question))))
        for doc in hits:
            source = doc.source
            previous = sources.setdefault(source.id, source)
            if (
                source.service != name
                or source.snapshot_id != tasks[name].original.snapshot_id
                or previous != source
            ):
                raise EvidenceVerificationError("Conflicting or out-of-scope evidence source")
            if doc.id in seen:
                if seen[doc.id] != doc:
                    raise EvidenceVerificationError("Conflicting document identity")
                continue
            seen[doc.id] = doc
            counts[name] += 1
            size = len(encoded(project(doc, question)))
            if size <= MAX_DOCUMENT_BYTES:
                sizes[doc.id] = size
                queues[name].append(doc)

    chosen = {name: [] for name in results}
    remaining = byte_limit

    def take(name: str, reserve: int = 0) -> bool:
        nonlocal remaining, limit
        # The first entry opens a JSON envelope. Each subsequent entry adds a comma.
        fixed = 1 if chosen[name] else overhead[name]
        fitting = [d for d in queues[name] if sizes[d.id] + fixed <= remaining - reserve]
        if not fitting or limit <= 0:
            return False
        kinds = Counter(d.kind for d in chosen[name])
        operations = {op for doc in chosen[name] for op in _operations(doc)}
        # min is stable, so retrieval rank resolves ties. Links are supporting metadata.
        best = min(
            fitting,
            key=lambda d: (
                d.kind == "operation_links",
                kinds[d.kind],
                bool(operations.intersection(_operations(d))),
            ),
        )
        queues[name].remove(best)
        chosen[name].append(best)
        remaining -= fixed + sizes[best.id]
        limit -= 1
        return True

    # Reserve the smallest envelope for each service before choosing higher-ranked hits.
    minimum = {
        name: overhead[name] + min(sizes[d.id] for d in docs)
        for name, docs in queues.items()
        if docs and name in required
    }
    coverage = []
    reserve = 0
    # When slots are scarcer than services, prefer the least replaceable evidence
    # if those choices still allow the maximum possible number of services.
    by_cost = sorted(minimum, key=lambda name: minimum[name])
    by_scarcity = sorted(by_cost, key=lambda name: len(queues[name]))
    order = by_scarcity if sum(minimum[n] for n in by_scarcity[:limit]) <= remaining else by_cost
    for name in order:
        if len(coverage) < limit and reserve + minimum[name] <= remaining:
            coverage.append(name)
            reserve += minimum[name]
    for name in coverage:
        reserve -= minimum[name]
        take(name, reserve)

    while limit > 0:
        progress = False
        for name in queues:
            if take(name):
                progress = True
        if not progress:
            break

    omitted = {
        name: counts[name] - len(docs) for name, docs in chosen.items() if len(docs) < counts[name]
    }
    return Selection(chosen, omitted, byte_limit - remaining)
