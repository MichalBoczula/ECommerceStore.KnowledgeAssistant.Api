"""Combine scoped answers with verified checkout relationships."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Document

from ..contracts import Answer, Query, ServiceQuestion
from ..errors import DependencyUnavailableError
from .checkout_summary import summarize_checkout
from .evidence_budget import Selection, select_evidence
from .evidence_projection import MAX_INPUT_BYTES
from .query_planning import SERVICE_NAMES, SearchTask, decompose, named_services
from .retrieval_routing import Retrieve, ScopedSearch


def search_all(
    query: Query,
    available: set[str],
    retrieve: Retrieve,
    answer_one: Callable[[SearchTask, list[Document]], Answer],
    retrieval_mode: str,
    is_demo: bool,
    limit: int,
    graph: DependencyGraph | None = None,
) -> Answer:
    selected = [name for name in SERVICE_NAMES if name in available]
    named = named_services(query.question)
    subquestions = decompose(query, named)
    focus = {task.service: task.question for task in subquestions}
    if focus:
        selected = [name for name in selected if name in focus]
    required = set(focus) or named or set(selected)
    tasks = {name: SearchTask(query, name, focus.get(name, "")) for name in selected}

    searches = {
        name: ScopedSearch(task, retrieve, name in required) for name, task in tasks.items()
    }

    def search(name: str) -> list[Document] | None:
        try:
            return searches[name].initial()
        except DependencyUnavailableError:
            return None

    with ThreadPoolExecutor(max_workers=len(SERVICE_NAMES)) as pool:
        hits = dict(zip(selected, pool.map(search, selected), strict=True))
        candidates = {name: docs for name, docs in hits.items() if docs is not None}
        budget = select_evidence(tasks, candidates, required, limit)

        def plan(name: str) -> Answer | None:
            if hits[name] is None:
                return None
            try:
                return answer_one(tasks[name], budget.documents[name])
            except DependencyUnavailableError:
                return None

        results = dict(zip(selected, pool.map(plan, selected), strict=True))

        # A planner can reject apparently relevant hits. Retry only that scope.
        # Successful answers keep their documents, citations and allocation.
        gaps = [
            name
            for name, answer in results.items()
            if answer is not None
            and answer.status == "not_found"
            and budget.documents[name]
            and name not in budget.omitted
            and name in required
        ]
        spare = MAX_INPUT_BYTES - budget.input_bytes
        if gaps and spare > 0:
            fresh = pool.map(lambda name: searches[name].retry(), gaps)
            for name, docs in zip(gaps, fresh, strict=True):
                if not docs:
                    continue
                replacement = select_evidence(
                    tasks, {name: docs}, {name}, len(budget.documents[name]), byte_limit=spare
                )
                if name in replacement.omitted:
                    budget.omitted[name] = replacement.omitted[name]
                if not replacement.documents[name]:
                    continue
                spare -= replacement.input_bytes
                budget.documents[name] = replacement.documents[name]
                results[name] = plan(name)
    return compose(query, subquestions, required, results, budget, retrieval_mode, is_demo, graph)


def compose(
    query: Query,
    subquestions: list[ServiceQuestion],
    required: set[str],
    results: dict[str, Answer | None],
    budget: Selection,
    retrieval_mode: str,
    is_demo: bool,
    graph: DependencyGraph | None,
) -> Answer:
    limitations = []
    sections = []
    sources = {}
    partial = False
    model_used = False

    for name, (label, _) in SERVICE_NAMES.items():
        if name not in results:
            if name in required:
                partial = True
                limitations.append(f"{label} is absent from the selected snapshot.")
            continue
        if name in budget.omitted:
            partial = True
            count = budget.omitted[name]
            noun = "document" if count == 1 else "documents"
            limitations.append(
                f"{label}: the shared evidence budget excluded {count} retrieved {noun}."
            )
        answer = results[name]
        if answer is None:
            if not any(results.values()):
                raise DependencyUnavailableError()
            partial = True
            limitations.append(f"{label} could not be queried.")
            continue
        if answer.status == "not_found":
            if name in required and name not in budget.omitted:
                partial = True
                limitations.append(f"{label}: no supporting evidence found.")
            continue
        for source in answer.sources:
            if source.id in sources:
                raise EvidenceVerificationError("Ambiguous cross-service source ID")
            sources[source.id] = source
        sections.extend(answer.sections)
        model_used |= answer.answer_mode == "model"
        partial |= answer.status == "partial"
        limitations.extend(f"{label}: {item}" for item in answer.limitations)
    if sections and graph is None:
        limitations.append(
            "Grouping by service does not establish dependencies or execution order."
        )
    answer = Answer(
        request_id=str(uuid4()),
        snapshot_id=query.snapshot_id,
        service="all",
        subquestions=subquestions,
        status="not_found" if not sections else "partial" if partial else "answered",
        answer_mode="model" if model_used else "evidence",
        retrieval_mode=retrieval_mode,
        is_demo=is_demo,
        sections=sections,
        sources=list(sources.values()),
        limitations=limitations,
    )
    if sections and graph is not None:
        return summarize_checkout(query, answer, budget.documents, graph)
    return answer
