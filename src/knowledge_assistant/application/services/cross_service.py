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
from .query_planning import SERVICE_NAMES, SearchTask, polish_question
from .retrieval_routing import Retrieve, ScopedSearch
from .service_branch import ServiceBranch
from .structured_query import QueryPlan


def search_all(
    routing: QueryPlan,
    retrieve: Retrieve,
    answer_one: Callable[[SearchTask, list[Document]], Answer],
    retrieval_mode: str,
    is_demo: bool,
    limit: int,
    graph: DependencyGraph | None = None,
) -> Answer:
    query = routing.query
    selected = routing.services
    subquestions = list(routing.questions)
    required = set(routing.required)
    focus = {task.service: task.question for task in subquestions}
    tasks = {
        name: SearchTask(query, name, focus.get(name, ""), sections=routing.sections)
        for name in selected
    }

    searches = {
        name: ScopedSearch(task, retrieve, name in required) for name, task in tasks.items()
    }

    branches = {name: ServiceBranch(name) for name in selected}

    def search(name: str) -> list[Document] | None:
        return branches[name].attempt("search", searches[name].initial)

    with ThreadPoolExecutor(max_workers=len(SERVICE_NAMES)) as pool:
        hits = dict(zip(selected, pool.map(search, selected), strict=True))
        candidates = {name: docs for name, docs in hits.items() if docs is not None}
        budget = select_evidence(tasks, candidates, required, limit)

        def plan(name: str) -> Answer | None:
            if hits[name] is None:
                return None
            return branches[name].attempt("answer", answer_one, tasks[name], budget.documents[name])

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
            fresh = pool.map(
                lambda name: branches[name].attempt("retry", searches[name].retry), gaps
            )
            for name, docs in zip(gaps, fresh, strict=True):
                if branches[name].error:
                    results[name] = None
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
    return compose(
        query, subquestions, required, results, budget, retrieval_mode, is_demo, graph, branches
    )


def compose(
    query: Query,
    subquestions: list[ServiceQuestion],
    required: set[str],
    results: dict[str, Answer | None],
    budget: Selection,
    retrieval_mode: str,
    is_demo: bool,
    graph: DependencyGraph | None,
    branches: dict[str, ServiceBranch],
) -> Answer:
    request_id = str(uuid4())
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
            partial = True
            limitations.append(
                branches[name].limitation(request_id, label, polish_question(query.question))
            )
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
    failures = [b.error for b in branches.values() if b.error is not None]
    if failures and not any(
        name in required and answer and answer.sections and answer.sources
        for name, answer in results.items()
    ):
        # An empty or incidental sibling cannot turn a failed request into HTTP 200.
        raise next(
            (e for e in failures if not isinstance(e, DependencyUnavailableError)), failures[0]
        )
    if sections and graph is None:
        limitations.append(
            "Grouping by service does not establish dependencies or execution order."
        )
    answer = Answer(
        request_id=request_id,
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
        verified = {
            name: budget.documents.get(name, [])
            for name, result in results.items()
            if result and result.sections and result.sources
        }
        return summarize_checkout(query, answer, verified, graph)
    return answer
