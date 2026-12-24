"""Request-local LangGraph investigation of payment failures and invoice eligibility."""

import json
import logging
import re
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.models import Document

from ..contracts import Answer, Query, ServiceQuestion
from .cross_service import compose
from .evidence_budget import select_evidence
from .profiling import QueryPool, measure
from .query_planning import SearchTask, mentions_failure, polish_question
from .retrieval_routing import MAX_ATTEMPTS, Retrieve, ScopedSearch, missing_evidence
from .service_branch import ServiceBranch

logger = logging.getLogger(__name__)
MAX_TOOLS = 10
MAX_ROUNDS = 2


class State(TypedDict):
    questions: list[ServiceQuestion]
    hits: dict[str, list[Document]]
    gaps: dict[str, str]
    remaining_rounds: int
    remaining_tools: int
    events: list[dict]


def _gap(task: SearchTask, docs: list[Document]) -> str:
    """Signals for a targeted second pass only. Never infer eligibility from keywords."""
    if missing := missing_evidence(task, docs):
        return missing
    if task.service == "payments" and not any(
        d.kind in {"validation", "flow", "scenario", "execution"}
        and mentions_failure(d.title if d.kind == "execution" else d.title + " " + d.content)
        for d in docs
    ):
        return "payment_outcome"
    if task.service == "invoices" and not any(
        d.kind in {"validation", "flow", "scenario"}
        and re.search(r"invoice|faktur", d.title + " " + d.content, re.I)
        and re.search(r"paid|payment|op[łl]ac|p[łl]atno", d.content, re.I)
        and re.search(
            r"paid|require|eligible|only if|must|cannot|opłac|wymag|tylko|nie można",
            d.content,
            re.I,
        )
        for d in docs
    ):
        return "invoice_eligibility"
    return ""


def investigate(
    query: Query,
    questions: list[ServiceQuestion],
    available: set[str],
    retrieve: Retrieve,
    answer_one: Callable[[SearchTask, list[Document]], Answer],
    mode: str,
    demo: bool,
    limit: int,
    graph: DependencyGraph,
    *,
    sections: tuple[str, ...] = (),
    rounds: int = MAX_ROUNDS,
    tools: int = MAX_TOOLS,
) -> Answer:
    if not 1 <= rounds <= MAX_ROUNDS or not 1 <= tools <= MAX_TOOLS:
        raise ValueError("Invalid investigation budget")
    tasks = {
        q.service: SearchTask(query, q.service, q.question, sections=sections) for q in questions
    }
    searches = {
        name: ScopedSearch(task, retrieve) for name, task in tasks.items() if name in available
    }
    branches = {name: ServiceBranch(name) for name in searches}
    unavailable = set()
    blocked = set()

    def gather(state: State) -> dict:
        hits = dict(state["hits"])
        events = list(state["events"])
        left = state["remaining_tools"]
        pending = [
            (name, reason)
            for name, reason in state["gaps"].items()
            if name in searches and name not in unavailable
        ]

        def fetch(item):
            name, reason = item
            search = searches[name]
            before = search.attempts
            docs = (
                branches[name].attempt("retry", search.retry, reason)
                if before
                else branches[name].attempt("search", search.initial, auto_retry=False)
            )
            return name, reason, before, docs

        # Reserve a search and any new planning slot before scheduling a wave.
        # Recompute after empty results release their reserved planning slots.
        while pending:
            free = left - sum(bool(docs) for docs in hits.values())
            batch = []
            for item in pending:
                cost = 1 + int(not hits.get(item[0]))
                if cost > free:
                    break
                batch.append(item)
                free -= cost
            if not batch:
                name, _ = pending.pop(0)
                if not hits.get(name):
                    blocked.add(name)
                continue
            pending = pending[len(batch) :]
            with QueryPool(max_workers=len(batch)) as pool:
                wave = list(pool.map(fetch, batch))
            for name, reason, before, docs in wave:
                if branches[name].error:
                    unavailable.add(name)
                    docs = []
                left -= searches[name].attempts - before
                # New targeted evidence gets priority when the shared budget is tight.
                hits[name] = docs + hits.get(name, [])
                events.append(
                    dict(
                        step="retry" if before else "retrieve",
                        service=name,
                        reason=reason,
                        evidence_ids=[d.id for d in docs],
                        remaining_tools=left,
                    )
                )
        return {
            "hits": hits,
            "events": events,
            "remaining_tools": left,
            "remaining_rounds": state["remaining_rounds"] - 1,
        }

    def assess(state: State) -> dict:
        gaps = {}
        for name, task in tasks.items():
            if name not in available:
                gaps[name] = "absent"
            elif name in blocked:
                gaps[name] = "tool_limit"
            elif name in unavailable:
                gaps[name] = "unavailable"
            elif gap := _gap(task, state["hits"].get(name, [])):
                gaps[name] = gap
        return {
            "gaps": gaps,
            "events": [
                *state["events"],
                dict(
                    step="assess",
                    gaps=gaps,
                    remaining_rounds=state["remaining_rounds"],
                    remaining_tools=state["remaining_tools"],
                ),
            ],
        }

    def next_step(state: State) -> str:
        reserve = sum(bool(docs) for docs in state["hits"].values())
        if (
            state["remaining_rounds"]
            and state["remaining_tools"] > reserve
            and any(
                n in searches
                and n not in unavailable
                and n not in blocked
                and searches[n].attempts < MAX_ATTEMPTS
                for n in state["gaps"]
            )
        ):
            return "gather"
        return END

    workflow = StateGraph(State)
    workflow.add_node("gather", gather)
    workflow.add_node("assess", assess)
    workflow.add_edge(START, "gather")
    workflow.add_edge("gather", "assess")
    workflow.add_conditional_edges("assess", next_step, ["gather", END])
    state = workflow.compile().invoke(
        State(
            questions=questions,
            hits={},
            gaps=dict.fromkeys(tasks, "initial"),
            remaining_rounds=rounds,
            remaining_tools=tools,
            events=[],
        ),
        config={"recursion_limit": 2 * MAX_ROUNDS + 2},
    )

    with measure("evidence_budget"):
        budget = select_evidence(tasks, state["hits"], set(tasks), limit)
    results = {}
    left = state["remaining_tools"]
    gaps = dict(state["gaps"])
    jobs = {}
    for name in searches:
        if name in unavailable:
            results[name] = None
            continue
        docs = budget.documents.get(name, [])
        if name not in state["hits"] or (docs and not left):
            gaps[name] = "tool_limit"
            docs = []
        if docs:
            left -= 1
        jobs[name] = (docs, left)

    def plan(name):
        return branches[name].attempt("answer", answer_one, tasks[name], jobs[name][0])

    with QueryPool(max_workers=max(1, len(jobs))) as pool:
        planned = list(pool.map(plan, jobs))
    for name, result in zip(jobs, planned, strict=True):
        docs, remaining = jobs[name]
        if result is None:
            gaps[name] = "unavailable"
            results[name] = None
            continue
        results[name] = result
        cited = {s.id for s in result.sources}
        if name not in gaps and (
            gap := _gap(tasks[name], [d for d in docs if d.source.id in cited])
        ):
            gaps[name] = gap
        state["events"].append(
            dict(step="answer", service=name, source_ids=sorted(cited), remaining_tools=remaining)
        )

    with measure("compose"):
        answer = compose(
            query, state["questions"], set(tasks), results, budget, mode, demo, graph, branches
        )
    pl = polish_question(query.question)
    if "invoices" in gaps:
        answer.limitations.append(
            "Nie ustalono warunków wystawienia faktury po nieudanej płatności."
            if pl
            else "Invoice eligibility after payment failure was not established."
        )
    if "payments" in gaps:
        answer.limitations.append(
            "Nie ustalono skutków błędu płatności."
            if pl
            else "The outcome of the payment failure was not established."
        )
    if "tool_limit" in gaps.values():
        answer.limitations.append(
            "Wyczerpano limit narzędzi." if pl else "Investigation tool limit reached."
        )
    logger.info(
        "knowledge_investigation %s",
        json.dumps(
            dict(
                request_id=answer.request_id,
                snapshot_id=answer.snapshot_id,
                questions={q.service: q.question for q in questions},
                events=state["events"],
                gaps=gaps,
                remaining_tools=left,
                remaining_rounds=state["remaining_rounds"],
                status=answer.status,
            ),
            ensure_ascii=False,
        ),
    )
    return answer
