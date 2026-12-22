"""Combine independently verified answers without inferring a call graph."""

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from knowledge_assistant.domain.errors import EvidenceVerificationError

from ..contracts import Answer, Query
from ..errors import DependencyUnavailableError

# LiveDocs publishes the Orders API and invoice operations together.
SERVICE_NAMES = {
    "invoices": (
        "Orders / Invoices",
        r"orders|(?<!name )(?<!sort )(?<!in )order|invoices?|zam[oó]wie[nń]\w*|faktur\w*",
    ),
    "products": ("Products", r"products?|produkt\w*"),
    "payments": ("Payments", r"payments?|p[łl]atno[śs]\w*"),
    "users": ("Users", r"users?|u[żz]ytkownik\w*"),
}


def search_all(
    query: Query,
    available: set[str],
    search_one: Callable[[Query], Answer],
    retrieval_mode: str,
    is_demo: bool,
) -> Answer:
    selected = [name for name in SERVICE_NAMES if name in available]
    named = {
        name
        for name, (_, pattern) in SERVICE_NAMES.items()
        if re.search(rf"\b(?:{pattern})\b", query.question, re.I)
    }
    required = named or set(selected)
    limitations = []
    sections = []
    sources = {}
    partial = False
    model_used = False

    def search(name: str) -> Answer | None:
        try:
            return search_one(query.model_copy(update={"service": name}))
        except DependencyUnavailableError:
            return None

    # Bounded by the four supported services. Preserve display order despite concurrency.
    with ThreadPoolExecutor(max_workers=len(SERVICE_NAMES)) as pool:
        results = dict(zip(selected, pool.map(search, selected), strict=True))
    for name, (label, _) in SERVICE_NAMES.items():
        if name not in results:
            if name in required:
                partial = True
                limitations.append(f"{label} is absent from the selected snapshot.")
            continue
        answer = results[name]
        if answer is None:
            if not any(results.values()):
                raise DependencyUnavailableError()
            partial = True
            limitations.append(f"{label} could not be queried.")
            continue
        if answer.status == "not_found":
            if name in required:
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
    if sections:
        limitations.append(
            "Grouping by service does not establish dependencies or execution order."
        )
    return Answer(
        request_id=str(uuid4()),
        snapshot_id=query.snapshot_id,
        service="all",
        status="not_found" if not sections else "partial" if partial else "answered",
        answer_mode="model" if model_used else "evidence",
        retrieval_mode=retrieval_mode,
        is_demo=is_demo,
        sections=sections,
        sources=list(sources.values()),
        limitations=limitations,
    )
