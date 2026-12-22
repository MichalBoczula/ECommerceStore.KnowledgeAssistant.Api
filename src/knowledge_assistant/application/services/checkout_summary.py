"""Compose checkout facts without interpreting graph traversal as chronology."""

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Document

from ..contracts import Answer, DependencyEdge, ExplanationSection, Query
from .claim_verification import flag_direction_conflicts, integration_text
from .dependency_answers import dependency_sources
from .query_planning import SERVICE_NAMES, polish_question

# Display labels only. The verified graph supplies direction and exact routes.
_ACTIONS = {
    ("GetMobilePhonesByIds", "POST", "/mobile-phones/by-ids"): (
        "look up phones by ID",
        "pobrać telefony według identyfikatorów",
    ),
    ("GetOrderById", "GET", "/orders/{orderId}"): ("read the order", "odczytać zamówienie"),
    ("UpdateOrderStatus", "PATCH", "/orders/{orderId}/status"): (
        "update the order status",
        "zmienić status zamówienia",
    ),
    ("GetInvoiceByOrderId", "GET", "/invoices/by-order/{orderId}"): (
        "find the invoice for the order",
        "odszukać fakturę dla zamówienia",
    ),
    ("CreateInvoiceForOrder", "POST", "/invoices/{clientId}/{orderId}"): (
        "create an invoice for the order",
        "wystawić fakturę dla zamówienia",
    ),
}


def _operation(doc: Document) -> str:
    payload = doc.payload
    responses = payload.get("operation", {}).get("responses", {})
    failures = []
    for code, value in responses.items():
        if str(code).startswith(("4", "5")) and isinstance(value, dict):
            description = str(value.get("description", ""))
            if integration_text(description):
                description = ""
            failures.append(f"HTTP {code} {description}".strip())
    route = f"{payload['method']} {payload['path']}"
    return " — ".join([route, *failures])


def summarize_checkout(
    query: Query, answer: Answer, selected: dict[str, list[Document]], graph: DependencyGraph
) -> Answer:
    pl = polish_question(query.question)
    sources = {s.id: s for s in answer.sources}
    cited = {sid for section in answer.sections for sid in section.source_ids}
    facts = []
    tests = []
    operations = set()
    contracts = set()
    actors = set()
    for name, docs in selected.items():
        label = SERVICE_NAMES[name][0]
        evidence = [d for d in docs if d.source.id in cited]
        if not evidence:
            continue
        actors.add(name)
        details = []
        narrative = {
            d.source.id for d in evidence if d.kind in {"flow", "api_contract", "validation"}
        }
        for section in answer.sections:
            if (
                section.type == "explanation"
                and section.source_ids
                and set(section.source_ids) <= narrative
            ):
                # The local planner can return a full serialized flow. Keep it in the details.
                if len(section.content) <= 500 and "{" not in section.content:
                    details.append(section.content.strip())
                else:
                    details.append(section.title)
        for doc in evidence:
            title = doc.title if not integration_text(doc.title) else label
            if doc.kind == "execution":
                status = doc.payload.get("status") or ("brak statusu" if pl else "unknown")
                tests.append(f"{label} · Allure — {title} ({status})")
                continue
            if doc.kind == "scenario":
                expected = "oczekiwane" if pl else "expected"
                details.append(f"BDD ({expected}) — {title}")
            elif doc.kind == "api_contract":
                contracts.add(doc.id)
                details.append(_operation(doc))
                continue
            elif doc.kind == "validation":
                details.append(title)
            elif doc.kind in {"flow", "operation_links"} and not details:
                details.append(title)
            if doc.operation_id:
                operations.add((name, doc.operation_id))
            for op in doc.payload.get("operationIds") or []:
                if isinstance(op, str):
                    operations.add((name, op))
        if details:
            facts.append(f"{label} — " + " · ".join(dict.fromkeys(details)))

    links = []
    for (caller, provider), edges in sorted(graph.links.items()):
        if caller not in actors or provider not in actors:
            continue
        for edge in edges:
            if (
                edge.provider_document_id not in contracts
                and (provider, edge.operation_id) not in operations
            ):
                continue
            refs = dependency_sources(graph, edge)
            for ref in refs:
                if sources.setdefault(ref.id, ref) != ref:
                    raise EvidenceVerificationError("Conflicting checkout citations")
                cited.add(ref.id)
            answer.dependency_edges.append(
                DependencyEdge(
                    caller=caller,
                    provider=provider,
                    method=edge.method,
                    path=edge.path,
                    operation_id=edge.operation_id,
                    source_ids=[s.id for s in refs],
                )
            )
            verb = "wywołuje" if pl else "calls"
            action = _ACTIONS.get((edge.operation_id, edge.method, edge.path))
            purpose = ((", aby " if pl else " to ") + action[pl]) if action else ""
            links.append(
                f"{SERVICE_NAMES[caller][0]} {verb} {SERVICE_NAMES[provider][0]}{purpose} "
                f"({edge.method} {edge.path})."
            )

    flag_direction_conflicts(answer, graph, selected, pl)
    blocks = []
    if facts:
        blocks.append(("Dokumentacja" if pl else "Documentation") + "\n" + "\n".join(facts))
    if links:
        blocks.append(("Wywołania w kodzie" if pl else "Calls in code") + "\n" + " ".join(links))
    if tests:
        blocks.append(("Wykonania testów" if pl else "Test executions") + "\n" + "\n".join(tests))
    connected = {name for e in answer.dependency_edges for name in (e.caller, e.provider)}
    if links and actors - connected:
        missing = ", ".join(SERVICE_NAMES[n][0] for n in sorted(actors - connected))
        answer.limitations.append(
            f"Brak potwierdzonego powiązania dla {missing}."
            if pl
            else f"No verified call involving {missing}."
        )
    if not links:
        answer.limitations.append(
            "Brak potwierdzonego kierunku wywołań dla tych operacji."
            if pl
            else "No verified call direction for these operations."
        )
    # The snapshot has no correlated cross-service trace, even with passing Allure runs.
    gap = (
        "Źródła nie potwierdzają kolejności wywołań w jednej realizacji zamówienia."
        if pl
        else "The sources do not establish execution order within one checkout."
    )
    answer.limitations.append(gap)
    answer.status = "partial"
    if blocks:
        answer.sections.insert(
            0,
            ExplanationSection(
                type="explanation",
                title="Realizacja zamówienia" if pl else "Checkout overview",
                content="\n\n".join([*blocks, gap]),
                source_ids=[sid for sid in sources if sid in cited],
            ),
        )
        answer.sources = list(sources.values())
    return answer
