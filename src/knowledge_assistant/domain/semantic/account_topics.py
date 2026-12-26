"""Resolve business topics only when the request indicates one operation."""

from . import dictionary

Targets = set[tuple[str, str]]


def _entities(question: str, service: str) -> set[str]:
    return {c.name for group in dictionary.scan("entity", question, service=service) for c in group}


def users(question: str, topics: set[str], terms: set[str]) -> Targets:
    entities = _entities(question, "users")
    targets: Targets = set()
    if {"admin", "customer"} <= entities:
        return targets
    if "favorite" in entities or "bookmark" in topics or "unbookmark" in terms:
        if "admin" in entities or "company" in entities or "registration" in topics:
            return targets
        if "clear" in topics:
            targets.add(("clear", "favorite"))
        if "remove" in topics or "unbookmark" in terms:
            targets.add(("delete", "favorite"))
        if topics & {"attach", "bookmark"}:
            targets.add(("create", "favorite"))
        if not targets and "lookup" in topics:
            targets.add(("read", "favorite"))
        return targets

    if topics & {"remove", "clear"}:
        return targets
    account = "admin" if "admin" in entities else "customer"
    company = "company" in entities or "business" in topics
    if "registration" in topics and (entities or "personal" in topics):
        targets.add(("create", account))
    if company:
        if "attach" in topics:
            targets.add(("create", "company"))
        if "change" in topics:
            targets.add(("update", "company"))
    elif "change" in topics and ("personal" in topics or "admin" in entities):
        targets.add(("update", account))
    if (
        "external" in topics
        and account in entities
        and not targets
        and not topics & {"attach", "change"}
    ):
        targets.add(("read", account))
    return targets


def invoices(question: str, topics: set[str]) -> Targets:
    entities = _entities(question, "invoices")
    targets: Targets = set()
    if "shopping_cart" in entities and entities & {"invoice", "invoice_pdf", "billing_profile"}:
        return targets
    if "billing_profile" in entities and ("file" in topics or "invoice_reference" in topics):
        return targets
    if "billing_profile" in entities:
        if topics & {"append", "creation"}:
            targets.add(("create", "billing_profile"))
        if "lookup" in topics:
            targets.add(("read", "billing_profile"))
    elif "invoice" in entities or "invoice_pdf" in entities or "claim" in topics:
        if "file" in topics:
            targets.add(("download", "invoice_pdf"))
        if topics & {"issue", "claim", "creation"}:
            targets.add(("create", "invoice"))
        if "eligibility" in topics and not topics & {
            "order_reference",
            "invoice_reference",
            "file",
        }:
            targets.add(("create", "invoice"))
        if not targets:
            if "order_reference" in topics:
                targets.add(("by_order", "invoice"))
            if "invoice_reference" in topics or (
                "metadata" in topics and "order_reference" not in topics
            ):
                targets.add(("by_id", "invoice"))
    if "shopping_cart" in entities:
        if "checkout" in topics:
            targets.add(("create", "order"))
        if topics & {"initialize", "creation"}:
            targets.add(("create", "shopping_cart"))
        if "replace" in topics:
            targets.add(("update", "shopping_cart"))
        if not targets and "lookup" in topics:
            targets.add(("read", "shopping_cart"))
    if "history" in topics:
        targets.add(("by_client", "order"))
    if "order" in entities and "transition" in topics:
        targets.add(("update", "order"))
    if entities == {"order"} and {"order_reference", "lookup"} <= topics and not targets:
        targets.add(("by_id", "order"))
    return targets
