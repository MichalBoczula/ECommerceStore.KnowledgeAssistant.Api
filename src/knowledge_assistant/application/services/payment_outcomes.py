"""Read bounded, typed expectations from Payments BDD outcomes, never fixtures or runs."""

import re

from knowledge_assistant.domain.faq import faq_aliases
from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic import words
from knowledge_assistant.domain.semantic.payment_focus import payment_topic

# Gherkin tables also contain setup values, URLs and provider IDs. Only project
# documented outcome fields with constrained values, retaining their step order.
_FIELDS = {
    "HTTPStatuses": r"[1-5][0-9]{2}",
    "Code": r"checkout_timeout|order_not_payable|checkout_expired",
    "Effect": r"reserved|unchanged",
    "payment.status": r"pending|succeeded|failed|canceled",
    "checkout_status": r"open|complete|expired",
    "fulfillment_status": r"completed|retry|pending",
    "fulfillment_attempts": r"[0-9]{1,3}",
    "fulfillment_error": r"invoice_create_unavailable",
    "LogicalPaidWrites": r"[0-9]{1,3}",
    "LogicalInvoices": r"[0-9]{1,3}",
    "failure_code": r"checkout_expired",
}


def expected_outcomes(doc: Document) -> list[dict[str, str]]:
    if doc.source.service != "payments" or doc.kind != "scenario":
        return []
    results = []
    try:
        for step in doc.payload.get("steps", []):
            if step.get("type") != "Outcome":
                continue
            table = (step.get("argument") or {}).get("dataTable", {})
            rows = [[c["value"] for c in r["cells"]] for r in table.get("rows", [])]
            if not rows or rows[0] != ["Field", "Value"]:
                continue
            fields = {}
            for key, raw in rows[1:]:
                if key == "status" and step["text"].startswith("the complete payment read after "):
                    key = "payment.status"
                if key not in _FIELDS:
                    continue
                if key in fields:
                    return []
                value = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] == '"' else raw
                if re.fullmatch(_FIELDS[key], value):
                    fields[key] = value
            if fields and (not results or fields != results[-1]):
                results.append(fields)
            if len(results) > 12:
                return []
    except (KeyError, AttributeError, TypeError, ValueError):
        return []
    return results


def _scenario_summary(doc: Document, pl: bool) -> str:
    outcomes = expected_outcomes(doc)
    if not outcomes:
        return ""
    labels = {
        "HTTPStatuses": "HTTP",
        "Code": "kod" if pl else "code",
        "payment.status": "płatność" if pl else "payment",
        "checkout_status": "checkout",
        "fulfillment_status": "realizacja" if pl else "fulfillment",
        "fulfillment_attempts": "próby" if pl else "attempts",
        "fulfillment_error": "błąd" if pl else "error",
        "failure_code": "kod błędu" if pl else "failure code",
        "LogicalInvoices": "liczba faktur" if pl else "invoice count",
        "LogicalPaidWrites": "zapisy Paid" if pl else "Paid writes",
        "Effect": "efekt" if pl else "effect",
    }
    prefix = "Oczekiwane wyniki scenariusza BDD" if pl else "Expected BDD outcomes"
    rows = [", ".join(f"{labels[k]} {v}" for k, v in row.items()) for row in outcomes]
    return prefix + "\n" + "\n".join(f"{i}. {row}" for i, row in enumerate(rows, 1))


def payment_summary(question: str, cited: list[Document], pl: bool) -> str:
    """Replace rejected prose only with structured facts from the same citations."""
    topic = payment_topic(question)
    if topic:
        cases = [
            d
            for d in cited
            if d.kind == "scenario"
            and any(payment_topic(alias) == topic for alias in faq_aliases(d).values())
        ]
        return _scenario_summary(cases[0], pl) if len(cases) == 1 else ""
    contracts = [d for d in cited if d.kind == "api_contract"]
    if len(contracts) != 1:
        return ""
    contract = contracts[0]
    terms = set(words(question))
    if contract.operation_id == "receiveStripeWebhook":
        if not terms & {"webhook", "webhooks", "webhooka"}:
            return ""
    elif contract.operation_id != "createOrderCheckout" or not terms & {
        "checkout",
        "checkoutu",
        "stripe",
    }:
        return ""
    payload = contract.payload
    path = payload.get("path")
    if (
        payload.get("method") != "POST"
        or not isinstance(path, str)
        or not re.fullmatch(r"/payments/[a-zA-Z0-9_/{}-]+", path)
    ):
        return ""
    if not terms & {
        "path",
        "method",
        "where",
        "gdzie",
        "destination",
        "endpoint",
        "send",
        "body",
        "ścieżka",
        "wysłać",
    }:
        return ""
    result = f"OpenAPI — POST {path}."
    operation = payload.get("operation")
    if (
        contract.operation_id == "createOrderCheckout"
        and isinstance(operation, dict)
        and "requestBody" not in operation
        and "This command has no request body." in str(operation.get("description", ""))
    ):
        result += " Żądanie nie ma treści." if pl else " The request has no body."
    return result
