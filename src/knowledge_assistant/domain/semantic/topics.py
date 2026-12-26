"""Scoped business language for retrieval. Only a pinned contract can be a hint."""

from ..models import Document
from . import Concept, account_topics, dictionary, words
from .operations import Key, OperationMap


def _products(topics: set[str]) -> set[tuple[str, str]]:
    targets = set()
    if "revision" in topics:
        targets.add(("read", "mobile_phone_history"))
    if "ranking" in topics:
        targets.add(("list", "top_phones"))
    if "catalog_list" in topics:
        targets.add(("list", "mobile_phone"))
    if "price_filter" in topics:
        targets.add(("search", "mobile_phone"))
    if "edit" in topics and not topics & {"revision", "ranking"}:
        targets.add(("update", "mobile_phone"))
    if "removal" in topics:
        targets.add(("delete", "mobile_phone"))
    if "batch" in topics:
        targets.add(("batch", "mobile_phone"))
    elif "individual" in topics and "inactive" in topics and "removal" not in topics:
        targets.add(("read", "mobile_phone"))
    if {"price", "creation"} <= topics:
        targets.add(("create", "mobile_phone"))
    return targets


def _payments(topics: set[str], terms: set[str]) -> set[tuple[str, str]]:
    targets = set()
    if "invoice_recovery" in topics or ("fulfillment" in topics and "event" not in topics):
        # Recovery may run in a worker. Do not equate it with the triggering webhook.
        return targets
    if "direct_pay" in topics:
        targets.add(("pay", "payment"))
    if "event" in topics or (
        "completion" in topics
        and terms & {"session", "stripe", "checkout", "checkoutu", "płatności", "payment"}
    ):
        targets.add(("receive", "webhook"))
    if "redirect" in topics:
        if "response_field" in topics:
            targets.add(("create", "checkout_session"))
        elif "payment_state" in topics:
            targets.add(("receive", "webhook"))
    if ("hosted" in topics or ("checkout" in terms and "order_state" in topics)) and not topics & {
        "event",
        "completion",
        "redirect",
    }:
        targets.add(("create", "checkout_session"))
    if {"tax", "money"} <= topics and not topics & {"direct_pay", "event", "payment_state"}:
        if terms & {"order", "orders", "zamówienia", "checkout", "stripe"}:
            targets.add(("create", "checkout_session"))
    return targets


def business_topics(question: str, service: str) -> set[str]:
    return {
        concept.name
        for group in dictionary.scan("topic", question, service=service)
        for concept in group
    }


def topic_key(question: str, service: str) -> Key | None:
    if (
        service not in {"products", "payments", "users", "invoices"}
        or "/" in question
        or len(question) > 800
    ):
        return None
    terms = set(words(question))
    if terms & {"compare", "versus", "vs", "porównaj", "różnica", "endpoints", "endpointy"}:
        return None
    topics = business_topics(question, service)
    if service == "products" and topics & {"edit", "removal", "batch"}:
        # A generic verb (e.g. "delete account") cannot identify a handset.
        phone = any(
            c.service == service for group in dictionary.scan("entity", question) for c in group
        )
        if not phone and not (
            topics & {"inactive", "price"}
            or terms & {"catalog", "catalogue", "telefonu", "ids", "phones"}
        ):
            return None
    if service == "payments" and webhook_topic(question):
        return "receive", Concept("entity", "webhook", service)
    if service == "users":
        targets = account_topics.users(question, topics, terms)
    elif service == "invoices":
        targets = account_topics.invoices(question, topics)
    else:
        targets = _products(topics) if service == "products" else _payments(topics, terms)
    if len(targets) != 1:
        return None
    action, entity = targets.pop()
    return action, Concept("entity", entity, service)


def price_writes(question: str, service: str, operations: OperationMap) -> frozenset[str]:
    """'Save' may mean create or update. Prefer either over listing quantity rules."""
    if service != "products" or "/" in question or len(question) > 800:
        return frozenset()
    topics = business_topics(question, service)
    if not {"save", "price"} <= topics or topics & {
        "price_filter",
        "catalog_list",
        "ranking",
        "revision",
    }:
        return frozenset()
    resource = Concept("entity", "mobile_phone", service)
    return frozenset(
        doc.operation_id
        for action in ("create", "update")
        if (doc := operations.hint((action, resource), question)) and doc.operation_id
    )


def prioritize(
    docs: list[Document], operations: frozenset[str], validation: bool
) -> list[Document]:
    """Retain the retriever's ordering among equally relevant pieces of evidence."""

    def priority(doc: Document) -> int:
        if doc.operation_id not in operations and not operations.intersection(
            doc.payload.get("operationIds") or []
        ):
            return 2
        return 0 if doc.kind == "validation" and validation else 1

    return sorted(docs, key=priority)


def checkout_topic(question: str) -> str | None:
    """Distinguish facets of a single checkout, leaving ambiguous questions alone."""
    if "/" in question or len(question) > 800:
        return None
    terms = set(words(question))
    if terms & {
        "compare",
        "versus",
        "vs",
        "porównaj",
        "różnica",
        "webhook",
        "refund",
        "refunds",
        "retry",
        "replay",
    }:
        return None
    topics = business_topics(question, "payments")
    if topics & {
        "event",
        "redirect",
        "completion",
        "payment_state",
        "direct_pay",
        "fulfillment",
        "invoice_recovery",
        "response_field",
    }:
        return None
    hosted = "hosted" in topics or "checkout" in terms
    if "order_state" in topics:
        return "state" if hosted and not topics & {"money", "tax"} else None
    if "money" not in topics:
        return None
    if "tax" in topics:
        return "tax" if hosted or terms & {"order", "orders", "zamówienia", "stripe"} else None
    return "money" if hosted else None


def webhook_topic(question: str) -> str | None:
    """Match one payment lifecycle question. A session URL or creation alone is insufficient."""
    if "/" in question or len(question) > 800:
        return None
    terms = set(words(question))
    if terms & {
        "compare",
        "versus",
        "vs",
        "porównaj",
        "refund",
        "refunds",
        "expired",
        "expires",
        "failed",
        "failure",
        "duplicate",
        "redelivery",
        "wygasła",
        "odrzucona",
        "expiry",
        "expiration",
        "replay",
        "retry",
        "invoice",
        "faktura",
    }:
        return None
    topics = business_topics(question, "payments")
    if topics & {"direct_pay", "fulfillment", "invoice_recovery", "response_field"}:
        return None
    matches = set()
    # A longer "event signature" match may consume the signature token.
    bad_signature = "signature_problem" in topics or (
        "signature" in terms and terms & {"wrong", "fails", "invalid", "missing", "bad"}
    )
    if bad_signature and terms & {"stripe", "webhook", "webhooka", "webhooks"}:
        matches.add("signature")
    if (
        "unsettled" in topics
        and ("completion" in topics or ("hosted" in topics and "completed" in terms))
        and "delayed_success" not in topics
        and terms
        & {
            "checkout",
            "stripe",
            "session",
            "sesja",
            "checkoutu",
        }
    ):
        matches.add("unpaid")
    if (
        "delayed_success" in topics
        and "unsettled" not in topics
        and terms & {"stripe", "checkout", "webhook", "zdarzenie"}
        and terms
        & {
            "success",
            "successful",
            "succeeds",
            "succeeded",
            "confirms",
            "confirm",
            "sukces",
            "potwierdza",
        }
    ):
        matches.add("async_success")
    if (
        topics & {"browser_return", "redirect"}
        and terms & {"stripe", "checkout", "checkoutu", "płatności", "payment"}
        and ("payment_state" in topics or terms & {"paid", "payment", "płatność", "opłacone"})
        and not terms & {"url", "link", "where", "gdzie"}
    ):
        matches.add("browser")
    return next(iter(matches)) if len(matches) == 1 else None
