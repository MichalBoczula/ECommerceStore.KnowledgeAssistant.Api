"""Resolve a single Payments lifecycle question against reviewed snapshot aliases."""

from ..faq import faq_aliases, question_key
from ..models import Document
from . import words
from .topics import business_topics, checkout_topic, webhook_topic

_EXCLUSIONS = frozenset(
    """
compare vs versus porównaj różnica refund refunds failed failure fails timeout timeouty timeoutach
expired rejected expires duplicate replay redelivery error błąd błędzie awaria odrzucona wygasła
cancelled canceled cancel anulowane anulowanie rejected declined decline invalid signature
""".split()
)


def payment_topic(question: str) -> str | None:
    if "/" in question or len(question) > 800 or question.count("?") > 1:
        return None
    t = set(words(question))
    if t & _EXCLUSIONS:
        return None
    topics = business_topics(question, "payments")
    if topics & {
        "invoice_recovery",
        "direct_pay",
        "signature_problem",
        "delayed_success",
        "response_field",
    }:
        return None
    if t & {
        "invoice",
        "invoices",
        "faktura",
        "fakturę",
        "faktury",
        "worker",
        "fulfillment",
        "fulfilment",
    }:
        if t & {
            "retry",
            "recover",
            "recovery",
            "ponowienie",
            "not",
            "never",
            "nie",
            "without",
            "bez",
            "no",
            "pdf",
        } or topics & {"unsettled", "redirect"}:
            return None
        success = t & {"success", "successful", "succeeds", "succeeded", "sukcesie", "udanej"}
        worker = "fulfillment" in topics and "worker" in t
        paid = (
            t & {"paid", "opłacone", "opłacony"}
            and t & {"order", "zamówienie"}
            and t & {"invoice", "faktura", "fakturę"}
        )
        if success and (worker or ("stripe" in t and paid)):
            return "fulfillment"
        return None
    if t & {"url", "link", "adres"}:
        return None
    if webhook_topic(question) == "browser":
        return "browser"
    if checkout_topic(question) == "state" and not t & {
        "repeat",
        "repeated",
        "second",
        "existing",
        "ponownie",
    }:
        return "eligibility"
    if topics & {"event", "redirect", "completion", "order_state", "money", "tax"}:
        return None
    if ("checkout" in t or "hosted" in topics) and t & {
        "repeat",
        "repeated",
        "second",
        "twice",
        "ponowienie",
        "ponownie",
        "retry",
    }:
        if t & {
            "reuse",
            "recover",
            "recovery",
            "same",
            "existing",
            "twice",
            "samą",
            "istniejącą",
        } and not t & {"new", "fresh", "provider", "nową"}:
            return "reuse"
    if (
        t & {"read", "lookup", "odczyt"}
        and t & {"payment", "paid", "płatności", "reservation", "reserved", "rezerwacji"}
        and t & {"no", "nothing", "without", "absent", "bez", "missing"}
        and not t
        & {
            "id",
            "identifier",
            "token",
            "authorization",
            "permissions",
            "uprawnień",
            "identyfikatora",
        }
        and t & {"order", "zamówienia"}
    ):
        return "missing"
    return None


_TARGETS = {
    "fulfillment": ("receiveStripeWebhook", "scenario"),
    "reuse": ("createOrderCheckout", "scenario"),
    "eligibility": ("createOrderCheckout", "api_contract"),
    "browser": ("receiveStripeWebhook", "api_contract"),
    "missing": ("getPaymentByOrderId", "api_contract"),
}


def payment_focus(question: str, documents: list[Document], snapshot: str) -> Document | None:
    topic = payment_topic(question)
    if not topic:
        return None
    operation, kind = _TARGETS[topic]
    scoped = [
        d for d in documents if d.source.service == "payments" and d.source.snapshot_id == snapshot
    ]
    contracts = [d for d in scoped if d.kind == "api_contract" and d.operation_id == operation]
    if len(contracts) != 1:
        return None
    matches = []
    for doc in scoped:
        for alias in faq_aliases(doc).values():
            if (
                doc.kind == kind
                and (
                    doc == contracts[0]
                    or (kind == "scenario" and operation in (doc.payload.get("operationIds") or []))
                )
                and payment_topic(alias) == topic
            ):
                matches.append(doc)
            elif question_key(alias) == question_key(question):
                return None
    return matches[0] if len(matches) == 1 else None
