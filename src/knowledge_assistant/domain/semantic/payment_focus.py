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


def _branch(question: str, t: set[str]) -> str | None:
    """Only specialize failures with a single identifiable lifecycle stage."""
    if t & set(
        "compare versus vs porównaj refund refunds duplicate signature url link replay "
        "cancel anulowanie direct".split()
    ):
        return None
    phrase = " ".join(words(question))
    timeout = bool(t & {"timeout", "timeouty", "timeoutach"}) or any(
        p in phrase
        for p in (
            "times out",
            "timed out",
            "time out",
            "never answers",
            "no answer",
            "braku odpowiedzi",
            "brak odpowiedzi",
            "nie odpowiada",
        )
    )
    expired = bool(
        t
        & {
            "expire",
            "expired",
            "expires",
            "expiry",
            "expiration",
            "wygaśnięciu",
            "wygaśnięcie",
            "wygasła",
            "wygasa",
        }
    )
    invoice = bool(t & {"invoice", "invoices", "faktura", "faktury", "fakturę"})
    if sum((timeout, expired, invoice)) != 1:
        return None
    if invoice:
        failure = any(
            phrase_part in phrase
            for phrase_part in (
                "invoice fail",
                "invoice creation fail",
                "failed invoice",
                "błędzie faktury",
                "błąd faktury",
                "awarii faktury",
                "błędzie wystawienia faktury",
            )
        )
        if (
            failure
            and t & {"paid", "opłacone", "opłacono"}
            and t & {"after", "once", "already", "retry", "recover", "wznowić", "ponowić", "po"}
            and not t
            & set("before przed not never nie unpaid without bez success successful".split())
        ):
            return "invoice_recovery"
        return None
    if t & {"checkout", "checkoutu", "session", "sesji", "sesja", "sesję"} and not t & {
        "login",
        "user",
        "access",
        "token",
        "database",
        "webhook",
        "read",
        "odczyt",
        "existing",
        "accepted",
        "accepts",
        "before",
        "after",
        "przed",
        "zaakceptowaniu",
        "paymentintent",
    }:
        if expired and t & {"stripe", "checkout", "checkoutu"}:
            return "expiration"
        if timeout and (
            t & {"checkout", "checkoutu", "stripe", "provider", "dostawcy"}
            or "session request" in phrase
        ):
            return "timeout"
    return None


def payment_topic(question: str) -> str | None:
    if "/" in question or len(question) > 800 or question.count("?") > 2:
        return None
    t = set(words(question))
    if question.count("?") == 2:
        follow = set(words(question.split("?", 1)[1]))
        if (
            not follow
            or not follow
            <= {"how", "do", "i", "can", "retry", "safely", "jak", "ponowić", "bezpiecznie"}
            or not follow & {"retry", "ponowić"}
        ):
            return None
    branch = _branch(question, t)
    if branch:
        return branch if question.count("?") < 2 or branch == "timeout" else None
    if t & _EXCLUSIONS or question.count("?") > 1:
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
    "timeout": ("createOrderCheckout", "scenario"),
    "expiration": ("receiveStripeWebhook", "scenario"),
    "invoice_recovery": ("receiveStripeWebhook", "scenario"),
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


def payment_support(question: str, primary: Document, documents: list[Document]) -> list[Document]:
    """Bind the documented flow to the same snapshot. A command has no HTTP edge."""
    topic = payment_topic(question)
    if not topic or primary.source.service != "payments":
        return []
    operation, kind = _TARGETS[topic]
    if primary.kind != kind or operation not in (
        primary.payload.get("operationIds") or [primary.operation_id]
    ):
        return []
    scoped = [
        d
        for d in documents
        if d.source.service == "payments" and d.source.snapshot_id == primary.source.snapshot_id
    ]
    result = []
    if topic == "timeout":
        # Before and after provider acknowledgement have different recovery outcomes.
        for key, alias in faq_aliases(primary).items():
            if payment_topic(alias) == topic:
                ids = primary.payload.get("faqAlternativeIds", {}).get(key, [])
                if (
                    not isinstance(ids, list)
                    or len(ids) > 4
                    or not all(isinstance(x, str) for x in ids)
                ):
                    continue
                result.extend(
                    d
                    for d in scoped
                    if d.id in ids
                    and d.kind == "scenario"
                    and operation in (d.payload.get("operationIds") or [])
                )
    command = topic in {"fulfillment", "invoice_recovery"}
    flows = []
    for d in scoped:
        if d.kind != "flow":
            continue
        data = d.payload.get("value")
        if not isinstance(data, dict):
            continue
        if command:
            if (
                data.get("kind") == "command"
                and data.get("id") == "payments.flow.fulfill"
                and not data.get("operationId")
                and not d.operation_id
            ):
                flows.append(d)
        elif data.get("kind") == "http" and data.get("operationId") == operation == d.operation_id:
            flows.append(d)
    if len(flows) == 1:
        result.extend(flows)
    if kind == "scenario" and not command:
        contracts = [d for d in scoped if d.kind == "api_contract" and d.operation_id == operation]
        if len(contracts) == 1:
            result.extend(contracts)
    return result
