"""Bounded lexical expansion. Never change the vector, user prompt or evidence scope."""

import re

from . import dictionary, words
from .topics import business_topics

# Search vocabulary only. Do not encode expected answers, operation IDs or document IDs.
_TERMS = {
    "products": {
        "CPU": r"(?<!graphics )processor|procesor\w*(?!\w|\s+graficzn)",
        "GPU": r"graphics processor|procesor\w* graficzn\w*|grafik\w*",
        "price": r"costs?|cen(?:a|y|ę|ie|ą|ach|ami)|z[łl]ot\w*",
        "zero": r"costs? nothing|darmow\w*",
        "filter range": r"bounds?|filtr\w*|pr[oó]g|zakres\w*",
        "history": r"revisions?|histori\w*|wersj\w*",
        "sorted": r"sort\w*|kolejno[śs]\w*|order of items",
        "bulk": r"batch|zbiorcz\w*|wiele telefon\w*",
        "update": r"edits?|aktualizacj\w*",
        "delete": r"usuni[eę]ci\w*",
        "inactive": r"deactivated|nieaktywn\w*",
    },
    "users": {
        "external account": r"zewn[eę]trzn\w*|account reference",
        "last login": r"logowani\w*|logged in",
        "tax ID": r"NIP|tax identifier",
        "individual profile": r"personal details|dan\w* osobow\w*",
        "concurrent": r"r[oó]wnoczes\w*|jednocze[śs]\w*|same time",
        "clear": r"wyczy[śs]\w*",
        "twice duplicate": r"ponown\w*|drugi raz|submitted again",
    },
    "invoices": {
        "quantity": r"ilo[śs]\w*|liczb\w* sztuk",
        "client": r"customer|klient\w*",
        "create": r"generowan\w*|wystawi\w*|utworz\w*|utworzeni\w*",
        "PDF": r"plik\w*|file",
        "pending": r"unfinished|w toku",
        "status": r"stan\w*|status\w+",
    },
    "payments": {
        "webhook": r"notification|powiadomieni\w*",
        "Stripe signature": r"signature|podpis\w*",
        "event": r"zdarzeni\w*",
        "asynchronous": r"delayed|op[oó][źz]nion\w*",
        "checkout session": r"hosted checkout|sesj[aeęi] stripe",
        "amount": r"kwot\w*|obci[aą][żz]eni\w*",
        "timeout": r"never answers|limit czasu",
        "fulfillment": r"realizacj\w*",
        "duplicate": r"twice|dwukrotnie|ponown\w*",
    },
}
_PATTERNS = {
    service: [(re.compile(rf"\b(?:{pattern})\b", re.I), label) for label, pattern in rules.items()]
    for service, rules in _TERMS.items()
}
MAX_EXTRA_TERMS = 6


def lexical_query(question: str, service: str) -> str:
    """Add scoped synonyms once, keeping the complete original even at the input limit."""
    if service not in _PATTERNS or len(question) >= 4000 or "/" in question:
        return question
    seen = set(words(question))
    if service == "payments" and "vat" in seen:
        # Keep the specific tax identifier ahead of generic payment and amount terms.
        return question
    labels = [label for pattern, label in _PATTERNS[service] if pattern.search(question)]
    if service == "payments":
        topics = business_topics(question, service)
        if "invoice_recovery" in topics:
            labels.insert(0, "invoice fulfillment retry recovery")
        elif "order_state" in topics and "hosted" in topics:
            labels.insert(0, "order status checkout eligibility")
    # Generic entity words can bury specific field names and identifiers.
    # Prefer the narrowest known concept over a generic resource synonym.
    entities = []
    for matches in dictionary.scan("entity", question):
        if len(matches) == 1:
            entity = next(iter(matches))
            if entity.service == service:
                entities.append(entity.name)
    if (
        service == "invoices"
        and "invoice" in entities
        and "eligibility" in business_topics(question, service)
    ):
        labels.insert(0, "invoice validation policy order status")
    for name in entities:
        if name + "s" == service and service in seen:
            continue
        if name == "mobile_phone":
            if seen & {"cpu", "gpu", "id", "price", "phone", "phones"} or labels:
                continue
        if name == "customer" and (len(entities) > 1 or "client" in seen):
            continue
        if name == "company" and "companies" in seen:
            continue
        labels.append(name.replace("_", " "))
    extra = []
    for label in labels:
        for term in label.split():
            if term.casefold() not in seen:
                extra.append(term)
                seen.add(term.casefold())
    if not extra:
        return question
    expanded = question + " " + " ".join(extra[:MAX_EXTRA_TERMS])
    return expanded if len(expanded) <= 4000 else question
