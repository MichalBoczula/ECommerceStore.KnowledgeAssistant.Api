"""Plan checkout searches without asking a model to rewrite user constraints."""

import re
from dataclasses import dataclass
from uuid import uuid4

from knowledge_assistant.domain.models import Document

from ..contracts import Answer, ExplanationSection, OperationChoice, Query, ServiceQuestion
from ..errors import ResourceNotFoundError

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


_CHECKOUT = re.compile(
    r"\b(check[ -]?out\w*|place (?:an? |the )?order|finaliz\w+ (?:zakup|zam[oó]wie)\w*|"
    r"z[łl]o[żz]\w+ zam[oó]wie\w*|koszyk\w*|shopping cart)\b",
    re.I,
)
_POLISH = re.compile(
    r"[ąćęłńóśźż]|\b(jak\w*|co|czy|poka[zż]|opisz|podaj|dla|bez|gdy|kiedy|zamowien\w*|platno\w*)\b",
    re.I,
)
_FAILURE = re.compile(
    r"\b(fail\w*|errors?|invalid|reject\w*|declin\w*|retry|timeout\w*|timed? out|missing|"
    r"unavailable|cancel\w*|[45]\d\d|b[łl][aąeę]d\w*|odrzu\w*|niepowodz\w*|"
    r"nieudan\w*|brak\w*|niedost[eę]pn\w*|limit czasu|ponow\w*|"
    r"nie powiedzie\w*|nie uda|zawiedzie)\b",
    re.I,
)
_TOPIC = re.compile(
    r"\b(response|contract|schema|payload|parameters|odpowied[zź]\w*|kontrakt\w*|schemat\w*|parametr\w*)\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(compare|both|all|list|versus|vs|por[oó]wn\w*|wszystk\w*|obie|oba)\b", re.I
)
_FOCUS = {
    "invoices": (
        "How are the cart, order status and invoice handled?",
        "Jak obsługiwane są koszyk, status zamówienia i faktura?",
    ),
    "products": (
        "How are products, availability and prices checked?",
        "Jak sprawdzane są produkty, dostępność i ceny?",
    ),
    "payments": (
        "How are the payment and checkout session handled?",
        "Jak obsługiwane są płatność i sesja checkout?",
    ),
    "users": ("How is the customer identified?", "Jak identyfikowany jest klient?"),
}
_FAILURE_FOCUS = {
    "invoices": (
        "After this failure, can the order status change or an invoice be issued?",
        "Czy w razie tego błędu może zmienić się status zamówienia lub powstać faktura?",
    ),
    "products": (
        "Which price and availability checks are relevant to this failure?",
        "Które kontrole ceny i dostępności produktu mają znaczenie w przypadku tego błędu?",
    ),
    "payments": (
        "After this failure, what happens to the payment and can the same attempt be retried?",
        "Jaki status ma płatność w razie tego błędu i czy można ponowić tę samą próbę?",
    ),
    "users": (
        "Which customer checks could account for this failure?",
        "Które reguły dotyczące klienta mogą być przyczyną tego błędu?",
    ),
}
_HINTS = {
    "invoices": "shopping cart order status invoice",
    "products": "mobile phones availability price",
    "payments": "payment checkout session",
    "users": "customer",
}


@dataclass(frozen=True)
class SearchTask:
    original: Query
    service: str
    focus: str = ""
    operation: Document | None = None
    sections: tuple[str, ...] = ()
    payment_artifact: Document | None = None

    def scoped_focus(self) -> str:
        # Keep verbatim clauses in the retrieval input, separate from the display text.
        q = self.original.question
        clauses = re.split(r"\s*(?:[;?!]|,\s+|\s+(?:and|oraz|i|a następnie)\s+)\s*", q, flags=re.I)
        relevant = [
            c
            for c in clauses
            if len(c.split()) > 1
            and len(c) < min(240, len(q.rstrip("?!")))
            and named_services(c) == {self.service}
        ]
        return "\n".join([self.focus, *relevant[:2]])

    def retrieval(self) -> Query:
        text = self.original.question
        if self.operation:
            payload = self.operation.payload
            topic = "parameters" if re.search(r"parametr|parameter", text, re.I) else "response"
            if "validation" in self.sections:
                topic = "contract, validation"
                if "response" in self.sections:
                    topic += ", response"
            elif "request" in self.sections and "response" not in self.sections:
                topic = "request schema"
            text = f"{payload['method']} {payload['path']}, {topic}"
        elif self.focus:
            # Preserve the complete question even at the public 4000-character limit.
            extra = f"\n{self.scoped_focus()} {_HINTS[self.service]}"
            if len(text) + len(extra) <= 4000:
                text += extra
        return self.original.model_copy(update={"service": self.service, "question": text})

    def planning_question(self) -> str:
        if not self.focus:
            return self.original.question
        return (
            f"Service scope ({self.service}): {self.scoped_focus()}\n"
            f"Original question with all constraints: {self.original.question}"
        )


def named_services(text: str) -> set[str]:
    return {
        name
        for name, (_, pattern) in SERVICE_NAMES.items()
        if re.search(rf"\b(?:{pattern})\b", text, re.I)
    }


def checkout_flow(question: str) -> bool:
    if re.search(
        r"\b(dependenc\w*|depends? on|zale[zż]\w*|service graph|graf us[łl]ug)\b", question, re.I
    ):
        return False
    if not _CHECKOUT.search(question):
        return False
    # A single route can itself contain "checkout". Keep the exact lookup intact.
    if re.search(r"\b(?:GET|POST|PUT|PATCH|DELETE)\s+/", question, re.I):
        return bool(
            _FAILURE.search(question)
            or re.search(r"\b(flow|process|proces|przebieg)\b", question, re.I)
        )
    return not (
        _TOPIC.search(question)
        and len(named_services(question)) <= 1
        and not _FAILURE.search(question)
    )


def mentions_failure(question: str) -> bool:
    return bool(_FAILURE.search(question))


def synthesis_requested(question: str) -> bool:
    return checkout_flow(question) and not re.search(
        r"\b(compare|versus|vs|por[oó]wn\w*)\b", question, re.I
    )


def polish_question(question: str) -> bool:
    return bool(_POLISH.search(question))


def investigation_questions(query: Query) -> list[ServiceQuestion]:
    """Use a bounded investigation for failures with a downstream invoice decision."""
    q = query.question
    if not mentions_failure(q) or not re.search(r"\b(invoices?|faktur\w*)\b", q, re.I):
        return []
    named = named_services(q)
    if "payments" not in named and not checkout_flow(q):
        return []
    pl = polish_question(q)
    return [
        ServiceQuestion(service=name, question=_FAILURE_FOCUS[name][pl])
        for name in ("payments", "invoices", "products", "users")
        if name in {"payments", "invoices"} or name in named
    ]


def decompose(query: Query, named: set[str]) -> list[ServiceQuestion]:
    q = query.question
    if not checkout_flow(q):
        return []
    pl = polish_question(q)
    prompts = _FAILURE_FOCUS if _FAILURE.search(q) else _FOCUS
    result = []
    for service, questions in prompts.items():
        if service == "users" and service not in named:
            continue
        focus = questions[pl]
        result.append(ServiceQuestion(service=service, question=focus))
    return result


def operation_candidates(question: str, documents: list[Document]) -> list[Document]:
    """Only disambiguate requests for a single artifact, never a comparison or flow."""
    if (
        not _TOPIC.search(question)
        or _COMPARE.search(question)
        or checkout_flow(question)
        or re.search(r"\b(flow|process|proces|przebieg|scenarios?|scenariusz\w*)\b", question, re.I)
    ):
        return []
    contracts = [d for d in documents if d.kind == "api_contract" and d.operation_id]
    if any(
        re.search(rf"(?<!\w){re.escape(d.operation_id)}(?!\w)", question, re.I) for d in contracts
    ):
        return []
    method = re.search(r"\b(GET|POST|PUT|PATCH|DELETE)\b(?=\s+/)", question, re.I)
    routes = re.findall(r"(?<!\w)/[\w/{}.-]+", question)
    if routes:
        if len(routes) != 1:
            return []
        matches = [
            d
            for d in contracts
            if d.payload["path"] == routes[0].rstrip(".")
            and (not method or d.payload["method"] == method[1].upper())
        ]
    else:
        matches = []
        # These are distinct operations in the Payments API, not aliases.
        if re.search(r"\b(payments?|p[łl]atno[śs]\w*)\b", question, re.I) and not re.search(
            r"\b(check[ -]?out|pay|webhook\w*|status|read|fetch|odczyt\w*)\b", question, re.I
        ):
            matches = [
                d
                for d in contracts
                if d.source.service == "payments"
                and d.payload["method"] == "POST"
                and d.payload["path"].endswith(("/pay", "/checkout"))
            ]
        elif re.search(r"\b(invoices?|faktur\w*)\b", question, re.I) and not re.search(
            r"\b(pdf|orders?|zam[oó]wie\w*|create|utw[oó]rz|invoiceId)\b", question, re.I
        ):
            matches = [
                d
                for d in contracts
                if d.source.service == "invoices"
                and d.payload["method"] == "GET"
                and d.payload["path"].startswith("/invoices/")
                and not d.payload["path"].endswith("/pdf")
            ]
    return sorted(matches, key=lambda d: (d.source.service, d.payload["path"], d.payload["method"]))


def choose_operation(
    query: Query, candidates: list[Document], mode: str, demo: bool
) -> Answer | Document | None:
    if query.operation_source_id:
        chosen = [d for d in candidates if d.source.id == query.operation_source_id]
        if len(candidates) < 2 or len(chosen) != 1:
            raise ResourceNotFoundError()
        return chosen[0]
    if len(candidates) < 2:
        return None
    title = (
        "O którą operację chodzi?"
        if _POLISH.search(query.question)
        else "Which operation do you mean?"
    )
    options = [
        OperationChoice(
            service=d.source.service,
            source_id=d.source.id,
            method=d.payload["method"],
            path=d.payload["path"],
            operation_id=d.operation_id,
        )
        for d in candidates
    ]
    section = ExplanationSection(
        type="explanation",
        title=title,
        content="\n".join(f"{o.method} {o.path} — {o.operation_id}" for o in options),
        source_ids=[o.source_id for o in options],
    )
    return Answer(
        request_id=str(uuid4()),
        service=query.service,
        snapshot_id=query.snapshot_id,
        answer_mode="evidence",
        retrieval_mode=mode,
        is_demo=demo,
        status="partial",
        sections=[section],
        sources=[d.source for d in candidates],
        limitations=[],
        clarification_options=options,
    )
