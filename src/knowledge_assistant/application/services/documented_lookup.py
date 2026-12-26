"""Single-purpose questions that can be answered from pinned artifacts alone."""

from collections.abc import Iterable
from itertools import pairwise

from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic import words
from knowledge_assistant.domain.semantic.rewrite import lexical_query

from ..planning import AnswerPlan
from .evidence_catalog import policy_rules
from .evidence_planner import contract_section, validation_section
from .query_planning import polish_question

# Only bypass interpretation when all terms belong to the same lookup.
_ORDER = frozenset(
    """
a an the i ve got have my its s what which how can do where for to from using with by
route maps endpoint api get find retrieve show me lookup look up invoice record order id identifier
jak znaleźć wyszukać pobrać fakturę faktura dla po zamówienia identyfikatorze identyfikator
""".split()
)
_COMPONENTS = frozenset(
    """
can i the a new when on have or and leave skip omit empty blank null required is are
cpu gpu processor graphics handset mobile phone save saving add adding create creating
czy przy zapisie telefonu można pominąć lub i pusty puste procesor graficzny
""".split()
)


def order_lookup(question: str) -> bool:
    terms = words(question)
    return (
        question.count("?") <= 1
        and "/" not in question
        and set(terms) <= _ORDER
        and any(
            pair
            in {
                ("order", "id"),
                ("order", "identifier"),
                ("id", "zamówienia"),
                ("identyfikatorze", "zamówienia"),
                ("identyfikator", "zamówienia"),
            }
            for pair in pairwise(terms)
        )
        and sum(t in {"id", "identifier", "identyfikatorze", "identyfikator"} for t in terms) == 1
    )


def component_fields(question: str) -> set[str]:
    terms = set(words(question))
    if (
        question.count("?") > 1
        or not terms <= _COMPONENTS
        or not terms.intersection(
            {"skip", "omit", "empty", "blank", "null", "required", "pominąć", "pusty", "puste"}
        )
    ):
        return set()
    return {"cpu", "gpu"}.intersection(words(lexical_query(question, "products")))


def invoice_plan(operation: Document) -> AnswerPlan:
    return AnswerPlan(status="answered", sections=[contract_section(operation)], limitations=[])


def component_plan(
    question: str, fields: set[str], documents: Iterable[Document], snapshot: str
) -> tuple[Document, AnswerPlan] | None:
    match = None
    for doc in documents:
        if (
            doc.kind != "validation"
            or doc.source.service != "products"
            or doc.source.snapshot_id != snapshot
        ):
            continue
        selected = {}
        for rule_id, rule in policy_rules(doc).items():
            field = rule.field.casefold()
            if field == "electronicdetails":
                field = rule.description.split()[0].casefold()
            if field in fields:
                selected[rule_id] = field
        if not selected:
            continue
        if match or set(selected.values()) != fields or len(selected) > 100:
            return None
        section = validation_section(doc, list(selected))
        if not section:
            return None
        limitation = (
            "Same reguły nie potwierdzają zachowania API po pominięciu pola "
            "ani wykonania walidacji przy zapisie."
            if polish_question(question)
            else "These rules alone do not establish how the API handles an omitted field "
            "or whether validation runs on save."
        )
        match = doc, AnswerPlan(status="partial", sections=[section], limitations=[limitation])
    return match
