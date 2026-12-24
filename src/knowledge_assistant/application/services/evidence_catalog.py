"""Stable references to documented rules; models select rules instead of writing them."""

import hashlib
import json
import re
from dataclasses import dataclass

from knowledge_assistant.domain.api_operations import operation_actions
from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.semantic import dictionary
from knowledge_assistant.domain.semantic.operations import Key
from knowledge_assistant.domain.text import FORMAT_TERMS, tokens

from ..contracts import Rule

INVENTORY_PREFIX = r"(?:show (?:me )?|list )?(?:the )?"
RESOURCE_ENDPOINTS = re.compile(
    INVENTORY_PREFIX + r"(?P<resource>[\w-]+(?: [\w-]+)*) endpoints?[?.!]?$",
    re.IGNORECASE,
)
ENDPOINT_MATRIX = re.compile(
    INVENTORY_PREFIX + r"(?:all (?:api )?endpoints|(?:api )?endpoint matrix)[?.!]?$",
    re.IGNORECASE,
)
ACTION_QUESTION = re.compile(
    r"(?:(?:how (?:to|do i|can i(?: to)?)|jak(?: mogę)?|"
    r"(?:which|what) (?:api )?endpoint (?:do i use )?to) )?"
    r"(?P<command>[^\W\d_]+ .+)",
    re.IGNORECASE,
)
MODEL_QUESTION_TERMS = {
    "example",
    "examples",
    "flow",
    "flows",
    "json",
    "sample",
    "scenario",
    "scenarios",
    "test",
    "tests",
    "why",
}


@dataclass(frozen=True)
class Intent:
    validation: bool
    contract: bool


def intent(question: str) -> Intent:
    words = tokens(question)
    return Intent(
        bool(words & {"validation", "validate", "validations", "rules", "constraints"}),
        bool(
            not requests_endpoint_matrix(question)
            and words
            & {
                "contract",
                "contracts",
                "endpoint",
                "endpoints",
                "json",
                "request",
                "schema",
                "payload",
            }
        ),
    )


def requests_endpoint_matrix(question: str) -> bool:
    return ENDPOINT_MATRIX.fullmatch(" ".join(question.split())) is not None


def _route_order(doc: Document) -> tuple[str, str]:
    return doc.payload["path"], doc.payload["method"]


def _resource_terms(terms: set[str]) -> set[str]:
    return {
        term[:-1]
        if len(term) > 3 and term.endswith("s") and not term.endswith(("ss", "us", "is"))
        else term
        for term in terms
    }


def operation_key(question: str) -> Key | None:
    match = ACTION_QUESTION.fullmatch(" ".join(question.split()))
    if not match or tokens(question) & MODEL_QUESTION_TERMS:
        return None
    actions, phrase = dictionary.action_prefix(match["command"])
    if len(actions) != 1:
        return None
    action = next(iter(actions)).name
    phrase = re.sub(r"^(?:an?|the) ", "", phrase, flags=re.I)
    if action == "create":
        phrase = re.sub(r"^(?:new|nowy|nową|nowego) ", "", phrase, flags=re.I)
    # Only expand whole entities. Preserve qualifiers like "by order ID" in
    # the existing operation matcher when the phrase is more specific.
    entities = dictionary.lookup("entity", phrase)
    return (action, next(iter(entities))) if len(entities) == 1 else None


def _action_contracts(question: str, candidates: list[Document]) -> list[Document]:
    match = ACTION_QUESTION.fullmatch(question)
    if not match:
        return []
    verb, _, target = match["command"].partition(" ")
    if key := operation_key(question):
        action, entity = key
        scoped = [doc for doc in candidates if doc.source.service == entity.service]
        if scoped:
            name = entity.name.replace("_", " ")
            hits = _matching_operations(action, name, scoped)
            if hits:
                return hits
            candidates = scoped
    return _matching_operations(verb.casefold(), target, candidates)


def _matching_operations(verb: str, target: str, candidates: list[Document]) -> list[Document]:
    terms = _resource_terms(
        tokens(target)
        - FORMAT_TERMS
        - {"all", "api", "by", "endpoint", "endpoints", "method", "operation", "route"}
    )
    if not terms:
        return []
    matches = []
    for doc in candidates:
        path, method = _route_order(doc)
        responsibility = doc.payload.get("responsibility", doc.title)
        if verb in operation_actions(method, doc.operation_id or "", responsibility) and (
            terms <= _resource_terms(tokens(f"{path} {doc.operation_id or ''} {responsibility}"))
        ):
            matches.append(doc)
    if len(matches) > 1 and verb in {"add", "create", "post", "register"}:
        exact_collection = [
            doc
            for doc in matches
            if "{" not in doc.payload["path"]
            and _resource_terms(tokens(doc.payload["path"])) == terms
        ]
        if exact_collection:
            matches = exact_collection
    return sorted(matches, key=_route_order)


def _named_contracts(question: str, candidates: list[Document]) -> list[Document]:
    question = question.casefold()
    return [
        doc
        for doc in candidates
        if doc.operation_id
        and re.search(
            r"(?<![a-z0-9])" + re.escape(doc.operation_id.casefold()) + r"(?![a-z0-9])", question
        )
    ]


# Match only a single explicit operation. Keep flow, example and comparison
# questions on the existing retrieval path.
_ROUTE = r"(?P<method>GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) (?P<path>/[^\s,?#]*?)"
_CONTRACT_TOPIC = (
    r"(?:(?:the |a )?(?:json |http )?responses?(?: schema| body| codes?)?"
    r"|(?:query |request )?parameters?|status codes?|odpowied[zź]|schemat odpowiedzi"
    r"|parametry(?: zapytania)?|kody odpowiedzi|contract|request schema|kontrakt)"
)
_CONTRACT_ASK = r"(?:(?:give me|show(?: me)?|return|poka[zż](?: mi)?|podaj(?: mi)?) )?"
_OPERATION_QUESTIONS = (
    re.compile(_ROUTE + r", contract, validation(?:, response)?[?.!]?", re.I),
    re.compile(_ROUTE + r"[, :] *" + _CONTRACT_ASK + _CONTRACT_TOPIC + r"[?.!]?", re.I),
    re.compile(_CONTRACT_ASK + _CONTRACT_TOPIC + r" (?:for |dla )?" + _ROUTE + r"[?!]?", re.I),
)


def requests_http_response(question: str) -> bool:
    normalized = " ".join(question.split())
    return any(pattern.fullmatch(normalized) for pattern in _OPERATION_QUESTIONS) and bool(
        re.search(r"\b(?:responses?|odpowied[zź]|odpowiedzi)\b", normalized, re.I)
    )


def is_get_lookup(question: str) -> bool:
    return re.fullmatch(r"(?i:GET) /[^\s?#]*", question.strip()) is not None


def exact_route(question: str) -> tuple[str, str] | None:
    """Only whole-operation lookups qualify. A route embedded in a flow is a constraint."""
    text = " ".join(question.split())
    for pattern in (*_OPERATION_QUESTIONS, re.compile(_ROUTE, re.I)):
        if match := pattern.fullmatch(text):
            return match["method"].upper(), match["path"]
    return None


def lookup_contracts(question: str, documents: list[Document]) -> list[Document]:
    """Find scoped OpenAPI operations for a list, an action or an exact reference."""
    candidates = [doc for doc in documents if doc.kind == "api_contract"]
    question = " ".join(question.split())
    if route := exact_route(question):
        return [
            doc
            for doc in candidates
            if (doc.payload["method"].upper(), doc.payload["path"]) == route
        ]
    if requests_endpoint_matrix(question):
        return sorted(candidates, key=_route_order)
    if match := RESOURCE_ENDPOINTS.fullmatch(question):
        resource = match["resource"].casefold().replace(" ", "-")
        return sorted(
            (
                doc
                for doc in candidates
                if doc.payload["path"].strip("/").partition("/")[0].casefold()
                in {resource, resource + "s"}
            ),
            key=_route_order,
        )

    if tokens(question) & MODEL_QUESTION_TERMS:
        return []
    requested = intent(question)
    if not (requested.contract and requested.validation):
        return _action_contracts(question, candidates)
    matches = {doc.id: doc for doc in _named_contracts(question, candidates)}
    for doc in candidates:
        method_path = f"{doc.payload['method']} {doc.payload['path']}"
        if re.search(
            r"(?<![\w/])" + re.escape(method_path) + r"(?=$|[\s`\"',?!;)]|\.(?=\s|$))",
            question,
            flags=re.IGNORECASE,
        ):
            matches[doc.id] = doc
    if matches:
        return list(matches.values()) if len(matches) == 1 else []
    return _action_contracts(question, candidates)


def policy_rules(document: Document) -> dict[str, Rule]:
    if document.kind != "validation":
        return {}
    value = document.payload.get("value", {})
    entries = document.payload.get("normalizedRules")
    if entries is None:
        entries = value.get("rules", []) if isinstance(value, dict) else []
    result = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("description"), str):
            continue
        field, description = str(entry.get("field", "Documented rule")), entry["description"]
        if not description.strip():
            continue
        identity = json.dumps([document.id, index, field, description], ensure_ascii=False)
        identity = "rule-" + hashlib.sha256(identity.encode()).hexdigest()
        result[identity] = Rule(
            field=field, description=description, source_ids=[document.source.id]
        )
    return result


def documented_example(payload: dict) -> bool:
    return bool(payload.get("hasDocumentedExample", payload.get("exampleRequest") is not None))


def select_policies(
    question: str, documents: list[Document], contract: Document | None, flows: list[Document]
) -> list[Document]:
    policies = [d for d in documents if d.kind == "validation" and policy_rules(d)]
    named = [d for d in policies if d.title.casefold() in question.casefold()]
    if named:
        return named
    if flows:
        operations = {
            operation_id for flow in flows for operation_id in flow.payload.get("operationIds", [])
        }
        return [d for d in policies if operations.intersection(d.payload.get("operationIds", []))]
    if contract:
        linked = [d for d in policies if contract.operation_id in d.payload.get("operationIds", [])]
        if linked:
            return linked
    terms = tokens(question) - FORMAT_TERMS

    def score(doc):
        return len(
            terms
            & tokens(
                doc.title + " " + " ".join(rule.description for rule in policy_rules(doc).values())
            )
        )

    best = max((score(d) for d in policies), default=0)
    return [d for d in policies if best > 0 and score(d) == best]


def select_contract(question: str, documents: list[Document]) -> Document | None:
    """Extracted evidence view: select only an unambiguous documented operation."""
    candidates = [d for d in documents if d.kind == "api_contract"]
    words = tokens(question)
    exact = _named_contracts(question, candidates)
    if exact:
        return exact[0] if len(exact) == 1 else None
    methods = set()
    for hints, verbs in (
        ({"create", "add", "new", "register", "post", "filter"}, {"POST"}),
        ({"update", "edit", "change", "put", "patch"}, {"PUT", "PATCH"}),
        ({"delete", "remove"}, {"DELETE"}),
        ({"get", "read", "list", "fetch"}, {"GET"}),
    ):
        if words & hints:
            methods.update(verbs)
    if methods:
        candidates = [d for d in candidates if d.payload.get("method") in methods]
    topical = (
        words
        - FORMAT_TERMS
        - {
            "create",
            "add",
            "new",
            "register",
            "post",
            "update",
            "edit",
            "change",
            "put",
            "patch",
            "delete",
            "remove",
            "get",
            "read",
            "list",
            "fetch",
        }
    )
    candidates = [
        d
        for d in candidates
        if topical & tokens(f"{d.title} {d.operation_id or ''} {d.payload.get('path', '')}")
    ]
    if len(candidates) <= 1:
        return next(iter(candidates), None)

    def score(document):
        text = f"{document.title} {document.operation_id or ''} {document.payload.get('path', '')}"
        split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        return len(tokens(split) & words)

    ranked = sorted(candidates, key=score, reverse=True)
    return ranked[0] if score(ranked[0]) > score(ranked[1]) else None
