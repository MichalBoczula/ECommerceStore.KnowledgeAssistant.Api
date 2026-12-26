"""Compile semantic keys from the OpenAPI contracts in one pinned snapshot."""

import re
from collections import defaultdict

from ..models import Corpus, Document
from . import Concept, dictionary, words

Key = tuple[str, Concept]

_METHODS = {
    "POST": {"create", "search", "pay", "deactivate", "update", "delete"},
    "GET": {"read", "list", "download", "search"},
    "PUT": {"update"},
    "PATCH": {"update", "deactivate"},
    "DELETE": {"delete"},
}
_DEFAULT = {"GET": "read", "PUT": "update", "PATCH": "update", "DELETE": "delete"}


def _split(text: str) -> str:
    return " ".join(words(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)))


def _key(doc: Document) -> Key | None:
    method = doc.payload["method"].upper()
    path = doc.payload["path"]
    # LiveDocs synthesizes METHOD /path when operationId is absent.
    name = doc.operation_id or ""
    if name == f"{method} {path}":
        name = ""
    identity = re.split(r" (?:by|for) ", _split(name), maxsplit=1)[0]
    route = _split(re.sub(r"\{[^}]*\}", "", path))
    summary = _split(doc.payload.get("responsibility") or "")
    action = _DEFAULT.get(method)
    for text in (identity, route, summary):
        verbs = {v.name for group in dictionary.scan("action", text) for v in group}
        if "filtered" in text.split():
            verbs.discard("read")
            verbs.add("search")
        if verbs:
            if len(verbs) != 1 or not verbs <= _METHODS.get(method, set()):
                return None
            action = verbs.pop()
            break
    if not action:
        return None

    if (
        action == "read"
        and identity.endswith("s")
        and not identity.endswith(("ss", "us", "is"))
        and " by " not in _split(name)
        and "{" not in path
    ):
        action = "list"

    for text in (identity, route, summary):
        entities = {
            e
            for group in dictionary.scan("entity", text)
            for e in group
            if e.service == doc.source.service
        }
        if len(entities) > 1:
            return None
        if entities:
            return action, entities.pop()
    return None


# Secondary roles separate contracts with identical action/entity keys.
# Normalize placeholder names, but never match an extra segment (item vs collection).
_ROUTE_ROLES = {
    ("users", "DELETE", "/favorites/clients/{}"): ("clear", "favorite"),
    ("invoices", "GET", "/invoices/{}"): ("by_id", "invoice"),
    ("invoices", "GET", "/invoices/by-order/{}"): ("by_order", "invoice"),
    ("invoices", "GET", "/orders/{}"): ("by_id", "order"),
    ("invoices", "GET", "/orders/client/{}"): ("by_client", "order"),
}


class OperationMap:
    def __init__(self, corpus: Corpus):
        self.snapshot_id = corpus.snapshot_id
        buckets = defaultdict(list)
        missing = []
        self._names = set()
        supplemental = defaultdict(list)
        for doc in corpus.documents:
            if doc.kind != "api_contract" or doc.source.snapshot_id != self.snapshot_id:
                continue
            if doc.operation_id:
                self._names.add(doc.operation_id.casefold())
            # Retrieval-only roles. Do not create new exact-command shortcuts.
            if doc.source.service == "products" and doc.payload["method"].upper() == "POST":
                identity = _split(doc.operation_id or "")
                if identity.endswith("by ids") and "mobile phones" in identity:
                    supplemental["batch", Concept("entity", "mobile_phone", "products")].append(doc)
            if doc.source.service == "payments" and doc.payload["method"].upper() == "POST":
                name = _split(doc.operation_id or "")
                if "webhook" in name.split() and name.startswith("receive "):
                    supplemental["receive", Concept("entity", "webhook", "payments")].append(doc)
            path = re.sub(r"\{[^/{}]+\}", "{}", doc.payload["path"].rstrip("/"))
            role = _ROUTE_ROLES.get((doc.source.service, doc.payload["method"].upper(), path))
            if role:
                action, entity = role
                supplemental[action, Concept("entity", entity, doc.source.service)].append(doc)
            key = _key(doc)
            if key:
                buckets[key].append(doc)
            else:
                missing.append(doc)
        self._index = {k: tuple(sorted(v, key=lambda d: d.id)) for k, v in buckets.items()}
        self._supplemental = supplemental
        self._missing = sorted(missing, key=lambda d: d.id)

    def candidates(self, key: Key, service: str) -> tuple[Document, ...]:
        if service not in ("all", key[1].service):
            return ()
        return self._index.get(key, ())

    def hint(self, key: Key, question: str) -> Document | None:
        if self._names.intersection(words(question)):
            return None
        matches = self._index.get(key) or self._supplemental.get(key, ())
        return matches[0] if len(matches) == 1 else None

    def matching_entities(self, entities: frozenset[tuple[str, str]]) -> dict[str, str]:
        return {
            doc.id: action
            for (action, entity), docs in self._index.items()
            if (entity.service, entity.name) in entities
            for doc in docs
        }

    def report(self) -> dict:
        def entry(doc, status, action=None, entity=None):
            return dict(
                service=doc.source.service,
                operationId=doc.operation_id,
                method=doc.payload["method"],
                path=doc.payload["path"],
                sourceId=doc.source.id,
                status=status,
                action=action,
                entity=entity,
            )

        rows = [entry(d, "unmapped") for d in self._missing]
        for (action, entity), docs in self._index.items():
            status = "unique" if len(docs) == 1 else "ambiguous"
            rows.extend(entry(d, status, action, entity.name) for d in docs)
        rows.sort(key=lambda r: (r["service"], r["path"], r["method"]))
        return {"snapshotId": self.snapshot_id, "operations": rows}
