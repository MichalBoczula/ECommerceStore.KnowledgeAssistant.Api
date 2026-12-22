"""One UTF-8 representation for evidence selection and model requests."""

import json

from knowledge_assistant.domain.models import Document

from .evidence_catalog import Intent, documented_example, policy_rules

MAX_INPUT_BYTES = 64000
MAX_DOCUMENT_BYTES = 12000


def encoded(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def snippet(value: str, size: int) -> str:
    return value.encode()[:size].decode("utf-8", errors="ignore")


def schema_context(payload: dict) -> dict | None:
    schema = payload.get("requestSchema", {})
    if not isinstance(schema, dict):
        return None
    definitions = payload.get("referenceSchemas", {})
    root = {**schema, "components": {"schemas": definitions}}
    selected, visited, pending = {}, set(), [schema]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                reference = item.get(key)
                if reference is None:
                    continue
                if not isinstance(reference, str):
                    return None
                if reference in visited:
                    continue
                visited.add(reference)
                if reference == "#":
                    continue
                if not isinstance(reference, str) or not reference.startswith("#/"):
                    return None
                parts = [p.replace("~1", "/").replace("~0", "~") for p in reference[2:].split("/")]
                target = root
                try:
                    for part in parts:
                        target = target[int(part)] if isinstance(target, list) else target[part]
                    if parts[:2] == ["components", "schemas"]:
                        selected[parts[2]] = definitions[parts[2]]
                except (KeyError, IndexError, TypeError, ValueError):
                    return None
                pending.append(target)
            pending.extend(item.values())
    return {"requestSchema": schema, "referenceSchemas": selected}


def empty_body(question: str, requested: Intent) -> dict:
    return {
        "question": question,
        "requestedSections": {
            "validation": requested.validation,
            "apiContract": requested.contract,
        },
        "evidence": [],
    }


def project(doc: Document) -> dict:
    entry = {
        "documentId": doc.id,
        "sourceId": doc.source.id,
        "kind": doc.kind,
        "title": snippet(doc.title, 1000),
        "service": doc.source.service,
        "snapshotId": doc.source.snapshot_id,
        "commitSha": doc.source.commit_sha,
        "sourcePath": snippet(doc.source.path, 1000),
        "operationIds": doc.payload.get(
            "operationIds", [doc.operation_id] if doc.operation_id else []
        ),
    }
    limited = len(doc.title.encode()) > 1000 or len(doc.source.path.encode()) > 1000
    warnings = doc.payload.get("ingestionWarnings", [])
    entry["relationshipWarnings"] = [
        {"code": warning.get("code"), "target": warning.get("target")} for warning in warnings[:8]
    ]
    limited = limited or len(warnings) > 8
    if doc.kind == "validation":
        entry.update(policyRole=doc.payload.get("policyRole", "unspecified"), rules=[])
        for identity, rule in policy_rules(doc).items():
            row = {"ruleId": identity, "field": rule.field, "description": rule.description}
            if len(encoded({**entry, "rules": [*entry["rules"], row]})) > MAX_DOCUMENT_BYTES:
                limited = True
                continue
            entry["rules"].append(row)
    elif doc.kind == "api_contract":
        entry.update(
            {
                k: doc.payload.get(k)
                for k in ("method", "path", "operationId", "mediaType", "openapiVersion")
            }
        )
        entry["hasDocumentedExample"] = documented_example(doc.payload)
        schema = schema_context(doc.payload)
        if schema is not None and len(encoded({**entry, **schema})) <= MAX_DOCUMENT_BYTES:
            entry.update(schema)
            entry["completeRequestSchemaAvailable"] = True
        else:
            entry["completeRequestSchemaAvailable"] = False
            limited = True
    else:
        entry["content"] = snippet(doc.content, 3500)
        limited = limited or len(doc.content.encode()) > 3500
        if doc.kind == "execution":
            entry["executionStatus"] = doc.payload.get("status")
            entry["evidenceRole"] = "observed_execution"
            entry["matchedExpectedScenarios"] = doc.payload.get("scenarioDocumentIds", [])
        elif doc.kind == "scenario":
            entry["evidenceRole"] = "expected_behavior"
    entry["contentLimited"] = limited
    return entry
