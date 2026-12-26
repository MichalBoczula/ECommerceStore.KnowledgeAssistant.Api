"""One UTF-8 representation for evidence selection and model requests."""

import json

from knowledge_assistant.domain.faq import matches_faq, question_key
from knowledge_assistant.domain.models import Document

from .evidence_catalog import Intent, documented_example, policy_rules
from .payment_outcomes import expected_outcomes

PRODUCT_DETAILS = frozenset({"GetMobilePhoneHistory", "GetTopMobilePhones", "DeleteMobilePhone"})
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


def _response_summary(payload: dict) -> tuple[dict, bool]:
    """Keep HTTP outcomes and DTO references without copying expanded response schemas."""
    result = {}
    limited = False
    operation = payload.get("operation", {})
    original = payload.get("sourceOperation", {}).get("responses", {})
    for code, response in operation.get("responses", {}).items():
        if not isinstance(response, dict) or str(code).startswith("x-"):
            continue
        description = response.get("description") or ""
        row = {"description": snippet(description, 320)}
        limited |= row["description"] != description
        raw = original.get(code, {}).get("content", {})
        for media, value in response.get("content", {}).items():
            schema = raw.get(media, {}).get("schema", value.get("schema"))
            if not isinstance(schema, dict):
                continue
            compact = {key: schema[key] for key in ("type", "$ref") if key in schema}
            items = schema.get("items")
            if isinstance(items, dict) and "$ref" in items:
                compact["items"] = {"$ref": items["$ref"]}
            if compact:
                row.setdefault("schemas", {})[media] = compact
        if len(encoded({**result, code: row})) > 2400:
            limited = True
            row = {}
        if len(encoded({**result, code: row})) > 2400:
            break
        result[code] = row
    return result, limited


def project(doc: Document, question: str = "") -> dict:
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
    if question and matches_faq(doc, question_key(question)):
        entry["faqMatch"] = "exact"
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
        product = doc.source.service == "products" and doc.operation_id in PRODUCT_DETAILS
        payment = doc.source.service == "payments" and doc.operation_id in {
            "createOrderCheckout",
            "receiveStripeWebhook",
        }
        if product or payment:
            operation = doc.payload.get("operation", {})
            description = operation.get("description")
            if isinstance(description, str) and description:
                entry["operationDescription"] = snippet(description, 512)
                limited |= entry["operationDescription"] != description
            allowed = (
                {("query", "pageNumber"), ("query", "pageSize")}
                if product
                else {("header", "Stripe-Signature"), ("path", "order_id")}
            )
            for param in operation.get("parameters") or []:
                if (
                    not isinstance(param, dict)
                    or (param.get("in"), param.get("name")) not in allowed
                ):
                    continue
                text = param.get("description")
                if isinstance(text, str) and text:
                    entry.setdefault("parameterDescriptions", {})[param["name"]] = snippet(
                        text, 512
                    )
                    limited |= len(text.encode()) > 512
        if doc.source.service == "payments" and doc.operation_id == "createOrderCheckout":
            # The compact HTTP summary omits nested field descriptions.
            field = doc.payload.get("operation", {})
            for part in (
                "responses",
                "200",
                "content",
                "application/json",
                "schema",
                "properties",
                "payment",
                "properties",
                "amount_minor",
                "description",
            ):
                field = field.get(part) if isinstance(field, dict) else None
            if isinstance(field, str) and field:
                entry["payment.amount_minor"] = snippet(field, 512)
                limited |= entry["payment.amount_minor"] != field
        entry.update(
            {
                k: doc.payload.get(k)
                for k in ("method", "path", "operationId", "mediaType", "openapiVersion")
            }
        )
        entry["hasDocumentedExample"] = documented_example(doc.payload)
        schema = schema_context(doc.payload)
        if (
            schema is not None
            and len(
                encoded(
                    {
                        **entry,
                        **schema,
                        "completeRequestSchemaAvailable": True,
                        "contentLimited": False,
                    }
                )
            )
            <= MAX_DOCUMENT_BYTES
        ):
            entry.update(schema)
            entry["completeRequestSchemaAvailable"] = True
        else:
            entry["completeRequestSchemaAvailable"] = False
            limited = True
        outcomes, trimmed = _response_summary(doc.payload)
        if outcomes:
            candidate = {**entry, "responseSummary": outcomes, "contentLimited": False}
            if len(encoded(candidate)) <= MAX_DOCUMENT_BYTES:
                entry["responseSummary"] = outcomes
            else:
                trimmed = True
        limited |= trimmed
    else:
        content = doc.content
        if (
            doc.source.service == "payments"
            and doc.kind == "scenario"
            and len(content.encode()) > 3500
        ):
            content = "\n".join(_compact_table(line) for line in content.split("\n"))
        entry["content"] = snippet(content, 3500)
        limited = limited or len(content.encode()) > 3500
        if doc.kind == "execution":
            entry["executionStatus"] = doc.payload.get("status")
            entry["evidenceRole"] = "observed_execution"
            entry["matchedExpectedScenarios"] = doc.payload.get("scenarioDocumentIds", [])
        elif doc.kind == "scenario":
            entry["evidenceRole"] = "expected_behavior"
            if outcomes := expected_outcomes(doc):
                entry["expectedOutcomesInOrder"] = outcomes
        elif doc.kind == "flow" and doc.source.service == "payments":
            value = doc.payload.get("value")
            if isinstance(value, dict):
                entry["declaredFlow"] = {
                    k: snippet(value[k], 320)
                    for k in ("kind", "description", "effects", "failures", "projection")
                    if isinstance(value.get(k), str)
                }
    entry["contentLimited"] = limited
    return entry


def _compact_table(line: str) -> str:
    """Remove repeated Gherkin wrapper keys only for losslessly recognized rows."""
    if not line.startswith('{"dataTable":') or len(line) > 32000:
        return line
    try:
        table = json.loads(line)
        rows = [[cell["value"] for cell in row["cells"]] for row in table["dataTable"]["rows"]]
    except (ValueError, TypeError, KeyError, RecursionError):
        return line
    original = {"dataTable": {"rows": [{"cells": [{"value": v} for v in row]} for row in rows]}}
    if original != table:
        return line
    return encoded({"dataTable": rows}).decode()
