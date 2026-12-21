"""Read the producer's Allure JSON evidence only after archive and link verification."""

import json
import re
from hashlib import sha256

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from openapi_schema_validator import OAS30ReadValidator
from referencing import Registry
from referencing.exceptions import Unresolvable

from knowledge_assistant.domain.models import Document

from .json_source import loads

MAX_BYTES = 24_000
_RESPONSE = re.compile(r"(?:Not Found )?Response JSON \(([1-5][0-9]{2})\)", re.I)
# Only explicitly reviewed catalogue fields may retain values. Never expose free-form
# errors, PII, IDs, unknown keys, access tokens or signed URLs in attachment previews.
_PUBLIC_TEXT = {"name", "brand", "currency", "displayType", "mainPhoto", "camera"}
_PUBLIC_NUMBER = {"amount", "screenSizeInches", "camera"}
_FIELDS = _PUBLIC_TEXT | _PUBLIC_NUMBER | {"id", "price", "status", "code", "title", "detail"}


def _preview(value, catalogue: bool, schema: dict, key: str = ""):
    # Preserve documented keys for other operations, but mask their scalar values.
    if not isinstance(schema, dict):
        schema = {}
    properties = schema.get("properties", {})
    if isinstance(value, dict):
        return {
            k: _preview(v, catalogue, properties.get(k, {}), k)
            for k, v in value.items()
            if k in properties
            or (catalogue and k in _FIELDS)
            or k in {"status", "code", "title", "detail"}
        }
    if isinstance(value, list):
        return [_preview(item, catalogue, schema.get("items", {}), key) for item in value]
    if value is None:
        return None
    if key == "status" and type(value) is int and 100 <= value <= 599:
        return value
    if catalogue:
        if key in _PUBLIC_NUMBER and type(value) in (float, int):
            return value
        if (
            key in _PUBLIC_TEXT
            and isinstance(value, str)
            and re.fullmatch(r"[\w .+()-]{1,80}", value)
        ):
            return value
    return "[redacted]"


def _attachments(node: dict):
    yield from node.get("attachments") or []
    for step in node.get("steps") or []:
        if isinstance(step, dict):
            yield from _attachments(step)


def _extract(run: Document, contracts: dict, files: dict) -> tuple[str, dict | None]:
    candidates = [
        (attachment, match[1])
        for attachment in _attachments(run.payload)
        if (match := _RESPONSE.fullmatch(str(attachment.get("name", "")).strip()))
    ]
    if not candidates:
        return "missing", None
    # A second labelled HTTP response (e.g. a setup call) makes this run ambiguous.
    if (
        len(candidates) != 1
        or sum(
            bool(
                re.search(r"response json \([1-5][0-9]{2}\)$", str(a.get("name", "")).strip(), re.I)
            )
            for a in _attachments(run.payload)
        )
        != 1
    ):
        return "ambiguous_attachment", None
    operations = run.payload.get("operationIds", [])
    if len(run.payload.get("scenarioDocumentIds", [])) != 1 or len(operations) != 1:
        return "ambiguous_operation", None
    contract = contracts.get(operations[0])
    if not contract:
        return "missing_contract", None
    attachment, status = candidates[0]
    if status in {"204", "205", "304"} or contract.payload["method"] == "HEAD":
        return "no_body", None
    if str(attachment.get("type") or "").split(";")[0].strip().lower() != "application/json":
        return "unsupported_attachment", None
    raw = files["allure-results/" + attachment["source"]]
    if len(raw) > MAX_BYTES:
        return "oversized", None
    responses = contract.payload["operation"].get("responses", {})
    response = responses.get(status, responses.get(status[0] + "XX", responses.get("default", {})))
    media = [
        (mime, item.get("schema"))
        for mime, item in response.get("content", {}).items()
        if mime.split(";")[0].strip().lower().endswith(("/json", "+json"))
    ]
    if len(media) != 1 or not isinstance(media[0][1], dict):
        return "unverified_schema", None
    mime, schema = media[0]
    try:
        body = loads(raw)
        json.dumps(body, allow_nan=False)
    except (ValueError, RecursionError):
        return "invalid_json", None
    validator = (
        OAS30ReadValidator
        if contract.payload["openapiVersion"].startswith("3.0")
        else Draft202012Validator
    )
    root = {**schema, "components": {"schemas": contract.payload["referenceSchemas"]}}
    try:
        validator.check_schema(root)
        check = validator(root, registry=Registry(), format_checker=validator.FORMAT_CHECKER)
        if not check.is_valid(body):
            return "schema_mismatch", None
        catalogue = (
            run.source.service == "products"
            and contract.payload["method"] == "GET"
            and contract.payload["path"] == "/mobile-phones"
            and status == "200"
        )
        preview = _preview(body, catalogue, schema)
        if len(json.dumps(preview, ensure_ascii=False).encode()) > MAX_BYTES:
            return "oversized", None
    except (SchemaError, Unresolvable, RecursionError, ValueError, TypeError):
        return "unverified_schema", None
    return "verified", {
        "operationId": contract.operation_id,
        "executionId": run.payload["uuid"],
        "attachment": attachment["source"],
        "sha256": sha256(raw).hexdigest(),
        "statusCode": int(status),
        "mediaType": mime,
        "redacted": preview != body,
        "body": preview,
    }


def attach_http_examples(documents: list[Document], files: dict[str, bytes]) -> None:
    contracts = {d.operation_id: d for d in documents if d.kind == "api_contract"}
    for run in documents:
        if run.kind != "execution":
            continue
        run.payload.pop("observedResponse", None)
        reason, preview = _extract(run, contracts, files)
        run.payload["responseEvidence"] = reason
        if preview is not None:
            run.payload["observedResponse"] = preview
