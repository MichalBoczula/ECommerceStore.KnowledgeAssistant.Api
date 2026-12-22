"""Rebuild reviewed call-site pins from local Git objects, never the working tree."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from knowledge_assistant.domain.dependencies import ClientCall, OperationBinding, PactEvidence
from knowledge_assistant.infrastructure.ingestion.json_source import loads, read
from knowledge_assistant.infrastructure.ingestion.validation import select_projects

PRODUCT_CLIENT = (
    "src/ECommerceStoreInvoice.Infrastructure/ApiClients/Concret/Products/"
    "ExternalProductServiceClient.cs"
)
ORDERS = "src/ecommerce_store_payments/infrastructure/clients/orders/"
READER = ORDERS + "http_order_reader.py"
FULFILL = ORDERS + "http_fulfillment.py"
GET_ORDER = "self._client.orders.by_order_id(order_id).get()"
# Explicit Kiota mappings reviewed against provider routes. A changed call fails regeneration.
MAPPINGS = [
    (
        "invoices",
        "products",
        "POST",
        "/mobile-phones/by-ids",
        "GetMobilePhonesByIds",
        [(PRODUCT_CLIENT, "await _kiotaClient.MobilePhones.ByIds.PostAsync(")],
    ),
    (
        "payments",
        "invoices",
        "GET",
        "/orders/{orderId}",
        "GetOrderById",
        [(READER, GET_ORDER), (FULFILL, GET_ORDER)],
    ),
    (
        "payments",
        "invoices",
        "PATCH",
        "/orders/{orderId}/status",
        "UpdateOrderStatus",
        [(FULFILL, "self._client.orders.by_order_id(order_id).status.patch(")],
    ),
    (
        "payments",
        "invoices",
        "GET",
        "/invoices/by-order/{orderId}",
        "GetInvoiceByOrderId",
        [(FULFILL, "self._client.invoices.by_order.by_order_id(order_id).get()")],
    ),
    (
        "payments",
        "invoices",
        "POST",
        "/invoices/{clientId}/{orderId}",
        "CreateInvoiceForOrder",
        [(FULFILL, "self._client.invoices.by_client_id(client_id).by_order_id(order_id).post()")],
    ),
]


def call_site(path, raw, expression):
    matches = [
        i
        for i, line in enumerate(raw.decode().splitlines(), 1)
        if expression in line and not line.lstrip().startswith(("#", "//"))
    ]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous reviewed call in {path}")
    return ClientCall(path=path, line=matches[0], sha256=hashlib.sha256(raw).hexdigest())


def pact_for(blob, caller, provider, method, route, repository):
    consumer = "invoice" if caller == "invoices" else caller
    target = "invoice" if provider == "invoices" else provider
    path = f"contracts/pact/{consumer}-{target}.json"
    metadata = loads(blob(provider, f"contracts/pact/{consumer}-source.json"))
    raw = blob(provider, path)
    digest = hashlib.sha256(raw).hexdigest()
    pact = loads(raw)
    if (
        digest != metadata["contractSha256"]
        or metadata["repository"] != repository
        or pact["consumer"]["name"] != consumer
        or pact["provider"]["name"] != target
        or len(pact["interactions"]) != metadata["interactionCount"]
    ):
        raise ValueError("Pact identity or digest mismatch")
    # All route parameters in these provider operations are GUIDs.
    guid = r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}"
    pattern = "/".join(
        guid if part.startswith("{") else re.escape(part) for part in route.split("/")
    )
    indexes = [
        i
        for i, item in enumerate(pact["interactions"])
        if not item.get("pending")
        and item["request"]["method"] == method
        and re.fullmatch(pattern, item["request"]["path"])
    ]
    if not indexes:
        return None
    return PactEvidence(
        path=path, sha256=digest, consumer_revision=metadata["commitSha"], interactions=indexes
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    for name in ("invoices", "payments", "products"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    _, projects = select_projects(read(args.manifests / "portal.json"), None)
    pins = {item["project"]: item["commitSha"] for item in projects}
    registry = read(args.manifests / "projects.json")

    def blob(name, path):
        return subprocess.check_output(
            ["git", "-C", str(getattr(args, name)), "show", f"{pins[name]}:{path}"]
        )

    rows = []
    for caller, provider, method, route, operation, sites in MAPPINGS:
        repository = registry[caller]["repository"]
        row = OperationBinding(
            caller=caller,
            caller_repository=repository,
            caller_revision=pins[caller],
            provider=provider,
            provider_repository=registry[provider]["repository"],
            provider_revision=pins[provider],
            method=method,
            path=route,
            operation_id=operation,
            calls=[call_site(path, blob(caller, path), expr) for path, expr in sites],
            pact=pact_for(blob, caller, provider, method, route, repository),
        )
        rows.append(row.model_dump(by_alias=True))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
