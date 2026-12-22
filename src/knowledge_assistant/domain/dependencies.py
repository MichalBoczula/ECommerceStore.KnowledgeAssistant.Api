"""Directed client evidence. Provider operations alone never establish a caller."""

from typing import Annotated, Literal

from pydantic import Field

from .common.model import Model

Revision = Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ClientCall(Model):
    kind: Literal["client_call"] = "client_call"
    path: str
    line: int = Field(ge=1)
    sha256: Digest


class PactEvidence(Model):
    kind: Literal["consumer_pact"] = "consumer_pact"
    path: str
    sha256: Digest
    consumer_revision: Revision
    interactions: list[int] = Field(min_length=1)


class OperationBinding(Model):
    caller: str
    caller_repository: str
    caller_revision: Revision
    provider: str
    provider_repository: str
    provider_revision: Revision
    method: Literal["POST", "GET", "PATCH"]
    path: str
    operation_id: str
    calls: list[ClientCall] = Field(min_length=1)
    pact: PactEvidence | None = None


class Dependency(OperationBinding):
    snapshot_id: str
    provider_document_id: str
    provider_source_id: str
