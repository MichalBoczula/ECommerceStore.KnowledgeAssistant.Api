from typing import Annotated, Literal

from pydantic import Field, JsonValue

from knowledge_assistant.domain.common.model import Model
from knowledge_assistant.domain.models import Source


class Conversation(Model):
    snapshot_id: str = Field(min_length=1, max_length=160)
    service: str = Field(min_length=1, max_length=32)
    topic: str = Field(min_length=3, max_length=4000)
    last_question: str = Field(max_length=4000)
    operation_source_ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        max_length=50
    )


class Query(Model):
    conversation: Conversation | None = Field(default=None, exclude_if=lambda v: v is None)
    operation_source_id: str | None = Field(
        default=None, min_length=1, max_length=200, exclude_if=lambda v: v is None
    )
    question: str = Field(min_length=3, max_length=4000)
    service: Literal["products", "users", "invoices", "payments", "all"]
    snapshot_id: str = Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9._:-]+$")


class Rule(Model):
    field: str
    description: str
    source_ids: list[str]


class ExplanationSection(Model):
    type: Literal["explanation"]
    title: str
    content: str
    source_ids: list[str]


class ValidationSection(Model):
    type: Literal["validation"]
    title: str
    rules: list[Rule]
    source_ids: list[str]


class ContractSection(Model):
    type: Literal["api_contract"]
    title: str
    method: str
    path: str
    operation_id: str
    media_type: str
    request_schema: dict[str, JsonValue]
    example_request: JsonValue | None
    example_origin: Literal["openapi", "generated", "unavailable"]
    example_schema_valid: bool | None
    reference_schemas: dict[str, JsonValue]
    description: str = ""
    parameters: list[dict[str, JsonValue]] = Field(default_factory=list)
    responses: dict[str, JsonValue] = Field(default_factory=dict)
    source_ids: list[str]


class ObservedResponse(Model):
    """Schema verified before redaction. The digest identifies the original attachment."""

    operation_id: str
    execution_id: str
    attachment: str
    sha256: str
    status_code: int
    media_type: str
    redacted: bool
    body: JsonValue


class StepRow(Model):
    cells: list[str]


class ScenarioStep(Model):
    text: str
    keyword: str | None = None
    status: str | None = None
    duration_ms: int | None = None
    depth: int = 0
    rows: list[StepRow] = Field(default_factory=list)
    doc_string: str | None = None


class ScenarioSection(Model):
    type: Literal["scenario"]
    title: str
    content: str
    execution_status: str | None = None
    duration_ms: int | None = None
    steps: list[ScenarioStep] = Field(default_factory=list)
    observed_response: ObservedResponse | None = None
    source_ids: list[str]


Section = Annotated[
    ExplanationSection | ValidationSection | ContractSection | ScenarioSection,
    Field(discriminator="type"),
]


class DependencyEdge(Model):
    caller: str
    provider: str
    method: str
    path: str
    operation_id: str
    source_ids: list[str]


class ServiceQuestion(Model):
    service: str
    question: str


class OperationChoice(Model):
    service: str
    source_id: str
    method: str
    path: str
    operation_id: str


class Answer(Model):
    conversation: Conversation | None = Field(default=None, exclude_if=lambda v: v is None)
    subquestions: list[ServiceQuestion] = Field(default_factory=list, exclude_if=lambda v: not v)
    clarification_options: list[OperationChoice] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    schema_version: Literal[1] = 1
    request_id: str
    snapshot_id: str
    service: str
    status: Literal["answered", "partial", "not_found"]
    answer_mode: Literal["evidence", "model"]
    retrieval_mode: Literal["local_keyword", "azure_hybrid", "dependency_graph"]
    dependency_edges: list[DependencyEdge] = Field(default_factory=list, exclude_if=lambda v: not v)
    is_demo: bool
    sections: list[Section]
    sources: list[Source]
    limitations: list[str]


class Snapshot(Model):
    id: str
    version: str
    is_demo: bool
    services: list[str]


class Catalog(Model):
    schema_version: Literal[1] = 1
    snapshots: list[Snapshot]
    answer_mode: Literal["evidence", "model"]
    retrieval_mode: Literal["local_keyword", "azure_hybrid"]


class Health(Model):
    status: str


class Readiness(Health):
    snapshot_id: str
