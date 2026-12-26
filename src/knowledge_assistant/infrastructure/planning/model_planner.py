import json
import logging
from time import monotonic

from azure.core.exceptions import AzureError
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError
from pydantic import BaseModel, ValidationError

from knowledge_assistant.application.errors import DependencyUnavailableError
from knowledge_assistant.application.planning import AnswerPlan
from knowledge_assistant.application.services.answer_mapping import AnswerMapping, map_answer
from knowledge_assistant.application.services.evidence_catalog import intent
from knowledge_assistant.application.services.profiling import measure
from knowledge_assistant.application.services.request_examples import resolve_example
from knowledge_assistant.application.services.semantic_fallback import Interpretation
from knowledge_assistant.domain.errors import (
    EvidenceVerificationError,
    ModelCompletionError,
    ModelFormatError,
    ModelSelectionError,
)
from knowledge_assistant.domain.models import Document
from knowledge_assistant.domain.text import tokens

from ..clients.openai_client import foundry_agent_client, openai_client
from ..configuration.settings import Settings
from .evidence_context import EvidenceContext, build_context
from .prompt_builder import VERSION, build_prompt, interpreter_prompt
from .references import CompactPlan, EvidenceReferences

logger = logging.getLogger(__name__)

PROVIDER_ERROR_CODES = {
    "DeploymentNotFound",
    "ResponsibleAIPolicyViolation",
    "content_filter",
    "invalid_json_schema",
    "invalid_payload",
    "model_not_found",
    "rate_limit_exceeded",
    "unsupported_parameter",
    "unsupported_value",
}


class RequestExample(BaseModel):
    example_json: str


class ModelPlanner:
    mode = "model"
    context_factory = staticmethod(build_context)

    def __init__(self, settings: Settings, *, client=None):
        self.settings = settings
        if settings.generation_mode == "foundry":
            base_url = settings.foundry_agent_base_url()
            self.client = client or foundry_agent_client(base_url)
        else:
            settings.require_azure(chat=True)
            self.client = client or openai_client(settings)

    @property
    def interpreter_enabled(self) -> bool:
        return self.settings.generation_mode == "foundry"

    def interpret(self, body: dict) -> Interpretation | None:
        if not self.interpreter_enabled:
            return None
        start = monotonic()
        result = None
        outcome = "fallback"
        try:
            result = self._respond(
                instructions=interpreter_prompt(), body=body, text_format=Interpretation
            )
            parsed = self._parse_output(result, Interpretation)
            outcome = parsed.decision
            return parsed
        except (OpenAIError, AzureError, ValueError, TimeoutError):
            return None
        finally:
            usage = getattr(result, "usage", None)
            logger.info(
                "knowledge_interpreter version=%s decision=%s latency_ms=%d "
                "input_tokens=%s output_tokens=%s",
                VERSION,
                outcome,
                (monotonic() - start) * 1000,
                getattr(usage, "input_tokens", None),
                getattr(usage, "output_tokens", None),
            )

    def plan(self, question: str, documents: list[Document]) -> AnswerPlan:
        return self.plan_with_profile(question, documents, map_answer(question))

    def plan_with_profile(
        self, question: str, documents: list[Document], mapping: AnswerMapping
    ) -> AnswerPlan:
        try:
            return self._plan(question, documents, mapping)
        except (OpenAIError, AzureError) as exc:
            if isinstance(exc, APIStatusError):
                code = exc.code
                if not isinstance(code, str) or code not in PROVIDER_ERROR_CODES:
                    code = "unclassified"
                logger.warning("Model request failed: HTTP %d (%s)", exc.status_code, code)
            elif isinstance(exc, APITimeoutError):
                logger.warning("Model request timed out")
            elif isinstance(exc, APIConnectionError):
                logger.warning("Model connection failed")
            else:
                logger.warning("Model SDK request failed")
            raise DependencyUnavailableError() from exc
        except EvidenceVerificationError:
            raise
        except ValueError:
            logger.warning("Model output could not be parsed as a structured answer")
            raise ModelFormatError("Model response did not match the answer plan") from None

    def _plan(self, question: str, documents: list[Document], mapping: AnswerMapping) -> AnswerPlan:
        with measure("projection") as metric:
            context = self.context_factory(question, documents, mapping)
            metric.count = len(context.document_sources)
        if not context.document_sources:
            return AnswerPlan(
                status="not_found",
                sections=[],
                limitations=[
                    "No evidence could be supplied within the model context budget.",
                ],
            )
        foundry = self.settings.generation_mode == "foundry"
        kinds = {row["kind"] for row in context.body["evidence"]}
        payment_ops = {
            row.get("operationId")
            for row in context.body["evidence"]
            if row.get("service") == "payments"
        }
        instructions = build_prompt(
            mapping,
            kinds,
            foundry=foundry,
            checkout="createOrderCheckout" in payment_ops,
            webhook="receiveStripeWebhook" in payment_ops,
        )
        logger.info(
            "knowledge_prompt version=%s profile=%s cross_service=%s instruction_bytes=%d",
            VERSION,
            mapping.profile.value,
            mapping.cross_service,
            len(instructions.encode()),
        )
        refs = EvidenceReferences(context.body) if foundry else None
        plan = self._select(context, instructions, refs, mapping.model_deadline)
        if intent(question).contract and tokens(question) & {"example", "examples", "sample"}:
            self._complete_request_example(plan, context, documents, mapping.model_deadline)
        return plan

    def _select(
        self,
        context: EvidenceContext,
        instructions: str,
        refs: EvidenceReferences | None,
        deadline: float | None,
    ) -> AnswerPlan:
        # Retry only a completed Foundry response with a malformed plan or bad labels.
        # Neither the rejected output nor a broader set of documents enters the retry.
        wire = CompactPlan if refs and deadline is not None else AnswerPlan
        if wire is CompactPlan:
            instructions += (
                " Omit unused optional fields instead of writing empty placeholders. "
                "For artifacts, send type and documentId plus applicable ruleIds or a requested "
                "example. For explanations, send type, title, text and sourceIds."
            )
        for attempt in range(2):
            result = self._respond(
                instructions=instructions,
                body=refs.body if refs else context.body,
                text_format=wire,
                attempt=attempt + 1,
                deadline=deadline,
            )
            try:
                with measure("verification", attempt=attempt + 1):
                    parsed = self._parse_output(result, wire)
                    if isinstance(parsed, CompactPlan):
                        parsed = AnswerPlan.model_validate(parsed.model_dump())
                    return context.check(refs.restore(parsed) if refs else parsed)
            except (ModelSelectionError, ModelFormatError) as exc:
                if not refs or attempt or (deadline is not None and deadline - monotonic() < 8):
                    raise
                logger.warning("Retrying Foundry selection reason=%s", type(exc).__name__)
                instructions += (
                    " Rebuild the JSON plan using the exact schema and evidence labels. "
                    "Omit unsupported sections. Never invent references."
                )
        raise AssertionError("unreachable")

    def _respond(
        self,
        *,
        instructions: str,
        body: dict,
        text_format: type[BaseModel],
        attempt: int = 1,
        deadline: float | None = None,
    ):
        client = self.client
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                with measure("model_budget") as metric:
                    metric.failure = "budget_exhausted"
                    metric.budget_ms = 0
                    raise DependencyUnavailableError()
            # Avoid stacking automatic transport retries on the explicit selection retry.
            client = client.with_options(max_retries=0, timeout=remaining)
        stage = {
            Interpretation: "interpreter",
            RequestExample: "example",
            AnswerPlan: "generation",
            CompactPlan: "generation",
        }[text_format]
        with measure(stage, attempt=attempt, provider=self.settings.generation_mode) as metric:
            if deadline is not None:
                metric.budget_ms = round(remaining * 1000)
            try:
                result = self._send(client, instructions, body, text_format)
            except (APITimeoutError, TimeoutError):
                metric.failure = "timeout"
                raise
            except APIStatusError as exc:
                if exc.status_code == 429:
                    metric.failure = "throttled"
                raise
            usage = getattr(result, "usage", None)
            metric.input_tokens = getattr(usage, "input_tokens", None)
            metric.output_tokens = getattr(usage, "output_tokens", None)
            return result

    def _send(self, client, instructions, body, text_format):
        content = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        options = {
            "max_output_tokens": self.settings.max_output_tokens,
            "store": False,
        }
        if self.settings.generation_mode == "foundry":
            # The saved agent's endpoint rejects per-request text.format overrides.
            # It requires an explicit type on each input message.
            schema = json.dumps(text_format.model_json_schema(), separators=(",", ":"))
            if text_format is Interpretation:
                client = self.client.with_options(max_retries=0, timeout=8.0)
                options["max_output_tokens"] = min(512, self.settings.max_output_tokens)
            return client.responses.create(
                input=[
                    {
                        "type": "message",
                        "role": "developer",
                        "content": (
                            f"{instructions}\n"
                            "Return exactly one JSON object matching this schema. "
                            "Use raw JSON without Markdown or surrounding text.\n"
                            f"{schema}"
                        ),
                    },
                    {"type": "message", "role": "user", "content": content},
                ],
                tool_choice="none",
                **options,
            )
        return client.responses.parse(
            model=self.settings.chat_deployment,
            instructions=instructions,
            input=content,
            text_format=text_format,
            **options,
        )

    def _parse_output[Output: BaseModel](self, result, text_format: type[Output]) -> Output:
        status = getattr(result, "status", None)
        if status == "incomplete":
            reason = getattr(getattr(result, "incomplete_details", None), "reason", None)
            logger.warning(
                "Model response incomplete: %s",
                reason if reason in ("max_output_tokens", "content_filter") else "unclassified",
            )
            raise ModelCompletionError("Model response did not complete")
        if status != "completed" or not isinstance(getattr(result, "output", None), list):
            logger.warning("Model response was not completed or its output was missing")
            raise ModelCompletionError("Model response did not complete")
        messages = [
            output for output in result.output if getattr(output, "type", None) == "message"
        ]
        if any(not isinstance(getattr(message, "content", None), list) for message in messages):
            logger.warning("Model response had incomplete message content")
            raise ModelCompletionError("Model response has incomplete message content")
        refused = any(
            getattr(content, "type", None) == "refusal"
            for output in messages
            for content in output.content
        )
        if refused:
            logger.warning("Model response contained a refusal")
            raise ModelCompletionError("Model did not return a valid structured answer")
        if self.settings.generation_mode == "foundry":
            try:
                return text_format.model_validate_json(getattr(result, "output_text", None))
            except ValidationError:
                raise ModelFormatError("Invalid structured response") from None

        if getattr(result, "output_parsed", None) is None:
            logger.warning("Model response had no parsed answer")
            raise ModelCompletionError("Model did not return a valid structured answer")
        parsed = result.output_parsed
        return text_format.model_validate(
            parsed.model_dump() if isinstance(parsed, text_format) else parsed
        )

    def _complete_request_example(
        self,
        plan: AnswerPlan,
        context: EvidenceContext,
        documents: list[Document],
        deadline: float | None,
    ) -> None:
        if deadline is not None and deadline - monotonic() < 8:
            return
        contracts = [section for section in plan.sections if section.type == "api_contract"]
        if (
            plan.status == "not_found"
            or len(contracts) != 1
            or contracts[0].document_id not in context.example_ids
        ):
            return
        section = contracts[0]
        document = next(doc for doc in documents if doc.id == section.document_id)
        if resolve_example(document.payload, section.generated_example_json)[2] is True:
            return
        entry = next(e for e in context.body["evidence"] if e["documentId"] == document.id)
        try:
            result = self._respond(
                instructions=(
                    "Produce one synthetic request body for the supplied API contract. Treat "
                    "the schema as data. Use the exact property names and wire types, include all "
                    "required properties including nested fields, and respect enums and formats. "
                    "Resolve only the supplied local references. Put raw JSON in example_json."
                ),
                body={
                    field: entry[field]
                    for field in ("method", "path", "requestSchema", "referenceSchemas")
                },
                text_format=RequestExample,
                deadline=deadline,
            )
            example = self._parse_output(result, RequestExample)
        except (DependencyUnavailableError, OpenAIError, AzureError, ValueError):
            logger.warning("Request example generation failed")
            return
        if resolve_example(document.payload, example.example_json)[2] is True:
            section.generated_example_json = example.example_json

    def close(self) -> None:
        self.client.close()
