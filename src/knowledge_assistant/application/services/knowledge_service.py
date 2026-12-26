from dataclasses import replace
from functools import cached_property
from itertools import islice
from time import monotonic

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import (
    EvidenceVerificationError,
    ModelCompletionError,
    ModelFormatError,
    ModelSelectionError,
)
from knowledge_assistant.domain.faq import faq_aliases, question_key
from knowledge_assistant.domain.faq_support import checkout_evidence
from knowledge_assistant.domain.models import Corpus, Document
from knowledge_assistant.domain.semantic.conditions import interpret, matches
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.operations import OperationMap
from knowledge_assistant.domain.semantic.payment_focus import payment_focus, payment_support
from knowledge_assistant.domain.semantic.topics import (
    business_topics,
    price_writes,
    prioritize,
    topic_key,
)

from ..contracts import Answer, Catalog, Query, Snapshot
from ..errors import AnswerAssemblyError, DependencyUnavailableError, SnapshotNotActiveError
from ..planning import AnswerPlan
from ..ports import AnswerPlanner, KnowledgeRetriever, ProfiledPlanner, QuerySearchFactory, Search
from .allure_examples import add_allure_examples
from .answer_assembler import assemble
from .answer_mapping import AnswerMapping, map_answer
from .claim_verification import review_local, verify_edges
from .context_expansion import expand_context
from .conversation import FollowUp, plan_tests, remember, resolve
from .cross_service import search_all
from .dependency_answers import answer_dependencies
from .documented_lookup import component_fields, component_plan, invoice_plan, order_lookup
from .evidence_catalog import requests_endpoint_matrix
from .evidence_planner import include_payment_artifact, plan_api_lookup, recovered_contract
from .profiling import measure, route
from .query_planning import SearchTask, choose_operation, polish_question
from .retrieval_routing import ScopedSearch, trace
from .semantic_fallback import Interpreter, resolve_semantics
from .structured_query import build_query_plan


class KnowledgeService:
    def __init__(
        self,
        corpus: Corpus,
        retriever: KnowledgeRetriever,
        planner: AnswerPlanner,
        max_candidates: int = 12,
    ):
        self.corpus = corpus
        self.retriever = retriever
        self.planner = planner
        self.max_candidates = max_candidates

    @cached_property
    def operations(self) -> OperationMap:
        return OperationMap(self.corpus)

    @cached_property
    def graph(self) -> DependencyGraph:
        return DependencyGraph(self.corpus)

    def catalog(self) -> Catalog:
        return Catalog(
            snapshots=[
                Snapshot(
                    id=self.corpus.snapshot_id,
                    version=self.corpus.version,
                    is_demo=self.corpus.is_demo,
                    services=sorted({d.source.service for d in self.corpus.documents}),
                )
            ],
            answer_mode=self.planner.mode,
            retrieval_mode=self.retriever.mode,
        )

    @cached_property
    def _pinned(self) -> dict[str, Document]:
        docs = {d.id: d for d in self.corpus.documents}
        if len(docs) != len(self.corpus.documents):
            raise EvidenceVerificationError("Ambiguous snapshot document")
        return docs

    @cached_property
    def _scenarios(self) -> dict[tuple[str, str], list[Document]]:
        index: dict[tuple[str, str], list[Document]] = {}
        for doc in self._pinned.values():
            if doc.kind == "scenario" and doc.source.snapshot_id == self.corpus.snapshot_id:
                for op in doc.payload.get("operationIds") or []:
                    if isinstance(op, str):
                        index.setdefault((doc.source.service, op), []).append(doc)
        return index

    def _examples(self, question: str, operation: Document) -> list[Document]:
        # Only supplement an independently resolved operation, never infer a link
        # from a scenario title. Keep space for contracts and validation rules.
        condition = interpret(question)
        if not condition or not operation.operation_id:
            return []
        linked = self._scenarios.get((operation.source.service, operation.operation_id), [])
        return list(islice((d for d in linked if matches(condition, d)), 2))

    def query(self, body: Query) -> Answer:
        if body.snapshot_id != self.corpus.snapshot_id:
            raise SnapshotNotActiveError()
        # Keep the submitted wording in conversation history and provider-independent IDs.
        with measure("conversation"):
            normalized = body.model_copy(update={"question": normalize_question(body.question)})
            follow = resolve(
                normalized, self.corpus.documents, self.retriever.mode, self.corpus.is_demo
            )
        if isinstance(follow, Answer):
            route("clarify")
            trace("clarification", body.service)
            return follow
        effective = follow.query if follow else normalized.model_copy(update={"conversation": None})
        answer = self._query(effective, follow)
        answer.service = body.service
        with measure("finalize"):
            if answer.dependency_edges:
                verify_edges(answer, self.graph)
            return remember(body, answer, follow, self.corpus.documents)

    def _query(self, body: Query, follow: FollowUp | None) -> Answer:
        search_fn = (
            self.retriever.query_search()
            if body.service == "all" and isinstance(self.retriever, QuerySearchFactory)
            else self.retriever.search
        )

        def retrieve(query: Query) -> list[Document]:
            docs = self._retrieve(query, search_fn)
            if follow:
                selected = follow.select(docs)
                if follow.kind == "condition" and follow.operation:
                    examples = self._examples(follow.constraint, follow.operation)
                    if examples:
                        return list(
                            {d.id: d for d in [follow.operation, *examples, *selected]}.values()
                        )[: self._limit(query)]
                if follow.kind != "tests" or (selected and not follow.constraint):
                    return selected
                # A top-k page may omit the exact example row or its execution.
                return follow.linked_tests(
                    selected, self.corpus.documents, query, self._limit(query)
                )
            if payment and docs:
                support = payment_support(body.question, payment, self.corpus.documents)
                docs = list({d.id: d for d in [payment, *support, *docs]}.values())[
                    : self._limit(query)
                ]
            if relevant or preferred:
                ranked = prioritize(docs, relevant, "validation" in mapping.sections)
                if preferred and (ranked or product_scope):
                    if product_scope:
                        ranked = [
                            d
                            for d in ranked
                            if d.operation_id in relevant
                            or relevant.intersection(d.payload.get("operationIds") or [])
                        ]
                    bundle = checkout_evidence(body.question, preferred, self._pinned)
                    examples = self._examples(body.question, preferred)
                    ranked = list(
                        {d.id: d for d in [preferred, *bundle, *examples, *ranked]}.values()
                    )
                return ranked[: self._limit(query)]
            if hints:
                pinned = [d for d in hints if d.source.service == query.service]
                linked = []
                if len(pinned) == 1 and {"response", "validation"}.intersection(mapping.sections):
                    hint = SearchTask(
                        body, query.service, operation=pinned[0], sections=mapping.sections
                    )
                    linked = expand_context([], self.corpus, hint.retrieval(), self._limit(query))
                return list({d.id: d for d in [*pinned, *linked, *docs]}.values())[
                    : self._limit(query)
                ]
            return docs

        def plan(task: SearchTask, docs: list[Document]) -> Answer:
            try:
                return self._answer(task, docs, follow, mapping)
            except (
                ModelFormatError,
                ModelSelectionError,
                ModelCompletionError,
                AnswerAssemblyError,
            ) as error:
                # A scope must have been selected independently of the rejected answer.
                # Never guess from the top search hit or recover a cross-service branch.
                if routing.route != "scoped" or self.planner.mode != "model":
                    raise
                selected = (follow.operation,) if follow and follow.operation else hints
                if repeat_delete:
                    selected = (preferred,)
                elif isinstance(error, (ModelCompletionError, AnswerAssemblyError)):
                    raise
                if isinstance(error, AnswerAssemblyError) and error.code not in {
                    "wrong_source_type",
                    "uncited_artifact",
                    "invalid_citation",
                    "unknown_rule",
                }:
                    raise
                key = question_key(body.question)
                matches = {
                    doc.id
                    for doc in self.corpus.documents
                    if doc.kind == "api_contract"
                    and doc.source.service == task.service
                    and doc.source.snapshot_id == body.snapshot_id
                    and any(question_key(alias) == key for alias in faq_aliases(doc).values())
                }
                matches.update(doc.id for doc in selected)
                if len(matches) != 1:
                    raise
                operation = self._pinned.get(matches.pop())
                if not operation or operation not in docs or operation.kind != "api_contract":
                    raise
                route("contract_recovery")
                trace("contract_recovery", task.service, reason=type(error).__name__)
                verified = recovered_contract(operation, polish_question(body.question))
                verified = add_allure_examples(
                    task.retrieval(), docs, verified, operation_lookup=False
                )
                answer = assemble(
                    task.retrieval(),
                    docs,
                    verified,
                    "evidence",
                    self.retriever.mode,
                    self.corpus.is_demo,
                )
                return review_local(answer, docs, task.original.question)

        started = monotonic()
        with measure("routing"):
            routing = build_query_plan(body, self.corpus, self.operations, follow)
            mapping = map_answer(body.question, routing)
        hints = ()
        payment = None
        preferred = None
        product_scope = repeat_delete = False
        relevant = frozenset()
        if not follow and routing.route == "scoped" and not routing.candidates:
            if body.service == "payments":
                payment = payment_focus(body.question, self.corpus.documents, body.snapshot_id)
            key = topic_key(body.question, body.service)
            if key:
                preferred = self.operations.hint(key, body.question)
                if preferred and preferred.operation_id:
                    relevant = frozenset({preferred.operation_id})
                    repeat_delete = (
                        body.service == "products"
                        and preferred.payload.get("method") == "DELETE"
                        and {"removal", "inactive"} <= business_topics(body.question, "products")
                    )
                    product_scope = repeat_delete or (
                        body.service == "products"
                        and key[1].name in {"mobile_phone_history", "top_phones"}
                    )
            else:
                relevant = price_writes(body.question, body.service, self.operations)
            lookup = None
            if (
                body.service == "invoices"
                and key
                and key[0] == "by_order"
                and key[1].name == "invoice"
                and preferred
                and order_lookup(body.question)
                and preferred.source.service == body.service
                and preferred.source.snapshot_id == body.snapshot_id
                and self._pinned.get(preferred.id) == preferred
            ):
                lookup = preferred, invoice_plan(preferred)
            elif (
                body.service == "products"
                and not key
                and (fields := component_fields(body.question))
            ):
                lookup = component_plan(
                    body.question, fields, self._pinned.values(), body.snapshot_id
                )
            if lookup:
                source, verified = lookup
                route("documented_lookup")
                trace("documented_lookup", body.service)
                with measure("assembly", body.service):
                    answer = assemble(
                        body,
                        [source],
                        verified,
                        "evidence",
                        self.retriever.mode,
                        self.corpus.is_demo,
                    )
                return review_local(answer, [source], body.question)
        if (
            not payment
            and not preferred
            and not relevant
            and not follow
            and isinstance(self.planner, Interpreter)
            and self.planner.interpreter_enabled
        ):
            resolution = resolve_semantics(
                routing, mapping, self.operations, self.corpus.documents, self.planner
            )
            routing, mapping, hints = resolution.plan, resolution.mapping, resolution.hints
        route(routing.route)
        if routing.route in ("investigate", "cross_service"):
            # Share one model window across all scopes and passes, including interpretation.
            mapping = replace(mapping, model_deadline=started + 45.0)
        if routing.route in ("exact", "operation", "clarify"):
            matches = list(routing.candidates)
            choice = choose_operation(body, matches, self.retriever.mode, self.corpus.is_demo)
            if isinstance(choice, Answer):
                route("clarify")
                trace("clarification", body.service)
                return choice
            match = choice or (matches[0] if matches else None)
            task = SearchTask(
                body,
                match.source.service if match else body.service,
                operation=match if routing.route != "exact" else None,
                sections=routing.sections,
            )
            return self._exact(task, match)
        if routing.route == "dependencies":
            trace("dependency_graph", body.service)
            return answer_dependencies(body, self.graph, self.corpus.is_demo)
        if routing.route == "investigate":
            from .investigation import investigate

            trace("langgraph", body.service)
            return investigate(
                body,
                list(routing.questions),
                set(routing.services),
                retrieve,
                plan,
                self.retriever.mode,
                self.corpus.is_demo,
                self._limit(body),
                self.graph,
                sections=routing.sections,
            )
        if routing.route == "cross_service":
            trace(self.retriever.mode, body.service, 1)
            return search_all(
                routing,
                retrieve,
                plan,
                self.retriever.mode,
                self.corpus.is_demo,
                self._limit(body),
                self.graph if routing.synthesize else None,
            )
        task = SearchTask(body, body.service, sections=routing.sections, payment_artifact=payment)
        trace(self.retriever.mode, body.service, 1)
        search = ScopedSearch(task, retrieve)
        docs = search.initial()[: self._limit(body)]
        answer = plan(task, docs)
        if answer.status == "not_found" and (fresh := search.retry()):
            try:
                return plan(task, fresh)
            except DependencyUnavailableError:
                return answer
        return answer

    def _exact(self, task: SearchTask, match: Document | None) -> Answer:
        trace("exact_lookup", task.service)
        body = task.retrieval()
        docs = expand_context([], self.corpus, body, self._limit(body)) if match else []
        return self._answer(task, docs)

    def _limit(self, body: Query) -> int:
        return 50 if requests_endpoint_matrix(body.question) else self.max_candidates

    def _retrieve(self, body: Query, search: Search | None = None) -> list[Document]:
        with measure("retrieval", body.service) as metric:
            documents = (search or self.retriever.search)(body, self._limit(body))
            metric.count = len(documents)
        if any(
            d.source.snapshot_id != body.snapshot_id
            or d.source.service != body.service
            or self._pinned.get(d.id) != d
            for d in documents
        ):
            raise EvidenceVerificationError("Evidence escaped the requested scope")
        return documents

    def _answer(
        self,
        task: SearchTask,
        documents: list[Document],
        follow: FollowUp | None = None,
        mapping: AnswerMapping | None = None,
    ) -> Answer:
        body = task.retrieval()
        limit = self._limit(body)
        if task.operation:
            documents = [task.operation, *(d for d in documents if d.kind != "api_contract")][
                :limit
            ]
        answer_mode = self.planner.mode
        lookup = (
            None
            if follow and follow.kind not in {"request", "response", "validation"}
            else plan_api_lookup(body.question, documents, limit)
        )
        with measure("planning", task.service) as metric:
            metric.count = len(documents)
            if follow and follow.kind == "tests":
                plan = plan_tests(documents, body.question)
                answer_mode = "evidence"
            elif not documents:
                plan = AnswerPlan(
                    status="not_found",
                    sections=[],
                    limitations=[
                        "No supporting evidence was found in the selected service and snapshot."
                    ],
                )
            elif lookup:
                plan = lookup
                answer_mode = "evidence"
            elif mapping and isinstance(self.planner, ProfiledPlanner):
                plan = self.planner.plan_with_profile(task.planning_question(), documents, mapping)
            else:
                plan = self.planner.plan(task.planning_question(), documents)
        with measure("assembly", task.service):
            payment = task.payment_artifact
            if payment and payment in documents and answer_mode == "model" and not lookup:
                plan = include_payment_artifact(plan, payment)
            plan = add_allure_examples(body, documents, plan, operation_lookup=lookup is not None)
            answer = assemble(
                body, documents, plan, answer_mode, self.retriever.mode, self.corpus.is_demo
            )
            return review_local(answer, documents, task.original.question)
