from functools import cached_property

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Corpus, Document
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.operations import OperationMap

from ..contracts import Answer, Catalog, Query, Snapshot
from ..errors import DependencyUnavailableError, ResourceNotFoundError, SnapshotNotActiveError
from ..planning import AnswerPlan
from ..ports import AnswerPlanner, KnowledgeRetriever
from .allure_examples import add_allure_examples
from .answer_assembler import assemble
from .claim_verification import review_local, verify_edges
from .context_expansion import expand_context
from .conversation import FollowUp, plan_tests, remember, resolve
from .cross_service import search_all
from .dependency_answers import answer_dependencies, dependency_question
from .evidence_catalog import exact_route, lookup_contracts, operation_key, requests_endpoint_matrix
from .evidence_planner import plan_api_lookup
from .query_planning import (
    SearchTask,
    checkout_flow,
    choose_operation,
    clarify,
    investigation_questions,
    synthesis_requested,
)
from .retrieval_routing import ScopedSearch, trace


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

    def query(self, body: Query) -> Answer:
        if body.snapshot_id != self.corpus.snapshot_id:
            raise SnapshotNotActiveError()
        # Keep the submitted wording in conversation history and provider-independent IDs.
        normalized = body.model_copy(update={"question": normalize_question(body.question)})
        follow = resolve(
            normalized, self.corpus.documents, self.retriever.mode, self.corpus.is_demo
        )
        if isinstance(follow, Answer):
            trace("clarification", body.service)
            return follow
        effective = follow.query if follow else normalized.model_copy(update={"conversation": None})
        answer = self._query(effective, follow)
        answer.service = body.service
        if answer.dependency_edges:
            verify_edges(answer, self.graph)
        return remember(body, answer, follow, self.corpus.documents)

    def _query(self, body: Query, follow: FollowUp | None) -> Answer:
        def retrieve(query: Query) -> list[Document]:
            docs = self._retrieve(query)
            return follow.select(docs) if follow else docs

        def plan(task: SearchTask, docs: list[Document]) -> Answer:
            return self._answer(task, docs, follow)

        available = {d.source.service for d in self.corpus.documents}
        if body.service != "all" and (body.service not in available or body.operation_source_id):
            raise ResourceNotFoundError()
        if body.service == "all" and any(
            d.source.snapshot_id != body.snapshot_id for d in self.corpus.documents
        ):
            raise EvidenceVerificationError("Corpus contains mixed snapshots")
        if exact_route(body.question):
            matches = lookup_contracts(
                body.question,
                [
                    d
                    for d in self.corpus.documents
                    if body.service in ("all", d.source.service)
                    and d.source.snapshot_id == body.snapshot_id
                ],
            )
            if len({d.source.service for d in matches}) != len(matches):
                raise EvidenceVerificationError("Ambiguous operation in a single service")
            choice = choose_operation(body, matches, self.retriever.mode, self.corpus.is_demo)
            if isinstance(choice, Answer):
                trace("clarification", body.service)
                return choice
            match = choice or (matches[0] if matches else None)
            return self._exact(
                SearchTask(body, match.source.service if match else body.service), match
            )
        if not follow and not body.operation_source_id and (key := operation_key(body.question)):
            candidates = self.operations.candidates(key, body.service)
            if len(candidates) == 1:
                match = candidates[0]
                return self._exact(SearchTask(body, match.source.service, operation=match), match)
        if body.service == "all":
            choice = (
                None
                if follow
                else clarify(body, self.corpus.documents, self.retriever.mode, self.corpus.is_demo)
            )
            if isinstance(choice, Answer):
                trace("clarification", body.service)
                return choice
            if choice:
                return self._exact(
                    SearchTask(body, choice.source.service, operation=choice), choice
                )
            if (
                not follow
                and dependency_question(body.question)
                and not checkout_flow(body.question)
            ):
                trace("dependency_graph", body.service)
                return answer_dependencies(body, self.graph, self.corpus.is_demo)
            if (not follow or follow.kind != "tests") and (
                questions := investigation_questions(body)
            ):
                from .investigation import investigate

                trace("langgraph", body.service)
                return investigate(
                    body,
                    questions,
                    available,
                    retrieve,
                    plan,
                    self.retriever.mode,
                    self.corpus.is_demo,
                    self._limit(body),
                    self.graph,
                )
            trace(self.retriever.mode, body.service, 1)
            return search_all(
                body,
                available,
                retrieve,
                plan,
                self.retriever.mode,
                self.corpus.is_demo,
                self._limit(body),
                self.graph
                if synthesis_requested(body.question) and not (follow and follow.kind == "tests")
                else None,
            )
        task = SearchTask(body, body.service)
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

    def _retrieve(self, body: Query) -> list[Document]:
        documents = self.retriever.search(body, self._limit(body))
        if any(
            d.source.snapshot_id != body.snapshot_id
            or d.source.service != body.service
            or self._pinned.get(d.id) != d
            for d in documents
        ):
            raise EvidenceVerificationError("Evidence escaped the requested scope")
        return documents

    def _answer(
        self, task: SearchTask, documents: list[Document], follow: FollowUp | None = None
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
            if follow and follow.kind != "response"
            else plan_api_lookup(body.question, documents, limit)
        )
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
        else:
            plan = self.planner.plan(task.planning_question(), documents)
        plan = add_allure_examples(body, documents, plan, operation_lookup=lookup is not None)
        answer = assemble(
            body, documents, plan, answer_mode, self.retriever.mode, self.corpus.is_demo
        )
        return review_local(answer, documents, task.original.question)
