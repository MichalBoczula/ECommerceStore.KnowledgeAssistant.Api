from functools import cached_property

from knowledge_assistant.domain.dependency_graph import DependencyGraph
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.models import Corpus, Document

from ..contracts import Answer, Catalog, Query, Snapshot
from ..errors import ResourceNotFoundError, SnapshotNotActiveError
from ..planning import AnswerPlan
from ..ports import AnswerPlanner, KnowledgeRetriever
from .allure_examples import add_allure_examples
from .answer_assembler import assemble
from .claim_verification import review_local, verify_edges
from .cross_service import search_all
from .dependency_answers import answer_dependencies, dependency_question
from .evidence_catalog import requests_endpoint_matrix
from .evidence_planner import plan_api_lookup
from .query_planning import SearchTask, checkout_flow, clarify, synthesis_requested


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
        answer = self._query(body)
        return verify_edges(answer, self.graph) if answer.dependency_edges else answer

    def _query(self, body: Query) -> Answer:
        if body.snapshot_id != self.corpus.snapshot_id:
            raise SnapshotNotActiveError()
        available = {d.source.service for d in self.corpus.documents}
        if body.service == "all":
            if any(d.source.snapshot_id != body.snapshot_id for d in self.corpus.documents):
                raise EvidenceVerificationError("Corpus contains mixed snapshots")
            choice = clarify(body, self.corpus.documents, self.retriever.mode, self.corpus.is_demo)
            if isinstance(choice, Answer):
                return choice
            if choice:
                answer = self._single(SearchTask(body, choice.source.service, operation=choice))
                return answer.model_copy(update={"service": "all"})
            if dependency_question(body.question) and not checkout_flow(body.question):
                return answer_dependencies(body, self.graph, self.corpus.is_demo)
            return search_all(
                body,
                available,
                self._retrieve,
                self._answer,
                self.retriever.mode,
                self.corpus.is_demo,
                self._limit(body),
                self.graph if synthesis_requested(body.question) else None,
            )
        if body.service not in available or body.operation_source_id:
            raise ResourceNotFoundError()
        return self._single(SearchTask(body, body.service))

    def _single(self, task: SearchTask) -> Answer:
        return self._answer(task, self._retrieve(task))

    def _limit(self, body: Query) -> int:
        return 50 if requests_endpoint_matrix(body.question) else self.max_candidates

    def _retrieve(self, task: SearchTask) -> list[Document]:
        body = task.retrieval()
        documents = self.retriever.search(body, self._limit(body))
        if any(
            d.source.snapshot_id != body.snapshot_id
            or d.source.service != body.service
            or self._pinned.get(d.id) != d
            for d in documents
        ):
            raise EvidenceVerificationError("Evidence escaped the requested scope")
        return documents

    def _answer(self, task: SearchTask, documents: list[Document]) -> Answer:
        body = task.retrieval()
        limit = self._limit(body)
        if task.operation:
            documents = [task.operation, *(d for d in documents if d.kind != "api_contract")][
                :limit
            ]
        answer_mode = self.planner.mode
        lookup = plan_api_lookup(body.question, documents, limit)
        if not documents:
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
