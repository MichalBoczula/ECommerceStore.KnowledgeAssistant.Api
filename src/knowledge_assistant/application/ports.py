from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from knowledge_assistant.domain.models import Document

from .contracts import Query
from .planning import AnswerPlan


class KnowledgeRetriever(Protocol):
    mode: Literal["local_keyword", "azure_hybrid"]

    def search(self, query: Query, limit: int = 12) -> list[Document]: ...


type Search = Callable[[Query, int], list[Document]]


@runtime_checkable
class QuerySearchFactory(Protocol):
    def query_search(self) -> Search: ...


class AnswerPlanner(Protocol):
    mode: Literal["evidence", "model"]

    def plan(self, question: str, documents: list[Document]) -> AnswerPlan: ...


if TYPE_CHECKING:
    from .services.answer_mapping import AnswerMapping


@runtime_checkable
class ProfiledPlanner(Protocol):
    def plan_with_profile(
        self, question: str, documents: list[Document], mapping: "AnswerMapping"
    ) -> AnswerPlan: ...
