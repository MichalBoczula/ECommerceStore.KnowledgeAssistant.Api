from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.evidence_catalog import intent
from knowledge_assistant.domain.faq import faq_aliases
from knowledge_assistant.domain.models import Corpus, Document
from knowledge_assistant.domain.semantic.rewrite import lexical_query
from knowledge_assistant.domain.text import FORMAT_TERMS, tokens

from .context import expand_context


class LocalRetriever:
    mode = "local_keyword"

    def __init__(self, corpus: Corpus):
        self.corpus = corpus

    def search(self, query: Query, limit: int = 12) -> list[Document]:
        return expand_context(self.raw_hits(query, limit), self.corpus, query, limit)

    def raw_hits(self, query: Query, limit: int) -> list[Document]:
        terms = tokens(lexical_query(query.question, query.service)) - FORMAT_TERMS
        faq_terms = terms - {"i", "api", "call", "endpoint", "method", "response", "route"}
        requested = intent(query.question)
        scored = []
        for doc in self.corpus.documents:
            if doc.source.service != query.service or doc.source.snapshot_id != query.snapshot_id:
                continue
            matched = terms & tokens(doc.title + " " + doc.content)
            alias_match = max(
                (len(faq_terms & tokens(question)) for question in faq_aliases(doc).values()),
                default=0,
            )
            if not matched and alias_match < 2:
                continue
            score = len(matched) + len(terms & tokens(doc.title)) * 3
            if alias_match >= 2:
                score += alias_match * 2
            # Direct typed evidence must compete with verbose, repeated execution records.
            if doc.kind == "validation" and requested.validation:
                score += 12
            if doc.kind == "api_contract" and requested.contract:
                score += 12
            if doc.operation_id and doc.operation_id.casefold() in query.question.casefold():
                score += 12
            if doc.kind == "api_contract" and doc.payload.get("method") == "POST":
                score += 2 if terms & {"add", "create", "new", "post"} else 0
            scored.append((score, doc))
        return [doc for _, doc in sorted(scored, key=lambda x: (-x[0], x[1].id))[:limit]]
