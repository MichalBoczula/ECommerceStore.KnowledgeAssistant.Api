"""One independently reported CI case per utterance. No model or cloud calls."""

import json
from pathlib import Path

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.services.query_planning import named_services
from knowledge_assistant.application.services.structured_query import build_query_plan
from knowledge_assistant.domain.models import Corpus
from knowledge_assistant.domain.semantic.normalization import normalize_question
from knowledge_assistant.domain.semantic.operations import OperationMap

DATA = Path(__file__).resolve().parents[2] / "evaluation"
VARIANTS = ("english", "casual", "grammar", "typo", "polish", "technical")
SCOPES = {"PROD": "products", "INV": "invoices", "USER": "users", "PAY": "payments"}


def cases():
    faq = {
        c["faqId"]: c["question"]
        for c in json.loads((DATA / "faq-en.json").read_text(encoding="utf-8"))["cases"]
    }
    suite = json.loads((DATA / "semantic-660.json").read_text(encoding="utf-8"))
    singles = {f"{prefix}-FAQ-{i:02}" for prefix in SCOPES for i in range(1, 21)}
    multi = {f"MULTI-{i:02}" for i in range(1, 31)}
    assert set(faq) == singles
    assert len(suite) == 110 and {row["id"] for row in suite} == singles | multi
    seen = set()
    for row in suite:
        identity = row["id"]
        questions = row["questions"]
        assert set(questions) == set(VARIANTS), identity
        if identity in singles:
            assert questions["english"] == faq[identity], identity
            assert row["services"] == [SCOPES[identity.split("-")[0]]]
        else:
            assert len(set(row["services"])) >= 2 and set(row["services"]) <= set(SCOPES.values())
        for variant in VARIANTS:
            key = " ".join(questions[variant].casefold().split())
            assert key and key not in seen, (identity, variant)
            seen.add(key)
            yield pytest.param(row, variant, id=f"{identity}-{variant}")


@pytest.fixture(scope="module")
def language_corpus():
    corpus = Corpus.model_validate_json((DATA.parent / "examples/demo-corpus.json").read_bytes())
    # Supply all service names without manufacturing operation mappings.
    seed = next(d for d in corpus.documents if d.kind == "flow")
    for service in ("users", "payments", "invoices"):
        doc = seed.model_copy(deep=True)
        doc.id = doc.source.id = doc.source.service = service
        corpus.documents.append(doc)
    return corpus, OperationMap(corpus)


@pytest.mark.parametrize(("row", "variant"), list(cases()))
def test_normalized_question(row, variant, language_corpus):
    questions = row["questions"]
    normalized = normalize_question(questions[variant])
    assert normalize_question(normalized) == normalized
    if variant == "typo":
        assert normalized == questions["english"]
    corpus, mapping = language_corpus
    services = set(row["services"])
    scope = "all" if len(services) > 1 else row["services"][0]
    query = Query(question=normalized, service=scope, snapshot_id=corpus.snapshot_id)
    plan = build_query_plan(query, corpus, mapping)
    concepts = plan.actions | plan.intents | {name for _, name in plan.entities}
    assert row["concept"] in concepts, normalized
    # A phone match alone must not pass a question about a specific price or history.
    assert row["qualifiers"] and all(row["qualifiers"])
    assert any(term in normalized.casefold() for term in row["qualifiers"]), normalized
    assert services <= plan.required, (normalized, plan)
    assert services <= set(plan.services), (normalized, plan)
    if scope != "all":
        assert plan.services == (scope,)
    else:
        assert named_services(normalized) == services
