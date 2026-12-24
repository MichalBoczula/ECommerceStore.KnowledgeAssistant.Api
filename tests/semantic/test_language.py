"""One independently reported CI case per utterance. No model or cloud calls."""

import json
from pathlib import Path

import pytest

from knowledge_assistant.application.services.query_planning import named_services
from knowledge_assistant.domain.semantic import dictionary
from knowledge_assistant.domain.semantic.normalization import normalize_question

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


@pytest.mark.parametrize(("row", "variant"), list(cases()))
def test_normalized_question(row, variant):
    questions = row["questions"]
    normalized = normalize_question(questions[variant])
    assert normalize_question(normalized) == normalized
    if variant == "typo":
        assert normalized == questions["english"]
    concepts = {
        c.name
        for kind in ("entity", "action", "intent")
        for matches in dictionary.scan(kind, normalized)
        for c in matches
    }
    assert row["concept"] in concepts, normalized
    # A phone match alone must not pass a question about a specific price or history.
    assert row["qualifiers"] and all(row["qualifiers"])
    assert any(term in normalized.casefold() for term in row["qualifiers"]), normalized
    if len(row["services"]) > 1:
        assert named_services(normalized) == set(row["services"])
