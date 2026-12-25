from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.evaluation.faq import FaqEvaluation, evaluate_faq, faq_sources
from knowledge_assistant.application.services.context_expansion import expand_context
from knowledge_assistant.domain.errors import EvidenceVerificationError
from knowledge_assistant.domain.faq_relevance import preferred_match
from knowledge_assistant.infrastructure.ingestion.faq import FaqCatalog, attach_faq

QUESTION = "How does saving a handset affect stock?"
FLOW = {"kind": "flow", "reference": "Create mobile phone"}
POLICY = {"kind": "validation", "reference": "Mobile phone validation"}


def catalog(*alts, second=None):
    entry = dict(
        id="PROD-FAQ-01",
        service="products",
        question=QUESTION,
        target=dict(kind="api_contract", reference="createMobilePhone"),
        alternatives=list(alts),
    )
    entries = [entry]
    if second:
        entries.append(dict(entry, id="PROD-FAQ-02", question=second, alternatives=[POLICY]))
    return FaqCatalog.model_validate(dict(schemaVersion=1, language="en", entries=entries))


def test_links_are_per_question_and_bounded(demo):
    corpus = demo.corpus
    second = "Which camera specifications are mandatory for handset creation?"
    attach_faq(corpus, catalog(FLOW, second=second))
    sources = faq_sources(corpus)
    primary, flow = sources["PROD-FAQ-01"]
    _, policy = sources["PROD-FAQ-02"]
    assert "faqAliases" not in flow.payload

    def expand(q, hits, limit=2):
        query = Query(question=q, service="products", snapshot_id=corpus.snapshot_id)
        return expand_context(hits, corpus, query, limit)

    assert expand(QUESTION.upper(), []) == [primary, flow]
    assert expand(second, [flow]) == [primary, policy]
    assert expand(QUESTION, [flow], 1) == [primary]
    assert expand("How does saving a handset affect stock today?", [policy, primary]) == [
        primary,
        flow,
    ]
    assert expand(QUESTION, [flow, primary], 12).count(flow) == 1
    attach_faq(corpus, catalog())
    assert faq_sources(corpus) == {"PROD-FAQ-01": (primary,)}
    assert "faqAlternativeIds" not in primary.payload


def test_tied_aliases_do_not_borrow_links(demo):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW, second="How does saving a handset affect stock tomorrow?"))
    primary, flow = faq_sources(corpus)["PROD-FAQ-01"]
    assert preferred_match(
        "How does saving a handset affect stock today?", corpus.documents, [flow, primary]
    ) == (primary, None)


def test_invalid_links_fail_before_mutation(demo):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    _, flow = faq_sources(corpus)["PROD-FAQ-01"]
    flow.payload["value"] = {"actionName": "another-name"}
    before = corpus.model_dump()
    with pytest.raises(ValueError, match="duplicate targets"):
        catalog(FLOW, FLOW)
    with pytest.raises(ValueError, match="same document"):
        attach_faq(corpus, catalog(FLOW, dict(FLOW, reference="another-name")))
    with pytest.raises(ValueError, match="exactly one"):
        attach_faq(corpus, catalog(dict(FLOW, reference="missing")))
    assert corpus.model_dump() == before


@pytest.mark.parametrize("change", [dict(service="users"), dict(snapshot_id="other")])
def test_alternative_scope_is_verified(demo, change):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    _, flow = faq_sources(corpus)["PROD-FAQ-01"]
    flow.source = flow.source.model_copy(update=change)
    with pytest.raises(EvidenceVerificationError):
        faq_sources(corpus)


@pytest.mark.parametrize(
    ("order", "strict", "approved"),
    [("a", None, 1), ("aap", 3, 1), ("pa", 1, 1), ("x", None, None)],
)
def test_scores_use_first_verified_hit_per_question(demo, order, strict, approved):
    corpus = demo.corpus
    attach_faq(corpus, catalog(FLOW))
    primary, flow = faq_sources(corpus)["PROD-FAQ-01"]
    docs = dict(p=primary, a=flow, x=flow.model_copy(update={"source": primary.source}))
    suite = FaqEvaluation.model_validate(
        dict(
            schemaVersion=1,
            language="en",
            cases=[dict(faqId="PROD-FAQ-01", question="Does stock change?")],
        )
    )
    retriever = SimpleNamespace(mode="local", search=lambda q, limit: [docs[k] for k in order])
    result = evaluate_faq(corpus, retriever, suite)
    (row,) = result["cases"]
    assert (row["rank"], row["approvedRank"]) == (strict, approved)
    assert result["retrieved"] == int(strict is not None)
    assert result["anyApproved"]["retrieved"] == int(approved is not None)
    assert result["byService"]["products"]["anyApproved"] == result["anyApproved"]


def test_price_and_recovery_mappings():
    entries = {
        e.id: e
        for e in FaqCatalog.model_validate_json(Path("knowledge/faq-en.json").read_bytes()).entries
    }
    assert entries["PROD-FAQ-05"].target.reference == "CreateMobilePhone"
    assert {t.reference for t in entries["PAY-FAQ-20"].alternatives} == {
        "PAY23-04",
        "PAY09-07",
        "PAY09-09",
        "PAY09-35",
    }


@pytest.mark.parametrize(
    ("order", "complete"), [("p", False), ("ss", False), ("ps", True), ("sa", True)]
)
def test_complementary_sources_are_required_but_not_substitutes(demo, order, complete):
    corpus = demo.corpus
    data = catalog(POLICY).model_dump()
    data["entries"][0]["supporting"] = [FLOW]
    attach_faq(corpus, FaqCatalog.model_validate(data))
    primary, alt = faq_sources(corpus)["PROD-FAQ-01"]
    flow = next(d for d in corpus.documents if d.kind == "flow")
    docs = dict(p=primary, s=flow, a=alt)
    retriever = SimpleNamespace(mode="local", search=lambda q, limit: [docs[k] for k in order])
    suite = FaqEvaluation.model_validate(
        dict(
            schemaVersion=1,
            language="en",
            cases=[dict(faqId="PROD-FAQ-01", question="Does stock change?")],
        )
    )
    result = evaluate_faq(corpus, retriever, suite)
    assert result["bundles"] == {"total": 1, "complete": int(complete)}
    assert result["anyApproved"]["retrieved"] == int(order != "ss")
    assert result["cases"][0]["missingSupportingPaths"] == (
        [] if "s" in order else [flow.source.path]
    )
    attach_faq(corpus, catalog())
    assert "faqSupportingIds" not in primary.payload
