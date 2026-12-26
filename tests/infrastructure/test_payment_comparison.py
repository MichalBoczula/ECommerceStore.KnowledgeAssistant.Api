import json
import runpy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from knowledge_assistant.application.contracts import Query
from knowledge_assistant.application.planning import AnswerPlan
from knowledge_assistant.domain.errors import ModelSelectionError
from knowledge_assistant.infrastructure.configuration.settings import Settings


@pytest.mark.parametrize("live", [False, True])
def test_compare_pairs_share_context_and_default_to_offline(demo, tmp_path, live):
    compare = runpy.run_path("scripts/compare-payment-models.py")["compare"]
    corpus = demo.corpus
    corpus.is_demo = False
    for d in corpus.documents:
        d.source = d.source.model_copy(update={"service": "payments"})
    q = Query(
        question="Is checkout complete but unpaid?",
        service="payments",
        snapshot_id=corpus.snapshot_id,
    )
    seen = []

    class Fake:
        def __init__(self, config, client):
            assert live and config.generation_mode == "azure"
            self.name = config.chat_deployment

        def plan_with_profile(self, *args):
            seen.append((self.name, self.context_factory(*args)))
            if self.name == "B":
                raise ModelSelectionError()
            return AnswerPlan(status="not_found", sections=[], limitations=[])

    def client(settings):
        assert live
        return SimpleNamespace(with_options=lambda **kw: nullcontext(None))

    compare.__globals__.update(
        verified_corpus=lambda *_: corpus,
        cases=lambda *_: ({"p-en": q, "p-pl": q}, {}),
        faq_sources=lambda _: {"p": [corpus.documents[0]]},
        ModelPlanner=Fake,
        openai_client=client,
        Settings=lambda: Settings(
            openai_endpoint="https://example.invalid", embedding_deployment="unused"
        ),
    )
    path = tmp_path / "results.json"
    compare(
        SimpleNamespace(
            live=live, baseline="A", candidate="B", corpus=None, ingestion_report=None, report=path
        )
    )
    rows = json.loads(path.read_bytes())["cases"]
    assert len(rows) == 2
    if live:
        assert [x[0] for x in seen] == list("ABBA")
        assert seen[0][1] is seen[1][1]
        assert rows[0]["results"]["B"]["error"] == "ModelSelectionError"
        assert rows[0]["results"]["A"]["status"] == "not_found"
    else:
        assert not seen and all(not row["results"] for row in rows)
