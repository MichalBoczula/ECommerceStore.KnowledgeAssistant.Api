import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from knowledge_assistant.api.app import create_app
from knowledge_assistant.infrastructure.configuration.settings import Settings
from knowledge_assistant.infrastructure.planning.model_planner import ModelPlanner


class Client:
    def __init__(self, reply):
        self.reply = reply
        self.responses = self
        self.interpretations = []
        self.answers = []

    def close(self):
        pass

    def with_options(self, **kwargs):
        assert kwargs == {"timeout": 8.0, "max_retries": 0}
        return self

    def create(self, **kwargs):
        instructions, data = kwargs["input"]
        body = json.loads(data["content"])
        if "operations" in body:
            self.interpretations.append(body)
            assert kwargs["max_output_tokens"] <= 512
            assert kwargs["tool_choice"] == "none"
            assert body["question"] not in instructions["content"]
            assert set(body) == {"question", "operations", "sections"}
            assert all(
                set(op) == {"label", "method", "path", "service", "operationId"}
                for op in body["operations"]
            )
            if isinstance(self.reply, Exception):
                raise self.reply
            return SimpleNamespace(status="completed", output=[], output_text=self.reply)
        self.answers.append((instructions["content"], body))
        doc = next(d for d in body["evidence"] if d["kind"] == "api_contract")
        plan = dict(
            status="answered",
            limitations=[],
            sections=[
                dict(
                    type="api_contract",
                    title="Phone",
                    text="",
                    documentId=doc["documentId"],
                    sourceIds=[],
                    ruleIds=[],
                    generatedExampleJson=None,
                )
            ],
        )
        return SimpleNamespace(status="completed", output=[], output_text=json.dumps(plan))


def app(corpus, client):
    settings = Settings(
        generation_mode="foundry",
        foundry_project_endpoint="https://foundry-dev.services.ai.azure.com/api/projects/store-dev",
        foundry_agent_name="ecommerce-knowledge-assistant",
    )
    return create_app(corpus=corpus, planner=ModelPlanner(settings, client=client))


def reply(decision="select", labels=("O1",)):
    return json.dumps(
        dict(decision=decision, labels=labels, intent="validation", profile="validation-analysis")
    )


@pytest.mark.parametrize("output", [reply(), "malformed", TimeoutError(), reply(labels=["O99"])])
def test_interpret_once_and_preserve_original_question(demo, output):
    client = Client(output)
    question = "Where could I put a fresh mobile phone?"
    with TestClient(app(demo.corpus, client)) as api:
        response = api.post(
            "/api/v1/query", json=dict(question=question, service="products", snapshotId="demo-v1")
        )
    assert response.status_code == 200
    assert len(client.interpretations) == len(client.answers) == 1
    prompt, body = client.answers[0]
    assert body["question"] == question
    assert ("validation-analysis (v1)" in prompt) == (output == reply())
    assert response.json()["sections"][0]["operationId"] == "createMobilePhone"


def test_clarify_and_select_without_reinterpreting(demo):
    corpus = demo.corpus
    other = next(d for d in corpus.documents if d.kind == "api_contract").model_copy(deep=True)
    other.id = other.source.id = "second"
    other.operation_id = "UpdateMobilePhone"
    other.payload.update(operationId=other.operation_id, method="PATCH", path="/phones/{id}")
    corpus.documents.append(other)
    client = Client(reply("clarify", ["O1", "O2"]))
    with TestClient(app(corpus, client)) as api:
        query = dict(question="Where do I put a handset?", service="all", snapshotId="demo-v1")
        first = api.post("/api/v1/query", json=query).json()
        assert len(first["clarificationOptions"]) == 2
        query["operationSourceId"] = "made-up"
        assert api.post("/api/v1/query", json=query).status_code == 404
        query["operationSourceId"] = "second"
        chosen = api.post("/api/v1/query", json=query).json()
        assert chosen["sections"][0]["sourceIds"] == ["second"]
    assert len(client.interpretations) == 1 and not client.answers


@pytest.mark.parametrize("failure", ["format", "selection"])
def test_scoped_recovery_and_followups_use_only_the_pinned_contract(demo, failure):
    class Reject(Client):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            if self.answers:
                if failure == "format":
                    result.output_text = "private malformed output"
                else:
                    plan = json.loads(result.output_text)
                    plan["sections"][0]["documentId"] = "D999"
                    result.output_text = json.dumps(plan)
            return result

    client = Reject(reply())
    corpus = demo.corpus.model_copy(deep=True)
    policy = next(d for d in corpus.documents if d.kind == "validation")
    policy.payload["operationIds"] = ["createMobilePhone"]
    with TestClient(app(corpus, client)) as api:

        def post(q, **extra):
            return api.post(
                "/api/v1/query",
                json=dict(question=q, service="products", snapshotId="demo-v1", **extra),
            )

        response = post("Where could I put a fresh mobile phone?")
        assert response.status_code == 200
        data = response.json()
        assert data["answerMode"] == "evidence" and data["status"] == "partial"
        assert "private" not in response.text and "D999" not in response.text
        assert data["sections"][0]["operationId"] == "createMobilePhone"
        assert len(data["sources"]) == 1
        context = data["conversation"]
        assert context["operationSourceIds"] == [data["sources"][0]["id"]]
        for q in ["Show me the request body", "Pokaż reguły walidacji", "Show me the response"]:
            answer = post(q, conversation=context).json()
            assert answer["answerMode"] == "evidence"
            assert any(s.get("operationId") == "createMobilePhone" for s in answer["sections"])
            if "walidacji" in q:
                validation = next(s for s in answer["sections"] if s["type"] == "validation")
                assert validation["rules"] and validation["sourceIds"] == [policy.source.id]
            assert answer["conversation"]["topic"] == context["topic"]
            context = answer["conversation"]
        assert len(client.answers) == 2
        assert (
            post("Show me the request", conversation={**context, "snapshotId": "old"}).status_code
            == 409
        )


def test_profile_distinguishes_interpretation_correction_and_usage(demo, caplog):
    caplog.set_level("INFO", logger="knowledge_assistant.application.services.profiling")

    class Retry(Client):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            result.usage = SimpleNamespace(input_tokens=34, output_tokens=12)
            if len(self.answers) == 1:
                result.output_text = "sensitive malformed text"
            return result

    client = Retry(reply())
    with TestClient(app(demo.corpus, client)) as api:
        res = api.post(
            "/api/v1/query",
            json=dict(
                question="Where could I put a fresh mobile phone?",
                service="products",
                snapshotId="demo-v1",
            ),
        )
    assert res.status_code == 200
    stages = [
        e
        for r in caplog.records
        if r.message.startswith("knowledge_stages ")
        for e in json.loads(r.message.split(" ", 1)[1])["stages"]
    ]
    calls = [e for e in stages if e.get("provider") == "foundry"]
    assert [(e["stage"], e["attempt"]) for e in calls] == [
        ("interpreter", 1),
        ("generation", 1),
        ("generation", 2),
    ]
    assert all(e["input_tokens"] == 34 and e["output_tokens"] == 12 for e in calls)
    assert [e["ok"] for e in stages if e["stage"] == "verification"] == [False, True]
    assert "sensitive malformed text" not in caplog.text


@pytest.mark.parametrize("reason", ["timeout", "throttled", "budget_exhausted"])
def test_profile_reports_model_failure_without_provider_body(demo, monkeypatch, reason):
    import httpx
    from openai import APITimeoutError, RateLimitError

    from knowledge_assistant.application.errors import DependencyUnavailableError
    from knowledge_assistant.application.services import profiling as perf
    from knowledge_assistant.application.services.answer_mapping import AnswerMapping, Profile
    from knowledge_assistant.infrastructure.planning import model_planner

    class Slow(Client):
        def with_options(self, **kwargs):
            return self

        def create(self, **kwargs):
            req = httpx.Request("POST", "https://example.invalid")
            if reason == "timeout":
                raise APITimeoutError(request=req)
            raise RateLimitError("private", response=httpx.Response(429, request=req), body=None)

    monkeypatch.setattr(model_planner, "monotonic", lambda: 10)
    deadline = 10 if reason == "budget_exhausted" else 12
    settings = Settings(
        generation_mode="foundry",
        foundry_project_endpoint="https://foundry-dev.services.ai.azure.com/api/projects/store-dev",
        foundry_agent_name="ecommerce-knowledge-assistant",
    )
    model = ModelPlanner(settings, client=Slow(reply()))
    mapping = AnswerMapping(Profile.CROSS_SERVICE, (), True, model_deadline=deadline)
    with perf.profiling("all", False) as profile, pytest.raises(DependencyUnavailableError):
        model.plan_with_profile("Explain checkout", demo.corpus.documents, mapping)
    [failed] = [e for e in profile.events if not e["ok"]]
    assert failed["failure"] == reason
    assert failed["budget_ms"] == (deadline - 10) * 1000
    assert failed["stage"] == ("model_budget" if reason == "budget_exhausted" else "generation")
    assert "private" not in str(profile.events)
