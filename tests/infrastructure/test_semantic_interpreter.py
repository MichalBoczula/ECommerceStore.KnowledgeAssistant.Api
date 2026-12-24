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
