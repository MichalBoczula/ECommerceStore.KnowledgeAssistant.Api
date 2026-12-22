from copy import deepcopy

import pytest

from knowledge_assistant.application.services.scenario_evidence import duration_ms, scenario_steps


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"start": 10},
        {"start": 3, "stop": 2},
        {"start": -1, "stop": 0},
        {"start": "123", "stop": 456},
        {"start": False, "stop": 456},
    ],
)
def test_unusable_allure_timestamps_have_no_duration(record):
    assert duration_ms(record) is None


def test_expected_steps_never_inherit_execution_fields(demo):
    case = deepcopy(next(d for d in demo.corpus.documents if d.kind == "scenario"))
    for step in case.payload["steps"]:
        step.update(status="passed", start=1, stop=2)
    steps = scenario_steps(case)
    assert [s.keyword for s in steps] == ["Given", "When", "Then"]
    assert steps[0].text.endswith("price 0")
    assert all(s.status is None and s.duration_ms is None for s in steps)


def test_nested_allure_steps_preserve_order_and_missing_evidence(demo):
    run = deepcopy(next(d for d in demo.corpus.documents if d.kind == "execution"))
    run.payload["steps"] = [
        {"name": "When I browse", "steps": [{"name": "HTTP", "status": "failed"}]},
        {"name": "Then the list is sorted", "status": "skipped"},
    ]
    assert [(s.keyword, s.text, s.status, s.depth) for s in scenario_steps(run)] == [
        ("When", "I browse", None, 0),
        (None, "HTTP", "failed", 1),
        ("Then", "the list is sorted", "skipped", 0),
    ]
    run.payload["steps"] = None
    assert scenario_steps(run) == []
